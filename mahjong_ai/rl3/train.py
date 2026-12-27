"""Orchestrateur RL3 : apprentissage du modèle rl2 enrichi des techniques
Mikiri (nanomena/mikiri), dans la région de confiance de rl2.

    python -m mahjong_ai.rl3.train \
        --sl-discard checkpoints/sl_tonpusen_light/discard.pt \
        --sl-frozen  checkpoints/sl_tonpusen_light \
        --grp-checkpoint checkpoints/grp_tonpusen.pt \
        --output-dir checkpoints/rl3_run1 \
        --probe-frac 0.02 --probe-topk 4 --probe-baseline \
        --seq-weight 1 --seq-baseline \
        --place-profile mikiri_b

Ce que rl3 ajoute à rl2 (tous les drapeaux OFF par défaut ; défauts = la
boucle rl2 exacte, mêmes logs, mêmes garde-fous) :

    1. SONDE CONTREFACTUELLE (--probe-frac, --probe-topk) : façon mikiri
       (« probe without modifying the session » + --analyze --top-k). Sur une
       fraction des défauusses learner, chaque candidat top-k est rejoué
       jusqu'à la fin de manche dans un moteur restauré (même donne exacte) ;
       métriques probe[gap=.. top1=..] — la valeur laissée sur la table par
       décision, mesurée SANS bruit de chance. --probe-baseline ajoute la
       moyenne du top-k déterministe comme feature de baseline (sans biais).
    2. FENÊTRE TEMPORELLE (--seq-weight, --seq-baseline) : façon cache KV
       temporel de mikiri — un encodeur de séquences (dernières défausses
       par siège) entraîné en parallèle sur la distribution du paiement de
       manche par bins (tête « outcome » de mikiri). Jamais de gradient vers
       la policy ; sa valeur E[paiement] peut servir de feature de baseline.
    3. BONUS DE PLACEMENT (--place-profile) : façon BotScoring de mikiri —
       le reward terminal devient rang + uma (profil mikiri_b = +45/+15/-15/
       -45 pt), pour apprendre à protéger un classement large.

Invariants rl2 conservés : policy == SL au pas 0 ; tronc gelé + région de
confiance ; ancre KL adaptative ; évaluation appariée ; garde-fou rollback ;
export = SuphxModel standard (la policy n'a PAS d'entrée supplémentaire).

Limites v1 (honnêtes) : mode LOCAL uniquement (le worker distribué rl2 ne
porte ni sonde ni séquences) ; la sonde coûte ~50-100 % de collecte à
probe-frac 0.02 ; aucune preuve de gain de force — mêmes critères de
lecture que RL3.md (métriques denses, delta_rank pour la non-régression).

Parallélisme local (--collect-workers N, rl3.parallel) : N processus spawn,
chacun avec la pile rl3 complète (policy + prober + séquences) et n-envs
environnements — n-envs devient PAR worker (total = N × n-envs). Le parent
diffuse les poids à chaque update, découpe parties/éval/ctrl entre workers
et fusionne. La collecte est bit à bit celle du mode série (un worker = un
Collector complet) ; la sonde se parallélise avec le reste.

Reprise (--resume ck) : depuis un latest.pt/best.pt produit par rl3, l'état
d'entraînement complet est restauré (poids, états Adam, beta, lr, kl-target,
réseau séquentiel, compteur d'updates, garde-fous) et la boucle reprend à
upd N+1 — --total-updates reste le numéro d'update final ABSOLU (le
reprendre tel quel pour continuer le même planning d'évals/sauvegardes).
Un checkpoint SL brut (sans clé rl3_state) ne reprend que les poids, upd
repart à 1.
"""
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from mahjong_ai.rl2.train import (
    build_parser as rl2_parser, _rank_of_learners, _control_replays)
from mahjong_ai.rl2.policy import RLPolicy
from mahjong_ai.rl2.collector import (
    load_heads, load_grp, load_discard_net, load_danger_head, payoff_summary)
from mahjong_ai.rl2.update import ppo_update, measure
from mahjong_ai.rl2.auxiliary import AuxHeads, rep_update, parse_weights, TASKS
from mahjong_ai.rl2.evaluate import paired_eval
from mahjong_ai.rl2.export import export

from mahjong_ai.rl3.collector import R3Collector
from mahjong_ai.rl3.advantage import R3AdvantageEstimator
from mahjong_ai.rl3.placement import BotScoring
from mahjong_ai.rl3.probe import Prober
from mahjong_ai.rl3.temporal import (
    SideHeads, side_update, SEQ_L)


def build_parser():
    p = rl2_parser()
    p.add_argument('--place-profile', default='none',
                   help="bonus de placement terminal façon BotScoring "
                        "(mikiri) : none | uma_half | uma | mikiri_b | big")
    p.add_argument('--place-custom', nargs=4, type=float, default=None,
                   metavar=('R1', 'R2', 'R3', 'R4'),
                   help="uma personnalisée en pt Tenhou (écrase le profil)")
    p.add_argument('--place-points-per-pt', type=float, default=0.1,
                   help="1 pt Tenhou = ceci en unité moteur (0.1)")
    p.add_argument('--probe-frac', type=float, default=0.0,
                   help="fraction des défauusses learner sondées (replay "
                        "top-k jusqu'à la fin de manche ; 0.01-0.02 = "
                        "+50-100 %% de collecte ; 0 = off)")
    p.add_argument('--probe-topk', type=int, default=4,
                   help="nb de candidats top-k par sonde (+ l'action jouée)")
    p.add_argument('--probe-baseline', action='store_true',
                   help="moyenne du top-k déterministe comme feature de "
                        "baseline ridge (fonction de l'état, sans biais)")
    p.add_argument('--seq-weight', type=float, default=0.0,
                   help="> 0 : active le réseau parallèle séquentiel "
                        "(encodeur fenêtre temporelle + tête de valeur par "
                        "bins, entraîné supervisé ; 0 = off)")
    p.add_argument('--seq-baseline', action='store_true',
                   help="E[paiement de manche] prédit par le réseau "
                        "séquentiel comme feature de baseline (sans biais)")
    p.add_argument('--seq-dim', type=int, default=64,
                   help="dimension du vecteur séquentiel")
    p.add_argument('--side-lr', type=float, default=1e-3)
    p.add_argument('--collect-workers', type=int, default=1,
                   help="processus locaux de collecte (spawn) ; > 1 : chaque "
                        "worker porte la pile rl3 complète (policy+prober+"
                        "seq) et joue n-envs environnements -> n-envs est "
                        "PAR worker (total = workers × n-envs) ; l'éval "
                        "appariée et les replays de contrôle sont répartis "
                        "sur les mêmes workers")
    p.add_argument('--worker-device', default='auto',
                   help="device d'inférence des workers (auto = même device "
                        "que le parent). En cas de saturation VRAM (OOM au "
                        "premier update : CUDA error: out of memory), mettre "
                        "--worker-device cpu : les workers jouent et "
                        "infèrent sur CPU, le parent garde le GPU pour les "
                        "updates")
    # [RL3-calls] entraînement des têtes d'appels (riichi/chow/pong/kong)
    p.add_argument('--rl-calls', action='store_true',
                   help="entraîner AUSSI les têtes d'appels en policy-"
                        "gradient : échantillonnées par les têtes RL pendant "
                        "la collecte (adversaires au SL figé), même recette "
                        "que le discard (PPO clip, ancre KL avec ref figée, "
                        "GRP pur, baseline ridge commune, contrôleur KL "
                        "partagé). Reprise : les poids d'appels d'un "
                        "checkpoint rl3 avec calls sont restaurés ; les "
                        "ajouter en cours de run réinitialise Adam")
    p.add_argument('--call-train-blocks', type=int, default=None,
                   help="blocs résiduels entraînés PAR tête d'appel (défaut "
                        "= --train-blocks ; 0 = tête binaire seule ; -1 = "
                        "tronc entier)")
    p.add_argument('--export-every', type=int, default=0,
                   help="> 0 : aperçu périodique tous les N updates — "
                        "export du LATEST au format SL (discard.pt + "
                        "riichi/chow/pong/kong.pt) dans le dossier d'export "
                        "(--final-export ou <output-dir>/export), sans "
                        "attendre la 1re éval positive ni la fin du run ; "
                        "0 = off (les têtes restent visibles dans "
                        "latest.pt via la clé call_nets)")
    return p


def _seq_value_fn(side, dev):
    @torch.no_grad()
    def fn(seqs):
        out = []
        for s in range(0, len(seqs), 1024):
            x = torch.as_tensor(seqs[s:s + 1024]).long().to(dev)
            out.append(side(x)['value'].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)
    return fn


def _probe_str(info, stats):
    if not (stats['n'] or stats['err']):
        return ''
    g = info['probe_gap']
    t1 = info['probe_top1']
    return (f" probe[n={info['n_probe']} gap="
            f"{'n/a' if g != g else format(g, '+.3f')} "
            f"top1={'n/a' if t1 != t1 else format(t1, '.2f')} "
            f"err={stats['err']}]")


def _aux_gain_str(rm):
    if not rm:
        return ''
    g = ' '.join(f"{k}={v:+.3f}" if v == v else f"{k}=n/a"
                 for k, v in rm['gain'].items())
    tag = 'W' if rm['heads_only'] else ('*' if rm['stopped'] else '')
    return f" aux[{g} st={rm['steps']}{tag}]"


def train(args):
    if getattr(args, 'serve', None):
        raise SystemExit(
            "[rl3] mode distribué non supporté en v1 : le worker rl2 ne "
            "porte ni sonde ni séquences. Lancer en local (sans --serve).")
    return _train(args)


def _cpu_sd(obj):
    """Clone récursif CPU d'un state_dict (les optimiseurs ont des dicts
    imbriqués de tenseurs ; torch.load(map_location=dev) les remettra en
    place, et Adam re-caste vers le device des paramètres au chargement)."""
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_sd(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_sd(v) for v in obj)
    return obj


def build_stack(args, dev, seed=None, collector=True):
    """Pile rl3 : policy, têtes, GRP, placement, collecteur R3 et prober —
    le même câblage pour _train et pour chaque worker du pool parallèle
    (rl3.parallel, --collect-workers > 1).

    collector=False : policy seule (+ place, objet CPU sans réseau) — pour
    le parent du pool : les workers portent la pile complète, le parent
    n'a besoin que de la policy à entraîner (économie de VRAM)."""
    use_aux = args.aux_weight > 0
    use_priv = args.priv_baseline or use_aux
    use_seq = args.seq_weight > 0 or args.seq_baseline
    seed = args.seed if seed is None else int(seed)
    # [RL3-calls] têtes d'appels entraînables (init = SL, ref figée) ;
    # sans --rl-calls, RLPolicy est inchangée (comportement bit à bit).
    call_kw = {}
    if args.rl_calls:
        ctb = (args.call_train_blocks if args.call_train_blocks is not None
               else args.train_blocks)
        call_kw = {'sl_frozen': args.sl_frozen, 'call_train_blocks': ctb}
    policy = RLPolicy(args.sl_discard, dev, train_blocks=args.train_blocks,
                      temperature=args.temperature, init_from=args.resume,
                      rep_blocks=args.rep_blocks, **call_kw)
    place = BotScoring(args.place_profile, args.place_points_per_pt,
                       args.place_custom)
    if not collector:
        return SimpleNamespace(policy=policy, heads=None, grp=None,
                               place=place, col=None, prober=None)
    heads = load_heads(args.sl_frozen, dev)
    grp = (load_grp(args.grp_checkpoint, dev)
           if args.grp_checkpoint and args.reward_mode == 'grp' else None)
    col = R3Collector(policy, heads, grp=grp, n_envs=args.n_envs,
                      seed=seed, reward_mode=args.reward_mode,
                      device=dev, place=place,
                      prober=None, probe_frac=args.probe_frac,
                      seq_mode=use_seq, call_policy=args.rl_calls)
    prober = None
    if args.probe_frac > 0:
        prober = Prober(policy, heads, device=dev, topk=args.probe_topk)
        col.prober = prober
    if args.opponent_discard:
        col.opp_pool = [load_discard_net(pth, dev)
                        for pth in args.opponent_discard]
        if args.opp_include_sl:
            col.opp_pool.append(policy.ref)
    col.collect_priv = use_priv
    col.pfsp_frac = args.pfsp_frac
    col.opp_window = args.opp_window
    if args.danger_head:
        col.danger_head = load_danger_head(args.danger_head, policy, dev,
                                           allow_raw=args.allow_raw_danger)
    return SimpleNamespace(policy=policy, heads=heads, grp=grp, place=place,
                           col=col, prober=prober)


def _train(args):
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # [RL3-calls] dossier d'export SL : --final-export accepte un dossier OU
    # un chemin de fichier (.../export/discard.pt) ; defaut <output>/export.
    if args.final_export and args.final_export.endswith('.pt'):
        args.final_export = os.path.dirname(args.final_export) or '.'
    export_dir = args.final_export or os.path.join(args.output_dir, 'export')

    def do_export(ckpt_path, tag):
        try:
            export(ckpt_path, export_dir, args.sl_frozen)
        except Exception as e:
            print(f"[export] échec ({tag}) : {e}", flush=True)

    use_aux = args.aux_weight > 0
    use_priv = args.priv_baseline or use_aux
    if args.rep_blocks > 0 and not use_aux:
        raise SystemExit("--rep-blocks exige --aux-weight > 0")
    use_seq = args.seq_weight > 0 or args.seq_baseline

    if args.opponent_discard and args.learner_seats >= 4:
        raise SystemExit("--opponent-discard exige --learner-seats < 4")
    adv = R3AdvantageEstimator(rho=args.rho,
                               use_baseline=not args.no_baseline,
                               ctrl_momentum=args.ctrl_momentum,
                               priv=use_priv,
                               probe_feat=args.probe_baseline,
                               seq_feat=args.seq_baseline)
    st = build_stack(args, dev, collector=(args.collect_workers <= 1))
    policy, col, place = st.policy, st.col, st.place
    pool = None
    if args.collect_workers > 1:
        from mahjong_ai.rl3.parallel import ParallelPool
        pool = ParallelPool(args, args.collect_workers)

    def new_opt(lr):
        return torch.optim.Adam(policy.trainable_parameters(), lr=lr)

    # têtes auxiliaires rl2 (blocs rep, distillation) — inchangées
    aux, opt_rep, aux_w = None, None, {}
    if use_aux:
        aux_w = parse_weights(args.aux_tasks)
        aux = AuxHeads(policy.arch['channels'], args.aux_hidden,
                       tasks=[k for k in TASKS if k in aux_w]).to(dev)
        if args.resume:
            ck_r = torch.load(args.resume, map_location=dev,
                              weights_only=False)
            if isinstance(ck_r, dict) and 'aux' in ck_r:
                try:
                    aux.load_state_dict(ck_r['aux'])
                except Exception as e:
                    print(f"[rl3] têtes auxiliaires NON reprises ({e})",
                          flush=True)
        groups = [{'params': list(aux.parameters()), 'lr': args.aux_head_lr}]
        if policy.rep_parameters():
            groups.append({'params': policy.rep_parameters(),
                           'lr': args.rep_lr})
        opt_rep = torch.optim.Adam(groups)

    # réseau parallèle séquentiel (façon mikiri) — jamais de gradient policy
    side, opt_side = None, None
    if use_seq:
        side = SideHeads(dim=args.seq_dim).to(dev)
        opt_side = torch.optim.Adam(side.parameters(), lr=args.side_lr)

    def save_ck(path, **kw):
        if aux is not None:
            kw['aux'] = {k: v.detach().cpu().clone()
                         for k, v in aux.state_dict().items()}
            kw['aux_cfg'] = aux.config()
        if side is not None:
            kw['rl3_side'] = {k: v.detach().cpu().clone()
                              for k, v in side.state_dict().items()}
            kw['rl3_side_cfg'] = side.config()
        # état d'entraînement rl3 -> --resume reprend au numero d'update
        # courant (poids, Adam, beta, lr, kl-target, garde-fous), pas a 0
        kw['rl3_state'] = {
            'upd': int(kw.get('step', 0) or 0),
            'beta': beta, 'lr': lr, 'kl_target': kl_target,
            'pos_streak': pos_streak, 'stop0_streak': stop0_streak,
            'strikes': strikes, 'best_delta': best_delta,
            'calls_on': policy.calls is not None,
        }
        kw['rl3_opt'] = _cpu_sd(opt.state_dict())
        if opt_side is not None:
            kw['rl3_opt_side'] = _cpu_sd(opt_side.state_dict())
        if opt_rep is not None:
            kw['rl3_opt_rep'] = _cpu_sd(opt_rep.state_dict())
        policy.save(path, **kw)

    lr = args.lr
    opt = new_opt(lr)
    beta = args.beta_ref
    kl_target = float(args.kl_target)
    pos_streak = 0
    stop0_streak = 0
    opp_names = ([os.path.basename(pth)
                  for pth in (args.opponent_discard or [])]
                 + (['SL'] if args.opp_include_sl else []))
    best_sd = policy.full_state_dict()          # discard + têtes d'appels
    best_delta = 0.0
    strikes = 0
    cache = {}
    start_upd = 0
    if args.resume:
        ck_r = torch.load(args.resume, map_location=dev, weights_only=False)
        st = ck_r.get('rl3_state') if isinstance(ck_r, dict) else None
        if st:
            # reprise complète d'un checkpoint rl3 : compteurs et états
            start_upd = int(st.get('upd', 0))
            lr = float(st.get('lr', lr))
            beta = float(st.get('beta', beta))
            kl_target = float(st.get('kl_target', kl_target))
            pos_streak = int(st.get('pos_streak', 0))
            stop0_streak = int(st.get('stop0_streak', 0))
            strikes = int(st.get('strikes', 0))
            best_delta = float(st.get('best_delta', 0.0))
            for g_ in opt.param_groups:
                g_['lr'] = lr
            resumed = []
            # [RL3-calls] ajout/retrait des têtes d'appels depuis le ckpt :
            # les paramètres d'Adam ne correspondent plus -> réinitialiser.
            adam_ok = bool(st.get('calls_on', False)) == \
                (policy.calls is not None)
            if policy.calls is not None and not st.get('calls_on', False):
                print("[rl3-calls] têtes d'appels initialisées au SL "
                      "(checkpoint sans --rl-calls) ; Adam réinitialisé",
                      flush=True)
            elif st.get('calls_on', False) and policy.calls is None:
                print("[rl3-calls] checkpoint AVEC têtes d'appels mais "
                      "--rl-calls absent : elles restent au SL figé",
                      flush=True)
            if adam_ok:
                try:
                    opt.load_state_dict(_cpu_sd(ck_r['rl3_opt']))
                    resumed.append('Adam')
                except Exception as e:
                    print(f"[rl3] état Adam NON repris ({e})", flush=True)
            if side is not None and 'rl3_side' in ck_r:
                try:
                    side.load_state_dict(ck_r['rl3_side'])
                    if 'rl3_opt_side' in ck_r:
                        opt_side.load_state_dict(
                            _cpu_sd(ck_r['rl3_opt_side']))
                    resumed.append('side')
                except Exception as e:
                    print(f"[rl3] réseau séquentiel NON repris ({e})",
                          flush=True)
            if aux is not None and 'rl3_opt_rep' in ck_r:
                try:
                    opt_rep.load_state_dict(_cpu_sd(ck_r['rl3_opt_rep']))
                    resumed.append('aux')
                except Exception as e:
                    print(f"[rl3] état Adam aux NON repris ({e})", flush=True)
            # garde-fou : relier best_sd au best.pt existant (meilleur delta)
            best_p = os.path.join(args.output_dir, 'best.pt')
            if best_delta > 0 and os.path.isfile(best_p):
                try:
                    ck_b = torch.load(best_p, map_location='cpu',
                                      weights_only=False)
                    d_b = float(ck_b.get('delta_rank', 0.0))
                    if d_b >= best_delta:
                        best_sd = dict(ck_b['policy'])
                        # [RL3-calls] best.pt porte les têtes d'appels :
                        # les remettre dans le snapshot de rollback
                        for h, csd in (ck_b.get('call_nets') or {}).items():
                            for k, v in csd.items():
                                best_sd[f'call_{h}.{k}'] = v
                        best_delta = d_b
                        resumed.append('best.pt')
                except Exception as e:
                    print(f"[rl3] best.pt non relu ({e})", flush=True)
            print(f"[rl3] reprise : upd {start_upd} -> "
                  f"{args.total_updates}, beta={beta:g}, lr={lr:g}, "
                  f"kl-target={kl_target:g}, best_delta={best_delta:+.3f} "
                  f"({', '.join(resumed) or 'poids seuls'})", flush=True)
        else:
            print("[rl3] checkpoint sans état rl3 (SL brut) : reprise des "
                  "poids seuls, upd repart à 1", flush=True)
    if start_upd >= args.total_updates:
        print(f"[rl3] upd {start_upd} >= total-updates "
              f"{args.total_updates} : rien à entraîner — monter "
              f"--total-updates.", flush=True)
        if pool is not None:
            pool.close()
        return policy
    print(f"[rl3] dev={dev} params entraînables={policy.n_trainable():,} "
          f"lr={lr:g} T={args.temperature} reward={args.reward_mode} "
          f"pfsp={args.pfsp_frac:g} ctrl={args.ctrl_frac:g} "
          f"{place.describe() if place.active() else 'place=none'} "
          f"probe={args.probe_frac:g}/top{args.probe_topk}"
          f"{'+baseline' if args.probe_baseline else ''} "
          f"seq={'on' if use_seq else 'off'}"
          f"{'+baseline' if args.seq_baseline else ''}"
          f"{f' w={args.collect_workers}x{args.n_envs}' if args.collect_workers > 1 else ''}"
          f"{f' | RL3 priv={use_priv} aux={sorted(aux_w)} rep_blocks={args.rep_blocks}' if use_priv else ''}",
          flush=True)
    if policy.calls is not None:
        print(f"[rl3-calls] {policy.describe_calls()} — appels learner "
              f"échantillonnés par les têtes RL (adversaires au SL figé), "
              f"ancre KL partagée avec le discard", flush=True)

    t0 = time.time()
    for upd in range(start_upd + 1, args.total_updates + 1):
        tc0 = time.time()
        if pool is not None:
            pool.sync(policy)
            eps = pool.play(args.games_per_update, args.learner_seats,
                            seed=args.seed + upd * 10_000)
            t_ctrl = pool.control_replays(eps, args.ctrl_frac,
                                          args.learner_seats,
                                          args.seed + upd)
        else:
            eps = col.play(args.games_per_update, args.learner_seats,
                           mode='train')
            t_ctrl = _control_replays(col, eps, args.ctrl_frac,
                                      args.learner_seats, args.seed + upd)
        t_col = time.time() - tc0
        tb0 = time.time()
        if side is not None:
            adv.seq_value_fn = _seq_value_fn(side, dev)
        batch = adv.build(eps)
        t_build = time.time() - tb0
        if batch is None:
            continue
        tu0 = time.time()
        m = ppo_update(policy, opt, batch, dev, epochs=args.epochs,
                       minibatch=args.minibatch, clip_eps=args.clip_eps,
                       target_kl=args.target_kl, beta_ref=beta,
                       ent_coef=args.ent_coef, grad_clip=args.grad_clip,
                       measure_gns=args.measure_gns)
        rm = None
        if aux is not None:
            rm = rep_update(policy, aux, opt_rep, batch, dev, aux_w,
                            aux_weight=args.aux_weight,
                            kl_weight=args.rep_kl, kl_max=args.rep_kl_max,
                            epochs=args.rep_epochs, minibatch=args.minibatch,
                            heads_only=(upd <= args.aux_warmup))
        sm = None
        if side is not None:
            side.eval()
            sm = side_update(side, opt_side, batch, dev,
                             weight=args.seq_weight,
                             minibatch=args.minibatch)
        t_upd = time.time() - tu0
        tm0 = time.time()
        ms = measure(policy, batch, dev, max_n=args.measure_max)
        t_meas = time.time() - tm0
        if ms['kl_ref'] > 1.5 * kl_target:
            beta = min(beta * args.beta_factor, 100.0)
        elif ms['kl_ref'] < kl_target / 1.5:
            beta = max(beta / args.beta_factor, args.beta_min)
        if args.lr_decay_updates and upd % args.lr_decay_updates == 0:
            lr *= args.lr_decay
            for g_ in opt.param_groups:
                g_['lr'] = lr
            print(f"[lr] décroissance programmée -> lr={lr:g}", flush=True)
        i = batch['info']
        pstats = pool.probe_stats if pool is not None else col.probe_stats
        ctrl_s = (f" evC={i['ev_ctrl']:+.3f} bC={i['ctrl_beta']:.2f}"
                  f" nC={i['n_ctrl']}"
                  if i.get('n_ctrl') else '')
        vr_s = ''
        if sm is not None:
            g = sm['gain']
            vr_s = f" vr[gain={'n/a' if g != g else format(g, '+.3f')}" \
                   f" steps={sm['steps']}]"
        # [RL3-calls] métriques de la famille appels (diagnostic ; la klSL
        # affichée reste la moyenne pondérée de toutes les décisions)
        cstat = ''
        if policy.calls is not None and i.get('n_calls'):
            kc = m.get('kl_ref_calls')
            ac = ms.get('sl_agree_calls')
            cstat = (f" nCall={i['n_calls']}"
                     f" klC={'n/a' if kc is None else format(kc, '.4f')}"
                     f" agrC={'n/a' if ac is None else format(ac, '.3f')}")
        print(f"[upd {upd:4d}] n={i['n']} rk={_rank_of_learners(eps):.2f} "
              f"G.sd={i['g_std']:.2f} ev={i['ev']:+.3f}({i['baseline']})"
              f"{ctrl_s} "
              f"klold={m['kl_old']:.4f} klSL={ms['kl_ref']:.4f} "
              f"agree={ms['sl_agree']:.3f} H={ms['entropy']:.3f} "
              f"{cstat} "
              f"clip={m['clip']:.2f} gn={m['gnorm']:.2f} "
              f"steps={m['n_steps']}{'*' if m['early_stop'] else ''} "
              f"beta={beta:.3g} drift={policy.weight_drift():.2e}"
              f"{_probe_str(i, pstats)}{vr_s}"
              f"{_aux_gain_str(rm)} "
              f"[collecte {t_col:.0f}s"
              f"{f' | ctrl {t_ctrl:.0f}s' if t_ctrl else ''}"
              f" | build {t_build:.1f}s | update {t_upd:.0f}s "
              f"| mesure {t_meas:.1f}s] "
              f"[{time.time()-t0:.0f}s]", flush=True)
        if m['early_stop'] and m.get('n_epochs', 2) == 1:
            stop0_streak += 1
            if stop0_streak == 20:
                print("[CONSEIL] early-stop au 1er epoch sur 20 updates "
                      "consécutifs : monter --kl-target ou --kl-target-max",
                      flush=True)
        else:
            stop0_streak = 0

        if args.save_every and upd % args.save_every == 0:
            save_ck(os.path.join(args.output_dir, 'latest.pt'), step=upd)
            # [RL3-calls] rendre visible ce que contient latest.pt : les
            # têtes d'appels SONT dedans (clé call_nets), comme l'état Adam
            # et rl3_state — le dossier n'affiche qu'un seul fichier, c'est
            # normal (best.pt n'apparaît qu'à la 1re éval positive).
            heads_s = (','.join(sorted(policy.calls))
                       if policy.calls is not None else 'off')
            print(f"[save] latest.pt (discard + appels [{heads_s}] + Adam "
                  f"+ état de reprise)", flush=True)
            if args.export_every and upd % args.export_every == 0:
                do_export(os.path.join(args.output_dir, 'latest.pt'),
                          'aperçu latest')

        if upd % args.eval_every == 0:
            if pool is not None:
                pool.sync(policy)
                ev = pool.paired_eval(args.eval_games,
                                      seed_base=10_000_000 + upd * 1000)
            else:
                ev = paired_eval(col, args.eval_games,
                                 seed_base=10_000_000 + upd * 1000,
                                 cache=cache)
            d, se = ev['delta_rank'], ev['se']
            print(f"[EVAL {upd}] rank cand={ev['rank_cand']:.3f} "
                  f"SL={ev['rank_sl']:.3f}  delta={d:+.3f}+-{se:.3f} "
                  f"(pts {ev['delta_pts']:+.2f}) "
                  f"identiques={ev['identical']}", flush=True)
            for ln in payoff_summary(eps, opp_names):
                print(f"  [PAYOFF] {ln}", flush=True)
            if d > 0:
                pos_streak += 1
            else:
                pos_streak = 0
            if (args.kl_target_max > 0
                    and pos_streak >= args.kl_relax_streak
                    and kl_target < args.kl_target_max):
                kl_target = min(kl_target * 2.0, args.kl_target_max)
                pos_streak = 0
                print(f"[T5] {args.kl_relax_streak} évals positives "
                      f"consécutives -> kl-target={kl_target:g}", flush=True)
            save_ck(os.path.join(args.output_dir, 'latest.pt'), step=upd)
            if d + args.rollback_sigma * se < 0:
                strikes += 1
                print(f"[GARDE-FOU] significativement PIRE que le SL "
                      f"-> rollback (strike {strikes}/{args.max_strikes})",
                      flush=True)
                policy.load_state_dict(best_sd)
                lr *= 0.5
                opt = new_opt(lr)
                if strikes >= args.max_strikes:
                    print("[GARDE-FOU] trop de strikes : arrêt", flush=True)
                    break
            elif d > best_delta:
                best_delta = d
                # [RL3-calls] snapshot de rollback COMPLET : discard + têtes
                # d'appels (l'ancien state_dict() perdait les appels -> un
                # garde-fou ultérieur les aurait laissés à leurs poids
                # divergés pendant que le discard revenait en arrière).
                best_sd = policy.full_state_dict()
                save_ck(os.path.join(args.output_dir, 'best.pt'),
                        step=upd, delta_rank=d, se=se)
                print(f"[BEST] delta={d:+.3f} sauvegardé", flush=True)
                # export servi dès le 1er best : discard.pt + les 4 têtes au
                # format SL, sans attendre la fin du run (l'export final
                # réécrira le même contenu depuis best.pt).
                do_export(os.path.join(args.output_dir, 'best.pt'), 'best')

    if pool is not None:
        pool.close()
    best = os.path.join(args.output_dir, 'best.pt')
    if not os.path.isfile(best):
        print("[rl3] aucun candidat meilleur que le SL : best.pt absent "
              "(garder le SL).", flush=True)
    elif args.final_export:
        export(best, args.final_export, args.sl_frozen)
    return policy


if __name__ == '__main__':
    train(build_parser().parse_args())
