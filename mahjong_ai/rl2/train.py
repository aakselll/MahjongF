"""Orchestrateur rl2 : fine-tuning RL d'un SL discard, sans dérive.

    python -m mahjong_ai.rl2.train \
        --sl-discard checkpoints/sl_tonpusen_light/discard.pt \
        --sl-frozen  checkpoints/sl_tonpusen_light \
        --grp-checkpoint checkpoints/grp_tonpusen.pt \
        --output-dir checkpoints/rl2_run1

Boucle : collecter -> avantages (baseline ridge) -> UN update PPO sous région
de confiance -> (périodiquement) évaluation appariée vs SL + garde-fou.

Garde-fou (règle d'or : ne jamais livrer pire que le SL) :
  * best.pt = meilleur candidat mesuré (initialement le SL lui-même) ;
  * si delta_rank + k*SE < 0 (significativement PIRE que le SL) -> rollback sur
    best, reset Adam, LR / 2, strike ; `--max-strikes` strikes -> arrêt ;
  * le coefficient KL beta_ref est adapté pour tenir KL(pi||SL) ~ --kl-target.
"""
import argparse
import os
import time

import numpy as np
import torch

from mahjong_ai.rl2.policy import RLPolicy
from mahjong_ai.rl2.collector import (
    Collector, load_heads, load_grp, load_discard_net, load_danger_head,
    payoff_summary)
from mahjong_ai.rl2.advantage import AdvantageEstimator
from mahjong_ai.rl2.update import ppo_update, measure
from mahjong_ai.rl2.auxiliary import AuxHeads, rep_update, parse_weights, TASKS
from mahjong_ai.rl2.evaluate import paired_eval
from mahjong_ai.rl2.export import export
from mahjong_ai.rl2.dist import (
    add_dist_args, launch_hub, stop_local_workers, HEAD_NAMES)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--sl-discard', required=True)
    p.add_argument('--sl-frozen', required=True,
                   help="dossier des têtes SL riichi/chow/pong/kong")
    p.add_argument('--grp-checkpoint', default=None)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--resume', default=None, help="checkpoint rl2 à reprendre")
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=0)
    # collecte
    p.add_argument('--n-envs', type=int, default=16)
    p.add_argument('--games-per-update', type=int, default=96)
    p.add_argument('--total-updates', type=int, default=2000)
    p.add_argument('--learner-seats', type=int, default=1, choices=[1, 2, 3, 4],
                   help="1 = 1 RL vs 3 SL (défaut) ; 4 = self-play (4x données)")
    p.add_argument('--temperature', type=float, default=0.8,
                   help="la policy EST softmax(logits/T) ; T<1 rapproche le "
                        "jeu échantillonné de l'argmax du déploiement")
    p.add_argument('--opponent-discard', nargs='+', default=None,
                   help="un ou plusieurs discard.pt (autre lignée SL, run rl2 "
                        "précédent...) : chaque siège non-learner d'une partie "
                        "d'ENTRAÎNEMENT en tire un au hasard. Nécessite "
                        "--learner-seats < 4. Les évaluations restent contre "
                        "le SL de départ.")
    p.add_argument('--opp-include-sl', action='store_true',
                   help="ajoute aussi le SL de départ au pool d'adversaires")
    p.add_argument('--reward-mode', default='grp',
                   choices=['grp', 'score', 'rank'])
    p.add_argument('--rho', type=float, default=0.0,
                   help="escompte des manches futures (0 = manche seule)")
    p.add_argument('--no-baseline', action='store_true')
    # [T3] PFSP : priorisation des adversaires du pool
    p.add_argument('--pfsp-frac', type=float, default=0.7,
                   help="part du tirage d'adversaires pondérée par f_var = "
                        "p(1-p) (le reste uniforme pour la couverture ; 0 = "
                        "tirage uniforme historique)")
    p.add_argument('--opp-window', type=int, default=2000,
                   help="fenêtre glissante de résultats par adversaire pour "
                        "le taux de victoire PFSP")
    # [T1] control variate apparié (duplicate)
    p.add_argument('--ctrl-frac', type=float, default=0.0,
                   help="fraction des parties d'entraînement REJOUÉE par le "
                        "SL de départ sur les mêmes donnes (control variate "
                        "sur les avantages ; 0 = off ; 0.25-0.5 conseillé ; "
                        "surcoût de collecte ~frac)")
    p.add_argument('--ctrl-momentum', type=float, default=0.9,
                   help="EWMA de beta et E[G_sl] du control variate")
    # [T2] tête de danger comme feature de baseline (optionnel)
    p.add_argument('--danger-head', default=None,
                   help="checkpoint danger_head CALIBRÉ (clé 'calib') : ajoute "
                        "p(deal-in) max/moyenne sur tuiles légales aux "
                        "features de la baseline (+ forward sur le tronc SL "
                        "par décision collectée)")
    p.add_argument('--allow-raw-danger', action='store_true',
                   help="accepter une tête danger SANS calibration (déconseillé)")
    # [T5] relâchement progressif de la région de confiance
    p.add_argument('--kl-target-max', type=float, default=0.0,
                   help="plafond de kl-target pour l'auto-relaxation (0 = "
                        "off) : après --kl-relax-streak évaluations positives "
                        "consécutives, kl-target double jusqu'à ce plafond")
    p.add_argument('--kl-relax-streak', type=int, default=3)
    p.add_argument('--lr-decay', type=float, default=0.5,
                   help="facteur de décroissance du lr (type Suphx fin de run)")
    p.add_argument('--lr-decay-updates', type=int, default=0,
                   help="applique --lr-decay toutes les N updates (0 = off)")
    p.add_argument('--measure-gns', action='store_true',
                   help="estime la taille de batch utile (gradient noise "
                        "scale) sur le premier epoch de chaque update")
    # optimisation / région de confiance
    p.add_argument('--train-blocks', type=int, default=3,
                   help="derniers blocs résiduels entraînés (-1 = tout)")
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--clip-eps', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.003,
                   help="arrêt anticipé PPO si KL(old->new) > 1.5x (0 = off)")
    p.add_argument('--beta-ref', type=float, default=0.1)
    p.add_argument('--kl-target', type=float, default=0.01,
                   help="KL(pi||SL) visée ; beta_ref s'adapte")
    p.add_argument('--beta-min', type=float, default=0.01,
                   help="plancher du coefficient KL adaptatif (évite que beta "
                        "s'effondre puis remonte en dents de scie)")
    p.add_argument('--beta-factor', type=float, default=2.0,
                   help="facteur multiplicatif d'adaptation de beta")
    p.add_argument('--measure-max', type=int, default=4096,
                   help="nb d'états max pour les métriques klSL/agree/H "
                        "(sous-échantillon : évite un forward complet sur "
                        "tout le batch, coûteux avec de gros batchs)")
    p.add_argument('--ent-coef', type=float, default=0.0)
    p.add_argument('--grad-clip', type=float, default=0.5)
    # évaluation / garde-fou
    p.add_argument('--save-every', type=int, default=20,
                   help="sauvegarde latest.pt toutes les N updates (en plus des "
                        "évaluations) : évite de perdre des heures si le run "
                        "est interrompu entre deux évaluations")
    p.add_argument('--eval-every', type=int, default=20)
    p.add_argument('--eval-games', type=int, default=400)
    p.add_argument('--rollback-sigma', type=float, default=2.0)
    p.add_argument('--max-strikes', type=int, default=3)
    p.add_argument('--final-export', default=None,
                   help="dossier où exporter le best au format SL (tolère "
                        "un chemin de fichier .../discard.pt)")
    # [RL3] signaux privilégiés : baseline informée + tâches auxiliaires
    p.add_argument('--priv-baseline', action='store_true',
                   help="capture l'état caché du simulateur (mains/attentes "
                        "adverses) à chaque décision learner et l'ajoute à "
                        "la baseline ridge (sans biais : fonction de l'état, "
                        "jamais de l'action). ~1 ms/décision.")
    p.add_argument('--aux-weight', type=float, default=0.0,
                   help="> 0 : active les têtes auxiliaires (mains adverses, "
                        "attentes, tenpai, rang final) entraînées en "
                        "supervisé sur les features intermédiaires ; implique "
                        "--priv-baseline. 0 = off (comportement rl2 inchangé)")
    p.add_argument('--aux-tasks', default=None,
                   help="poids par tâche, ex. 'oh=1,wt=1,tp=0.5,rk=0.2' "
                        f"(tâches : {','.join(TASKS)} ; poids 0 = off)")
    p.add_argument('--aux-hidden', type=int, default=256)
    p.add_argument('--aux-head-lr', type=float, default=1e-3,
                   help="lr des têtes auxiliaires (initialisées au hasard)")
    p.add_argument('--aux-warmup', type=int, default=10,
                   help="updates où SEULES les têtes apprennent (tronc "
                        "intact) : sonde de ce que le SL encode déjà, et "
                        "évite qu'une tête aléatoire déforme le tronc")
    p.add_argument('--rep-blocks', type=int, default=0,
                   help="nb de blocs juste sous les blocs PPO entraînés par "
                        "le gradient AUXILIAIRE seulement (jamais par PPO). "
                        "0 = têtes seules (sonde)")
    p.add_argument('--rep-lr', type=float, default=3e-6)
    p.add_argument('--rep-epochs', type=int, default=1)
    p.add_argument('--rep-kl', type=float, default=1.0,
                   help="poids de la distillation KL(pi_avant||pi_après) qui "
                        "préserve le comportement pendant l'étape rep")
    p.add_argument('--rep-kl-max', type=float, default=0.005,
                   help="arrêt anticipé de l'étape rep si KL > 1.5x ceci")
    add_dist_args(p)
    return p


def _aux_str(rm, policy):
    """[RL3] segment de log : gain hors-échantillon par tâche (fraction
    d'incertitude retirée vs prédicteur constant), KL de préservation,
    étapes et dérive des blocs rep. W = échauffement (têtes seules)."""
    if not rm:
        return ''
    g = ' '.join(f"{k}=" + ('n/a' if v != v else '<-9' if v < -9
                            else format(v, '+.3f'))
                 for k, v in rm['gain'].items())
    tag = 'W' if rm['heads_only'] else ('*' if rm['stopped'] else '')
    rd = '' if rm['heads_only'] else (
        f" klT={rm['kl_t']:.4f} rd={policy.rep_drift():.1e}")
    return f" aux[{g}{rd} st={rm['steps']}{tag}]"


def significantly_worse(delta, se, sigma):
    """Garde-fou : le candidat est-il significativement PIRE que le SL ?
    delta > 0 = mieux que le SL. Vrai si delta + sigma*se < 0."""
    return delta + sigma * se < 0


def _rank_of_learners(eps):
    return float(np.mean([e['final_rank'][s]
                          for e in eps for s in e['learners']]))


def _control_replays(col, eps, frac, learner_seats, seed):
    """[T1] Rejoue une fraction des parties d'entraînement avec le SL de
    départ (argmax) sur les MÊMES graines / sièges / adversaires du pool et
    attache les retours de manche du SL à chaque épisode (ctrl_rewards).
    G_sl ne dépend d'aucune action du candidat -> control variate non
    biaisé. En local, les adversaires du pool sont reproduits à
    l'identique (opp_map) ; en distribué, le replay est approché avec les
    adversaires SL (le protocole hub ne route pas les adversaires)."""
    if frac <= 0 or not eps:
        return 0.0
    rng_c = np.random.RandomState(seed * 100003 + 17)
    k = int(round(frac * len(eps)))
    if k <= 0:
        return 0.0
    sel = [eps[i] for i in rng_c.choice(len(eps), size=k, replace=False)]
    t0 = time.time()
    replays = col.play(
        len(sel), learner_seats, mode='eval', learner_net='ref',
        seeds=[e['seed'] for e in sel],
        seats=[list(e['learners']) for e in sel],
        opp_map=[e.get('opps') or {} for e in sel],
        keep_rounds=True)      # distribué : garder G_sl par manche
    by_seed = {r['seed']: r for r in replays}
    n_att = 0
    for e in sel:
        r = by_seed.get(e['seed'])
        if r is None:
            continue
        e['ctrl_rewards'] = dict(r['round_rewards'])
        n_att += 1
    return time.time() - t0


def train(args):
    ctx = {}
    try:
        return _train(args, ctx)
    finally:
        if ctx.get('hub') is not None:
            ctx['hub'].close()
            stop_local_workers(ctx.get('procs', []))


def _train(args, ctx):
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    use_aux = args.aux_weight > 0
    use_priv = args.priv_baseline or use_aux
    if args.rep_blocks > 0 and not use_aux:
        raise SystemExit("--rep-blocks exige --aux-weight > 0")
    policy = RLPolicy(args.sl_discard, dev, train_blocks=args.train_blocks,
                      temperature=args.temperature, init_from=args.resume,
                      rep_blocks=args.rep_blocks)
    if args.opponent_discard and args.learner_seats >= 4:
        raise SystemExit("--opponent-discard exige --learner-seats < 4 "
                         "(avec 4 sièges appris il n'y a pas d'adversaire)")
    adv = AdvantageEstimator(rho=args.rho, use_baseline=not args.no_baseline,
                             ctrl_momentum=args.ctrl_momentum,
                             priv=use_priv)
    hub, procs = None, []
    if args.serve:
        opp = args.opponent_discard or []
        files = {'sl_discard': args.sl_discard, 'init_policy': args.resume,
                 'grp': (args.grp_checkpoint
                         if args.reward_mode == 'grp' else None)}
        for h in HEAD_NAMES:
            files[h] = os.path.join(args.sl_frozen, f'{h}.pt')
        for i, pth in enumerate(opp):
            files[f'pool{i}'] = pth
        cfg = {'train_blocks': args.train_blocks,
               'temperature': args.temperature,
               'reward_mode': args.reward_mode,
               'pool': [f'pool{i}' for i in range(len(opp))],
               'pool_include_sl': bool(opp and args.opp_include_sl),
               'priv_labels': bool(use_priv),
               'eval_opp': None}
        hub, col, procs = launch_hub(args, files, cfg, args.reward_mode,
                                     args.seed)
        ctx['hub'], ctx['procs'] = hub, procs
        col.sync(policy)               # version 0 = poids initiaux (init_policy)
    else:
        heads = load_heads(args.sl_frozen, dev)
        grp = (load_grp(args.grp_checkpoint, dev)
               if args.grp_checkpoint and args.reward_mode == 'grp' else None)
        col = Collector(policy, heads, grp=grp, n_envs=args.n_envs,
                        seed=args.seed, reward_mode=args.reward_mode,
                        device=dev)
        if args.opponent_discard:
            col.opp_pool = [load_discard_net(pth, dev)
                            for pth in args.opponent_discard]
            if args.opp_include_sl:
                col.opp_pool.append(policy.ref)
            print(f"[rl2] pool d'adversaires ({len(col.opp_pool)}) : "
                  f"{args.opponent_discard}"
                  f"{' + SL de départ' if args.opp_include_sl else ''}",
                  flush=True)
        col.collect_priv = use_priv             # [RL3]
        col.pfsp_frac = args.pfsp_frac          # [T3]
        col.opp_window = args.opp_window
        if args.danger_head:                    # [T2]
            col.danger_head = load_danger_head(args.danger_head, policy, dev,
                                               allow_raw=args.allow_raw_danger)

    def new_opt(lr):
        return torch.optim.Adam(policy.trainable_parameters(), lr=lr)

    # [RL3] têtes auxiliaires + optimiseur de représentation (séparé de PPO)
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
                    print("[rl3] têtes auxiliaires reprises", flush=True)
                except Exception as e:           # config de tâches changée
                    print(f"[rl3] têtes auxiliaires NON reprises ({e})",
                          flush=True)
        groups = [{'params': list(aux.parameters()), 'lr': args.aux_head_lr}]
        if policy.rep_parameters():
            groups.append({'params': policy.rep_parameters(),
                           'lr': args.rep_lr})
        opt_rep = torch.optim.Adam(groups)

    def save_ck(path, **kw):
        if aux is not None:
            kw['aux'] = {k: v.detach().cpu().clone()
                         for k, v in aux.state_dict().items()}
            kw['aux_cfg'] = aux.config()
        policy.save(path, **kw)

    lr = args.lr
    opt = new_opt(lr)
    beta = args.beta_ref
    kl_target = float(args.kl_target)           # [T5] mutable (auto-relaxation)
    pos_streak = 0
    stop0_streak = 0
    opp_names = ([os.path.basename(pth)
                  for pth in (args.opponent_discard or [])]
                 + (['SL'] if args.opp_include_sl else []))
    best_sd = policy.state_dict()
    best_delta = 0.0
    strikes = 0
    cache = {}
    print(f"[rl2] dev={dev} params entraînables={policy.n_trainable():,} "
          f"(blocs {policy.first_trainable}..{policy.arch['n_blocks']-1}+tête) "
          f"lr={lr:g} T={args.temperature} reward={col.reward_mode} "
          f"pfsp={args.pfsp_frac:g} ctrl={args.ctrl_frac:g}"
          f"{f' | RL3 priv={use_priv} aux={sorted(aux_w)} rep_blocks={args.rep_blocks}' if use_priv else ''}",
          flush=True)

    t0 = time.time()
    for upd in range(1, args.total_updates + 1):
        tc0 = time.time()
        eps = col.play(args.games_per_update, args.learner_seats,
                       mode='train')
        t_col = time.time() - tc0
        t_ctrl = _control_replays(col, eps, args.ctrl_frac,
                                  args.learner_seats, args.seed + upd)
        tb0 = time.time()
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
        if aux is not None:                                       # [RL3]
            rm = rep_update(policy, aux, opt_rep, batch, dev, aux_w,
                            aux_weight=args.aux_weight,
                            kl_weight=args.rep_kl, kl_max=args.rep_kl_max,
                            epochs=args.rep_epochs, minibatch=args.minibatch,
                            heads_only=(upd <= args.aux_warmup))
        if hub is not None:
            col.sync(policy)           # publie les nouveaux poids aux workers
        t_upd = time.time() - tu0
        tm0 = time.time()
        ms = measure(policy, batch, dev, max_n=args.measure_max)
        t_meas = time.time() - tm0
        # --- KL cible vers le SL : beta s'adapte ---
        if ms['kl_ref'] > 1.5 * kl_target:
            beta = min(beta * args.beta_factor, 100.0)
        elif ms['kl_ref'] < kl_target / 1.5:
            beta = max(beta / args.beta_factor, args.beta_min)
        # --- [T5] décroissance programmée du lr ---
        if args.lr_decay_updates and upd % args.lr_decay_updates == 0:
            lr *= args.lr_decay
            for g_ in opt.param_groups:
                g_['lr'] = lr
            print(f"[lr] décroissance programmée -> lr={lr:g}", flush=True)
        i = batch['info']
        gns_s = (f" gns={m['gns']:.3g}({m['gns_n']})"
                 if 'gns' in m else '')
        ctrl_s = (f" evC={i['ev_ctrl']:+.3f} bC={i['ctrl_beta']:.2f}"
                  f" nC={i['n_ctrl']}"
                  if i.get('n_ctrl') else '')
        print(f"[upd {upd:4d}] n={i['n']} rk={_rank_of_learners(eps):.2f} "
              f"G.sd={i['g_std']:.2f} ev={i['ev']:+.3f}({i['baseline']})"
              f"{ctrl_s} "
              f"klold={m['kl_old']:.4f} klSL={ms['kl_ref']:.4f} "
              f"agree={ms['sl_agree']:.3f} H={ms['entropy']:.3f} "
              f"clip={m['clip']:.2f} gn={m['gnorm']:.2f} "
              f"steps={m['n_steps']}{'*' if m['early_stop'] else ''} "
              f"beta={beta:.3g} drift={policy.weight_drift():.2e}"
              f"{gns_s}{_aux_str(rm, policy)} "
              f"[collecte {t_col:.0f}s"
              f"{f' | ctrl {t_ctrl:.0f}s' if t_ctrl else ''}"
              f" | build {t_build:.1f}s | update {t_upd:.0f}s "
              f"| mesure {t_meas:.1f}s"
              f"{f' | workers {hub.n_workers()}' if hub else ''}] "
              f"[{time.time()-t0:.0f}s]", flush=True)
        # --- [T10] indicateur : early-stop systématique dès le 1er epoch ---
        if m['early_stop'] and m.get('n_epochs', 2) == 1:
            stop0_streak += 1
            if stop0_streak == 20:
                print("[CONSEIL] early-stop au 1er epoch sur 20 updates "
                      "consécutifs : la cible KL est le goulot, pas le lr "
                      "(T5 : monter --kl-target ou armer --kl-target-max)",
                      flush=True)
        else:
            stop0_streak = 0

        if args.save_every and upd % args.save_every == 0:
            save_ck(os.path.join(args.output_dir, 'latest.pt'), step=upd)

        if upd % args.eval_every == 0:
            ev = paired_eval(col, args.eval_games,
                             seed_base=10_000_000 + upd * 1000, cache=cache)
            d, se = ev['delta_rank'], ev['se']
            print(f"[EVAL {upd}] rank cand={ev['rank_cand']:.3f} "
                  f"SL={ev['rank_sl']:.3f}  delta={d:+.3f}+-{se:.3f} "
                  f"(pts {ev['delta_pts']:+.2f}) "
                  f"identiques={ev['identical']}", flush=True)
            # [T3 instrumentation] matrice de payoff par adversaire du pool
            for ln in payoff_summary(eps, opp_names):
                print(f"  [PAYOFF] {ln}", flush=True)
            # [T5] auto-relaxation : N évals positives consécutives ->
            # kl-target double (plafonnée) ; une seule molette à la fois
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
                      f"consécutives -> kl-target={kl_target:g} "
                      f"(région de confiance élargie)", flush=True)
            save_ck(os.path.join(args.output_dir, 'latest.pt'), step=upd)
            if significantly_worse(d, se, args.rollback_sigma):
                strikes += 1
                print(f"[GARDE-FOU] significativement PIRE que le SL "
                      f"-> rollback sur best (strike {strikes}/"
                      f"{args.max_strikes}), lr /2", flush=True)
                policy.load_state_dict(best_sd)
                if hub is not None:
                    col.sync(policy)
                lr *= 0.5
                opt = new_opt(lr)
                if strikes >= args.max_strikes:
                    print("[GARDE-FOU] trop de strikes : arrêt", flush=True)
                    break
            elif d > best_delta:
                best_delta = d
                best_sd = policy.state_dict()
                save_ck(os.path.join(args.output_dir, 'best.pt'),
                            step=upd, delta_rank=d, se=se)
                print(f"[BEST] delta={d:+.3f} sauvegardé", flush=True)

    best = os.path.join(args.output_dir, 'best.pt')
    if not os.path.isfile(best):
        print("[rl2] aucun candidat meilleur que le SL : best.pt absent "
              "(garder le SL).", flush=True)
    elif args.final_export:
        export(best, args.final_export, args.sl_frozen)
    return policy


if __name__ == '__main__':
    train(build_parser().parse_args())
