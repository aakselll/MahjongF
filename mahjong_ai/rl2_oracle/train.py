"""Oracle-guided PPO fine-tuning, reusing RL2's on-policy safeguards.

The actor receives simulator-only oracle planes on a scheduled curriculum.
All evaluation and deployment paths use gamma=0.
"""
import argparse
import os
import time

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import ORACLE_DIM, N_CHANNELS
from mahjong_ai.rl2.advantage import AdvantageEstimator
from mahjong_ai.rl2.collector import load_grp, load_heads
from mahjong_ai.rl2.evaluate import paired_eval
from mahjong_ai.rl2.dist import (
    HEAD_NAMES, add_dist_args, launch_hub, stop_local_workers,
)
from mahjong_ai.rl2.update import measure, ppo_update
from mahjong_ai.rl2_oracle.collector import (
    DangerPredictor, OracleCollector,
)
from mahjong_ai.rl2_oracle.policy import (
    ORACLE_INPUT_CHANNELS, OracleRLPolicy, _checkpoint_state,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description='RL2 PPO avec guidage oracle du simulateur')
    parser.add_argument('--sl-discard', required=True)
    parser.add_argument('--sl-frozen', required=True)
    parser.add_argument('--grp-checkpoint', default=None)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--final-export', default=None,
                        help='fichier discard.pt standard, sans canaux oracle')
    parser.add_argument(
        '--final-export-c', default=None,
        help='[v6.1] artefact plan C DEPLOYABLE (arch 284 intacte, flag '
             'danger_channel, chemin de la tête enregistré) — complément '
             'de --final-export (SL pur 279) ; exige --danger-head.')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--n-envs', type=int, default=16,
        help='parties locales entrelacées; en distribué utiliser '
             '--worker-n-envs')
    parser.add_argument('--games-per-update', type=int, default=96)
    parser.add_argument('--total-updates', type=int, default=2000)
    parser.add_argument('--learner-seats', type=int, default=1,
                        choices=[1, 2, 3, 4])
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--reward-mode', choices=['grp', 'score', 'rank'],
                        default='grp')
    parser.add_argument('--rho', type=float, default=0.0)
    parser.add_argument('--no-baseline', action='store_true')
    parser.add_argument('--train-blocks', type=int, default=3,
                        help='blocs résiduels PPO entraînables; -1 = tous')
    parser.add_argument('--lr', type=float, default=3e-6)
    parser.add_argument('--lr-oracle', type=float, default=None,
                        help='lr dédié aux 4 colonnes oracle (groupes Adam '
                             'séparés). Les colonnes sont des paramètres '
                             'neufs : à lr uniforme 3e-6 elles restent à '
                             'leur init (déplacement Adam max ~0.03 en '
                             '600 updates). Recommandé : 3e-4 (100x). '
                             'Défaut : None = même lr partout.')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--minibatch', type=int, default=1024)
    parser.add_argument('--clip-eps', type=float, default=0.1)
    parser.add_argument('--target-kl', type=float, default=0.003)
    parser.add_argument('--beta-ref', type=float, default=0.1)
    parser.add_argument('--kl-target', type=float, default=0.01)
    parser.add_argument('--beta-min', type=float, default=0.01)
    parser.add_argument('--beta-factor', type=float, default=2.0)
    parser.add_argument('--beta-max', type=float, default=100.0,
                        help='borne haute du controller KL. Protège les '
                             'colonnes oracle des pics de beta qui les '
                             'érodent (run lrA : pics à 0.512, std des '
                             'colonnes 0.10 -> 0.02). Recommandé phase '
                             'oracle : 0.128.')
    parser.add_argument('--beta-warmup', type=int, default=0,
                        help='[plan B] updates 1..N : beta figé à beta-min '
                             'pour ne pas combattre la supervision dense '
                             '(qui fait monter klSL1 volontairement). '
                             'Recommandé : 120.')
    parser.add_argument('--lambda-dealin', type=float, default=0.0,
                        help='[plan B] poids de la supervision dense anti '
                             'deal-in : CE(pi || pi_SL renormalisée sur les '
                             'tuiles sûres) sur les états où les labels '
                             'privilégiés révèlent >=1 deal-in exact légal. '
                             'Active la collecte priv_labels (collector + '
                             'workers). 0 = désactivé. Recommandé : 1.0.')
    parser.add_argument('--ent-coef', type=float, default=0.0)
    parser.add_argument('--grad-clip', type=float, default=0.5)
    parser.add_argument('--save-every', type=int, default=20)
    parser.add_argument('--eval-every', type=int, default=20)
    parser.add_argument('--eval-games', type=int, default=400)
    parser.add_argument(
        '--eval-dealin-mask', action='store_true',
        help='[v5] éval supplémentaire EVAL-MASK : la candidate ne peut '
             'pas défausser une tuile de deal-in EXACTE (labels priv, '
             'furiten exclus) quand une tuile sûre légale existe. Mesure '
             'la VALEUR de la défense parfaite sans aucun entraînement -> '
             'borne haute du plan C. Le SL de référence n\'est jamais '
             'masqué.')
    parser.add_argument(
        '--eval-only', action='store_true',
        help='[v5] charge le checkpoint --resume, lance les évals '
             '(EVAL-MASK si --eval-dealin-mask, EVAL-ORACLE, EVAL0) puis '
             'sort sans entraîner.')
    parser.add_argument(
        '--danger-head', default=None,
        help="[plan C v6] checkpoint danger_head.pt (tête de danger "
             "supervisée par mahjong_ai.rl.train_danger_head sur le "
             "TRONC SL figé) : ajoute un 5e canal d'entrée danger par "
             "tuile à la policy (gamma=1 : labels wt exacts ; gamma<1 : "
             "prédiction de la tête = déployable). Architecture passe à "
             f"{N_CHANNELS}+{ORACLE_DIM}+1 = "
             f"{N_CHANNELS + ORACLE_DIM + 1} canaux ; lambda-dealin "
             "doit valoir 0 (le mapping danger->défausse est appris par "
             "le PPO seul, la supervision CE est obsolète).")
    parser.add_argument(
        '--cbis-head', default=None,
        help='[plan C-bis v6.1] checkpoint danger_head.pt utilisé en '
             'BLEND DECODE (zéro apprentissage) : rerank des quasi-égalités '
             'score = logit − λ·p. Policy inchangée (279/283 canaux) — '
             'pivot si le plan C échoue (EVAL-ORACLE ≈ 0 à ~250 upd). '
             'Exclusif avec --danger-head ; exige --eval-only et '
             '--danger-blend.')
    parser.add_argument(
        '--danger-blend', default=None,
        help='[plan C-bis v6.1] valeurs de λ séparées par virgules '
             '(ex. 1,2,4,8) : un bras EVAL0-CBIS par valeur, mêmes graines '
             'que EVAL0 (cache SL partagé). Rejeter λ si swaps=0 ou '
             'delta régressé.')
    parser.add_argument(
        '--danger-blend-tau', type=float, default=2.0,
        help='[plan C-bis v6.1] rayon (en logits post-température) des '
             'quasi-égalités rerankées ; défaut 2.0 (protocole sweep SL).')
    parser.add_argument(
        '--danger-mask', default=None,
        help='[plan D v6.2] seuils θ séparés par virgules (ex. '
             '0.5,0.6,0.7,0.8) : un bras EVAL0-DMASK par valeur, mêmes '
             'graines que EVAL0 (cache SL partagé). Au décode, les tuiles '
             'avec p_tête > θ sont interdites quand une tuile légale reste '
             'sous θ (EVAL-MASK v5 rendu déployable). Zéro apprentissage : '
             'exige --eval-only et --danger-head.')
    parser.add_argument('--rollback-sigma', type=float, default=2.0)
    parser.add_argument('--max-strikes', type=int, default=3)
    parser.add_argument('--guard-start', type=int, default=0,
                        help='no strike before this update (0 = guard active '
                             'from the start)')
    parser.add_argument('--guard-delta', type=float, default=None,
                        help='delta floor: no strike while delta > guard-delta '
                             '(None = statistical test only)')
    parser.add_argument('--oracle-frac', type=float, default=0.30,
                        help='fraction initial updates with gamma=1')
    parser.add_argument('--transition-frac', type=float, default=0.40,
                        help='fraction of updates annealing gamma from 1 to 0')
    parser.add_argument('--oracle-init', choices=['zero', 'kaiming'],
                        default='zero',
                        help='zero preserves the exact SL policy at step 0')
    parser.add_argument('--oracle-init-scale', type=float, default=0.25)
    return add_dist_args(parser)


def _parse_blend_lams(raw):
    """[v6.1] '1,2,4,8' -> [1.0, 2.0, 4.0, 8.0] (tous > 0)."""
    try:
        lams = [float(x) for x in str(raw).replace(' ', '').split(',')
                if x]
    except ValueError:
        raise SystemExit(
            f'--danger-blend invalide : {raw!r} (attendu : nombres '
            f'séparés par des virgules, ex. 1,2,4,8)')
    if not lams:
        raise SystemExit('--danger-blend vide')
    if any(lam <= 0.0 for lam in lams):
        raise SystemExit(
            'les λ du --danger-blend doivent être > 0 '
            '(λ=0 = bras baseline EVAL0, déjà joué)')
    return lams


def _parse_mask_thetas(raw):
    """[v6.2] '0.5,0.6,0.7,0.8' -> [0.5, ...] (tous dans (0, 1))."""
    try:
        thetas = [float(x) for x in str(raw).replace(' ', '').split(',')
                  if x]
    except ValueError:
        raise SystemExit(
            f'--danger-mask invalide : {raw!r} (attendu : seuils séparés '
            f'par des virgules, ex. 0.5,0.6,0.7,0.8)')
    if not thetas:
        raise SystemExit('--danger-mask vide')
    if any(not 0.0 < theta < 1.0 for theta in thetas):
        raise SystemExit(
            'les seuils du --danger-mask doivent être dans (0, 1) '
            '(θ=0 et θ>=1 ne rien interdire)')
    return thetas


def oracle_gamma(update, total_updates, oracle_frac, transition_frac):
    """Suphx-style schedule; update is 1-based, evaluation always uses zero."""
    if total_updates < 1:
        raise ValueError('total_updates must be positive')
    if (oracle_frac < 0.0 or transition_frac < 0.0
            or oracle_frac + transition_frac >= 1.0):
        raise ValueError(
            'oracle-frac and transition-frac must be non-negative and '
            'sum to less than 1')
    step = max(0, int(update) - 1)
    phase1_end = max(1, int(total_updates * oracle_frac))
    phase2_end = max(phase1_end + 1,
                     int(total_updates * (oracle_frac + transition_frac)))
    if step < phase1_end:
        return 1.0
    if step < phase2_end:
        return max(0.0, 1.0 - (step - phase1_end)
                   / (phase2_end - phase1_end))
    return 0.0


def _deployment_batch(policy, batch):
    obs = np.asarray(batch['obs']).copy()
    if obs.ndim != 3 or obs.shape[1] != policy.in_channels:
        raise ValueError(
            f'expected batch observations with {policy.in_channels} '
            f'channels, got {obs.shape}')
    obs[:, N_CHANNELS:, :] = 0
    return {'obs': obs, 'mask': batch['mask']}


def _rank_of_learners(episodes):
    return float(np.mean([
        episode['final_rank'][seat]
        for episode in episodes for seat in episode['learners']
    ]))


def _significantly_worse(delta, se, sigma):
    return delta + sigma * se < 0


def train(args):
    ctx = {}
    try:
        return _train(args, ctx)
    finally:
        if ctx.get('hub') is not None:
            ctx['hub'].close()
            stop_local_workers(ctx.get('procs', []))


def _train(args, ctx):
    if args.total_updates < 1:
        raise SystemExit('--total-updates doit être positif')
    if args.eval_every < 0 or args.save_every < 0:
        raise SystemExit('--eval-every et --save-every doivent être >= 0')
    if (args.oracle_frac < 0.0 or args.transition_frac < 0.0
            or args.oracle_frac + args.transition_frac >= 1.0):
        raise SystemExit(
            '--oracle-frac et --transition-frac doivent être positifs '
            'et leur somme strictement inférieure à 1')
    if not args.resume and any(
            os.path.exists(os.path.join(args.output_dir, name))
            for name in ('latest.pt', 'best.pt')):
        raise SystemExit(
            'le dossier contient déjà latest.pt ou best.pt; choisir un '
            'nouveau --output-dir ou reprendre avec --resume')

    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    danger_arch = args.danger_head is not None
    cbis_arch = args.cbis_head is not None
    if cbis_arch and danger_arch:
        raise SystemExit(
            '--cbis-head (plan C-bis) et --danger-head (plan C) sont '
            'exclusifs : avec le canal danger 284 la policy lit DÉJÀ le '
            'danger — le blend le compterait deux fois.')
    if cbis_arch:
        if not args.eval_only:
            raise SystemExit(
                '--cbis-head est un blend de DÉCODE zéro apprentissage : '
                'utiliser --eval-only (aucun entraînement lancé).')
        if not args.danger_blend:
            raise SystemExit(
                '--cbis-head sans --danger-blend : rien à mesurer '
                '(ex. --danger-blend 1,2,4,8).')
        args.danger_blend = _parse_blend_lams(args.danger_blend)
    if args.danger_mask:
        # [plan D v6.2] mêmes portes que le blend C-bis (exclusifs,
        # eval-only, tête chargée) — parsing inclus.
        if cbis_arch:
            raise SystemExit(
                '--danger-mask (plan D) et --cbis-head (plan C-bis) sont '
                'exclusifs : rerank de quasi-égalités et masque dur sont '
                'deux interventions de décode différentes.')
        if not args.eval_only:
            raise SystemExit(
                '--danger-mask est un masque de DÉCODE zéro apprentissage '
                ': utiliser --eval-only.')
        if not danger_arch:
            raise SystemExit(
                '--danger-mask exige --danger-head : les prédictions '
                'viennent de la tête chargée sur le tronc SL figé.')
        args.danger_mask = _parse_mask_thetas(args.danger_mask)
    if danger_arch and not os.path.isfile(args.danger_head):
        raise SystemExit(f"checkpoint danger_head introuvable : "
                         f"{args.danger_head}")
    if cbis_arch and not os.path.isfile(args.cbis_head):
        raise SystemExit(f"checkpoint cbis_head introuvable : "
                         f"{args.cbis_head}")
    if args.final_export_c and not danger_arch:
        raise SystemExit(
            '--final-export-c exporte l artefact plan C (284 canaux) : '
            'passer --danger-head.')
    if danger_arch and args.lambda_dealin > 0:
        raise SystemExit(
            '--danger-head (plan C) et --lambda-dealin>0 (plan B) sont '
            'incompatibles : le canal danger porte déjà l information, '
            'la supervision CE sur les colonnes est obsolète. Utiliser '
            '--lambda-dealin 0.')
    policy = OracleRLPolicy(
        args.sl_discard, device, train_blocks=args.train_blocks,
        temperature=args.temperature, init_from=args.resume,
        oracle_init=args.oracle_init,
        oracle_scale=args.oracle_init_scale,
        danger_channel=danger_arch)
    reward_mode = args.reward_mode
    if reward_mode == 'grp' and not args.grp_checkpoint:
        print("[oracle] pas de GRP -> reward_mode 'score'", flush=True)
        reward_mode = 'score'
    if (reward_mode == 'grp' and args.grp_checkpoint
            and not os.path.isfile(args.grp_checkpoint)):
        raise SystemExit(
            f"checkpoint GRP introuvable : {args.grp_checkpoint}")

    hub = None
    if args.serve:
        files = {
            'sl_discard': args.sl_discard,
            'init_policy': args.resume,
            'grp': args.grp_checkpoint if reward_mode == 'grp' else None,
            'danger_head': args.danger_head,          # [plan C] None -> ignoré
        }
        for head in HEAD_NAMES:
            files[head] = os.path.join(args.sl_frozen, f'{head}.pt')
        cfg = {
            'oracle_rl2': True,
            'train_blocks': args.train_blocks,
            'temperature': args.temperature,
            'reward_mode': reward_mode,
            'oracle_init': args.oracle_init,
            'oracle_init_scale': args.oracle_init_scale,
            'priv_labels': args.lambda_dealin > 0,     # [plan B] worker.py
            'danger_channel': danger_arch,             # [plan C] worker.py
        }
        hub, collector, procs = launch_hub(
            args, files, cfg, reward_mode, base_seed=args.seed)
        ctx['hub'], ctx['procs'] = hub, procs
        collector.sync(policy)
    else:
        heads = load_heads(args.sl_frozen, device)
        grp = (load_grp(args.grp_checkpoint, device)
               if reward_mode == 'grp' else None)
        danger_predictor = None
        if danger_arch:
            danger_predictor = DangerPredictor(
                args.danger_head, policy.sl_net, device=device,
                expected_arch=policy.arch)
        elif cbis_arch:
            # [plan C-bis] la tête sert au DÉCODE (blend) ; la policy reste
            # 279/283 canaux. Même classe, même tronc SL figé.
            danger_predictor = DangerPredictor(
                args.cbis_head, policy.sl_net, device=device,
                expected_arch=policy.arch)
        collector = OracleCollector(
            policy, heads, grp=grp, n_envs=args.n_envs, seed=args.seed,
            reward_mode=reward_mode, device=device,
            danger_predictor=danger_predictor)
        if args.lambda_dealin > 0:                     # [plan B] labels exacts
            collector.collect_priv = True
    advantage = AdvantageEstimator(
        rho=args.rho, use_baseline=not args.no_baseline,
        collect_aux=args.lambda_dealin > 0)

    start_step = 0
    beta = args.beta_ref
    lr = args.lr
    lr_oracle = args.lr_oracle
    best_sd = policy.state_dict()
    best_delta = 0.0
    if args.resume:
        _, resume_ckpt = _checkpoint_state(args.resume, device)
        start_step = int(resume_ckpt.get('step', 0))
        # La CLI reste la source de vérité (bug lrA : --lr 3e-6 remplacé en
        # silence par lr_current du checkpoint -> run mené à 1e-4, klSL0 x20
        # et pics de beta à 0.512 qui ont érodé les colonnes oracle). On
        # logue les valeurs du checkpoint, puis on impose la CLI.
        saved = {'lr': resume_ckpt.get('lr_current'),
                 'lr_oracle': resume_ckpt.get('lr_oracle_current'),
                 'beta': resume_ckpt.get('beta_ref_current')}
        if any(v is not None for v in saved.values()):
            print(f"[resume] checkpoint lr={saved['lr']} lr_oracle="
                  f"{saved['lr_oracle']} beta={saved['beta']} -> CLI imposée "
                  f": lr={args.lr:g} "
                  f"lr_oracle={'identique' if args.lr_oracle is None else f'{args.lr_oracle:g}'} "
                  f"beta={args.beta_ref:g}", flush=True)
        # CLI = source de vérité, systématiquement (lr et beta ont toujours
        # une valeur concrète) ; lr_oracle garde la valeur du checkpoint si
        # l'utilisateur ne passe pas --lr-oracle (back-compat None = uniforme).
        lr = args.lr
        beta = args.beta_ref
        if args.lr_oracle is not None:
            lr_oracle = args.lr_oracle
        elif saved['lr_oracle'] is not None:
            lr_oracle = float(saved['lr_oracle'])
        best_delta = float(resume_ckpt.get(
            'best_delta', resume_ckpt.get('delta_rank', 0.0)))
        best_path = os.path.join(args.output_dir, 'best.pt')
        if os.path.isfile(best_path):
            best_sd, best_ckpt = _checkpoint_state(best_path, device)
            best_delta = max(
                best_delta, float(best_ckpt.get('delta_rank', 0.0)))
        if start_step >= args.total_updates:
            raise SystemExit(
                f'checkpoint step={start_step} atteint/dépasse '
                f'--total-updates={args.total_updates}')

    optimizer = torch.optim.Adam(
        policy.param_groups(lr, lr_oracle), lr=lr)
    strikes = 0
    cache = {}
    oracle_eval_cache = {}

    def save_checkpoint(path, step, **extra):
        policy.save(
            path, step=step, beta_ref_current=beta, lr_current=lr,
            lr_oracle_current=lr_oracle, best_delta=best_delta, **extra)

    lr_oracle_disp = ('identique' if lr_oracle is None
                      else f'{lr_oracle:g}')
    print(f'[rl2-oracle] device={device} '
          f'trainable={policy.n_trainable():,} '
          f'(PPO blocks {policy.first_trainable}..'
          f'{policy.arch["n_blocks"] - 1} + head; oracle input slice) '
          f'lr={lr:g} lr_oracle={lr_oracle_disp} '
          f'T={args.temperature} reward={collector.reward_mode} '
          f'in_channels={policy.in_channels} '
          f'updates={start_step}/{args.total_updates}', flush=True)
    if danger_arch:
        print(f'[plan C] canal danger actif : head={args.danger_head} '
              f"(gamma=1 : labels wt exacts ; gamma<1 : prédiction tête, "
              f"déployable à gamma=0) — calendrier Suphx partagé avec les "
              f"plans (oracle-frac {args.oracle_frac:g} / transition "
              f"{args.transition_frac:g}) ; lambda-dealin=0", flush=True)
    if cbis_arch:
        print(f'[plan C-bis] blend décode armé : score = logit − λ·p_danger '
              f'sur les quasi-égalités (τ={args.danger_blend_tau:g}) — '
              f'ZÉRO apprentissage, policy inchangée '
              f'({policy.in_channels} canaux) ; head={args.cbis_head} ; '
              f'bras λ=' + ','.join(f'{lam:g}' for lam in args.danger_blend),
              flush=True)
    if args.danger_mask:
        print(f'[plan D] masque dur décode armé : tuiles avec p_tête > θ '
              f'interdites quand une tuile légale reste sous θ — ZÉRO '
              f'apprentissage, policy inchangée '
              f'({policy.in_channels} canaux) ; bras θ='
              + ','.join(f'{t:g}' for t in args.danger_mask), flush=True)
    if args.lambda_dealin > 0:
        print(f'[plan B] supervision anti deal-in active : '
              f'lambda={args.lambda_dealin:g} beta-warmup={args.beta_warmup} '
              f'beta-max={args.beta_max:g} labels=priv (aux[\'wt\']) '
              f'-> suivi via aux=/dirisk=/ndeal= dans les logs [upd]',
              flush=True)

    if args.eval_only:
        # [v5] mesure ponctuelle sur le checkpoint resume : EVAL-MASK
        # (defense parfaite), EVAL-ORACLE (plans vus, libre) et EVAL0
        # (deployable) sur les MEMES graines -> rangs SL rejoues une seule
        # fois (cache partage).
        seed_base = 20_000_000 + start_step * 1000
        shared_cache = {}
        base_delta = None                       # [v6.1] delta EVAL0 baseline
        plan = []
        if cbis_arch:
            # [plan C-bis] sweep focalisé : baseline EVAL0 + un bras par λ,
            # MÊMES graines -> rangs SL joués une seule fois (cache).
            plan.append(('EVAL0', dict(oracle_gamma=0.0)))
        else:
            if args.eval_dealin_mask:
                plan.append(('EVAL-MASK', dict(oracle_gamma=1.0,
                                               dealin_mask=True)))
            plan.append(('EVAL-ORACLE', dict(oracle_gamma=1.0)))
            plan.append(('EVAL0', dict(oracle_gamma=0.0)))
        for name, kw in plan:
            t0 = time.perf_counter()
            r = paired_eval(collector, args.eval_games, seed_base=seed_base,
                            cache=shared_cache, **kw)
            d, se = r['delta_rank'], r['se']
            ident = r['identical']                     # [v5c] None toléré
            ident_s = 'n/a' if ident is None else f'{ident:.3f}'
            mask_s = ''
            ms = getattr(collector, '_mask_stats', None)
            if name == 'EVAL-MASK' and ms is not None:
                mask_s = (f" masque={ms['applied']}"
                          f"/{ms['decisions']} decisions")
            print(f'[{name} {start_step}] rank cand={r["rank_cand"]:.3f} '
                  f'SL={r["rank_sl"]:.3f} delta={d:+.3f}+-{se:.3f} '
                  f'(IC95 [{d - 1.96 * se:+.3f},{d + 1.96 * se:+.3f}]) '
                  f'identiques={ident_s} '
                  f'temps={time.perf_counter() - t0:.1f}s{mask_s}',
                  flush=True)
            if name == 'EVAL0':
                base_delta = d
        if cbis_arch:
            # [plan C-bis v6.1] bras blend sur les MÊMES graines que la
            # baseline EVAL0 (rangs SL déjà en cache -> coût = parties de
            # la candidate). gain_vs_EVAL0 = le chiffre de décision.
            if base_delta is None:
                raise RuntimeError('EVAL0 baseline manquante pour le sweep '
                                   'C-bis (plan mal construit)')
            for lam in args.danger_blend:
                collector.set_danger_blend(lam, args.danger_blend_tau)
                t0 = time.perf_counter()
                r = paired_eval(collector, args.eval_games,
                                seed_base=seed_base, cache=shared_cache,
                                oracle_gamma=0.0)
                d, se = r['delta_rank'], r['se']
                ident_cb = r['identical']
                ident_cb_s = ('n/a' if ident_cb is None
                              else f'{ident_cb:.3f}')
                bs = getattr(collector, '_blend_stats', None)
                blend_s = ''
                if bs is not None and bs['decisions']:
                    pct = 100.0 * bs['swaps'] / max(bs['decisions'], 1)
                    blend_s = (f" blend={bs['swaps']}/{bs['decisions']}"
                               f" swaps ({pct:.2f}%)")
                print(f'[EVAL0-CBIS lam={lam:g} {start_step}] '
                      f'rank cand={r["rank_cand"]:.3f} '
                      f'SL={r["rank_sl"]:.3f} delta={d:+.3f}+-{se:.3f} '
                      f'(IC95 [{d - 1.96 * se:+.3f},{d + 1.96 * se:+.3f}]) '
                      f'identiques={ident_cb_s} '
                      f'temps={time.perf_counter() - t0:.1f}s'
                      f'{blend_s} '
                      f'gain_vs_EVAL0={d - base_delta:+.3f}', flush=True)
                collector.set_danger_blend(0.0)
        if args.danger_mask:
            # [plan D v6.2] bras masque dur sur les MÊMES graines que la
            # baseline EVAL0 (rangs SL déjà en cache -> coût = parties de
            # la candidate). gain_vs_EVAL0 = le chiffre de décision.
            if base_delta is None:
                raise RuntimeError('EVAL0 baseline manquante pour le sweep '
                                   'danger-mask (plan mal construit)')
            for theta in args.danger_mask:
                t0 = time.perf_counter()
                collector.set_danger_mask(theta)
                r = paired_eval(collector, args.eval_games,
                                seed_base=seed_base, cache=shared_cache,
                                oracle_gamma=0.0)
                d, se = r['delta_rank'], r['se']
                ident = r['identical']
                ident_s = 'n/a' if ident is None else f'{ident:.3f}'
                ms = getattr(collector, '_dmask_stats', None)
                dmask_s = ''
                if ms is not None:
                    dmask_s = (f" masque={ms['applied']}"
                               f"/{ms['decisions']} decisions")
                print(f'[EVAL0-DMASK seuil={theta:g} {start_step}] '
                      f'rank cand={r["rank_cand"]:.3f} '
                      f'SL={r["rank_sl"]:.3f} delta={d:+.3f}+-{se:.3f} '
                      f'(IC95 [{d - 1.96 * se:+.3f},{d + 1.96 * se:+.3f}]) '
                      f'identiques={ident_s} '
                      f'temps={time.perf_counter() - t0:.1f}s'
                      f'{dmask_s} '
                      f'gain_vs_EVAL0={d - base_delta:+.3f}', flush=True)
                collector.set_danger_mask(0.0)
        return

    if start_step == 0:
        save_checkpoint(os.path.join(args.output_dir, 'latest.pt'), 0)

    for update in range(start_step + 1, args.total_updates + 1):
        gamma = oracle_gamma(update, args.total_updates,
                             args.oracle_frac, args.transition_frac)
        collector.set_oracle_gamma(gamma)
        update_started = time.perf_counter()
        stage_started = time.perf_counter()
        episodes = collector.play(
            args.games_per_update, args.learner_seats, mode='train')
        collect_s = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        batch = advantage.build(episodes)
        build_s = time.perf_counter() - stage_started
        if batch is None:
            print(f'[oracle] update {update}: batch vide, ignoré '
                  f'[collecte {collect_s:.1f}s | build {build_s:.1f}s '
                  f'| total {time.perf_counter() - update_started:.1f}s]',
                  flush=True)
            continue

        stage_started = time.perf_counter()
        metrics = ppo_update(
            policy, optimizer, batch, device, epochs=args.epochs,
            minibatch=args.minibatch, clip_eps=args.clip_eps,
            target_kl=args.target_kl, beta_ref=beta,
            ent_coef=args.ent_coef, grad_clip=args.grad_clip,
            # [plan B] supervision uniquement quand les plans oracle sont
            # COMPLETS (phase gamma=1) : en transition, les plans sont masqués
            # élément par élément et le mapping main->deal-in n'est plus
            # apprenable ; ensuite (gamma=0) il n'y a plus rien à superviser.
            lambda_dealin=(args.lambda_dealin if gamma >= 1.0 else 0.0))
        ppo_s = time.perf_counter() - stage_started
        sync_s = 0.0
        if hub is not None:
            stage_started = time.perf_counter()
            collector.sync(policy)
            sync_s = time.perf_counter() - stage_started
        if metrics is None:
            print(f'[oracle] update {update}: pas assez de décisions '
                  f'({batch["info"]["n"]}), ignoré '
                  f'[collecte {collect_s:.1f}s | build {build_s:.1f}s '
                  f'| PPO {ppo_s:.1f}s | sync {sync_s:.1f}s '
                  f'| total {time.perf_counter() - update_started:.1f}s]',
                  flush=True)
            continue

        stage_started = time.perf_counter()
        deploy_metrics = measure(
            policy, _deployment_batch(policy, batch), device, max_n=4096)
        # [indicateur oracle] KL(pi||SL) mesurée SUR LES ÉTATS D'ENTRAÎNEMENT
        # (plans oracle présents) : c'est elle qui doit croître pendant la
        # phase gamma>0 quand la voie oracle se réveille. klSL0 (deploy,
        # oracle masqué) ne voit que les blocs+tête, jamais les colonnes.
        oracle_metrics = measure(policy, batch, device, max_n=2048)
        if args.beta_warmup and update <= args.beta_warmup:
            # [plan B] ne pas combattre la supervision : la CE anti deal-in
            # fait monter klSL1 VOLONTAIREMENT ; le controller réagirait en
            # montant beta et éroderait la voie oracle (cf. run lrA).
            beta = args.beta_min
        elif deploy_metrics['kl_ref'] > 1.5 * args.kl_target:
            beta = min(beta * args.beta_factor, args.beta_max)
        elif deploy_metrics['kl_ref'] < args.kl_target / 1.5:
            beta = max(beta / args.beta_factor, args.beta_min)

        info = batch['info']
        drift = policy.weight_drift()
        measure_s = time.perf_counter() - stage_started
        total_s = time.perf_counter() - update_started
        dealin_s = ''
        if args.lambda_dealin > 0 and metrics is not None:
            dealin_s = (f"aux={metrics['aux']:.4f} "
                        f"dirisk={metrics['dirisk']:.4f} "
                        f"ndeal={metrics['n_dealin']} ")
        print(
            f'[upd {update:4d}] gamma={gamma:.3f} n={info["n"]} '
            f'rk={_rank_of_learners(episodes):.2f} '
            f'G.sd={info["g_std"]:.2f} ev={info["ev"]:+.3f} '
            f'klold={metrics["kl_old"]:.4f} '
            f'klSL0={deploy_metrics["kl_ref"]:.4f} '
            f'klSL1={oracle_metrics["kl_ref"]:.4f} '
            f'agree0={deploy_metrics["sl_agree"]:.3f} '
            f'H0={deploy_metrics["entropy"]:.3f} '
            f'clip={metrics["clip"]:.2f} gn={metrics["gnorm"]:.2f} '
            f'steps={metrics["n_steps"]}'
            f'{"*" if metrics["early_stop"] else ""} '
            f'beta={beta:.3g} drift={drift:.2e} {dealin_s}'
            f'{"workers=" + str(hub.n_workers()) + " " if hub else ""}'
            f'[temps collecte={collect_s:.1f}s build={build_s:.1f}s '
            f'PPO={ppo_s:.1f}s sync={sync_s:.1f}s '
            f'mesure={measure_s:.1f}s total={total_s:.1f}s]', flush=True)

        if args.save_every and update % args.save_every == 0:
            save_checkpoint(
                os.path.join(args.output_dir, 'latest.pt'), update)

        if args.eval_every and update % args.eval_every == 0:
            seed_base = 20_000_000 + update * 1000
            eval_started = time.perf_counter()
            oracle_evaluation = paired_eval(
                collector, args.eval_games, seed_base=seed_base,
                cache=oracle_eval_cache, oracle_gamma=1.0)
            oracle_eval_s = time.perf_counter() - eval_started
            oracle_delta = oracle_evaluation['delta_rank']
            oracle_se = oracle_evaluation['se']
            print(
                f'[EVAL-ORACLE {update}] '
                f'rank cand={oracle_evaluation["rank_cand"]:.3f} '
                f'SL={oracle_evaluation["rank_sl"]:.3f} '
                f'delta={oracle_delta:+.3f}+-{oracle_se:.3f} '
                f'(IC95 [{oracle_delta - 1.96 * oracle_se:+.3f},'
                f'{oracle_delta + 1.96 * oracle_se:+.3f}]) '
                f'identiques={oracle_evaluation["identical"]} '
                f'temps={oracle_eval_s:.1f}s', flush=True)

            if args.eval_dealin_mask:
                # [v5] même graines que EVAL-ORACLE -> rangs SL déjà en
                # cache, coût = parties de la candidate seulement.
                eval_started = time.perf_counter()
                mask_eval = paired_eval(
                    collector, args.eval_games, seed_base=seed_base,
                    cache=oracle_eval_cache, oracle_gamma=1.0,
                    dealin_mask=True)
                mask_eval_s = time.perf_counter() - eval_started
                md, mse = mask_eval['delta_rank'], mask_eval['se']
                mid = mask_eval['identical']           # [v5c] None toléré
                mid_s = 'n/a' if mid is None else f'{mid:.3f}'
                mask_s = ''
                ms = getattr(collector, '_mask_stats', None)
                if ms is not None:
                    mask_s = (f" masque={ms['applied']}"
                              f"/{ms['decisions']} decisions")
                print(
                    f'[EVAL-MASK {update}] '
                    f'rank cand={mask_eval["rank_cand"]:.3f} '
                    f'SL={mask_eval["rank_sl"]:.3f} '
                    f'delta={md:+.3f}+-{mse:.3f} '
                    f'(IC95 [{md - 1.96 * mse:+.3f},'
                    f'{md + 1.96 * mse:+.3f}]) '
                    f'identiques={mid_s} '
                    f'temps={mask_eval_s:.1f}s{mask_s}', flush=True)

            eval_started = time.perf_counter()
            evaluation = paired_eval(
                collector, args.eval_games,
                seed_base=seed_base, cache=cache, oracle_gamma=0.0)
            eval0_s = time.perf_counter() - eval_started
            delta, se = evaluation['delta_rank'], evaluation['se']
            print(
                f'[EVAL0 {update}] rank cand={evaluation["rank_cand"]:.3f} '
                f'SL={evaluation["rank_sl"]:.3f} '
                f'delta={delta:+.3f}+-{se:.3f} '
                f'(IC95 [{delta - 1.96 * se:+.3f},'
                f'{delta + 1.96 * se:+.3f}]) '
                f'identiques={evaluation["identical"]} '
                f'temps={eval0_s:.1f}s', flush=True)
            if delta > best_delta:
                best_delta = delta
                best_sd = policy.state_dict()
                save_checkpoint(
                    os.path.join(args.output_dir, 'best.pt'), update,
                    delta_rank=delta, se=se)
                print(f'[BEST] delta={delta:+.3f} sauvegardé', flush=True)
                strikes = 0
            elif _significantly_worse(delta, se, args.rollback_sigma) and (
                    update < args.guard_start
                    or (args.guard_delta is not None
                        and delta > args.guard_delta)):
                print(
                    f'[GARDE-FOU] gate actif : candidat pire (delta='
                    f'{delta:+.3f}) mais strike désactivé '
                    f'(upd={update}, guard-start={args.guard_start}, '
                    f'guard-delta={args.guard_delta})', flush=True)
            elif _significantly_worse(delta, se, args.rollback_sigma):
                strikes += 1
                print(
                    f'[GARDE-FOU] candidat significativement pire que '
                    f'le SL (strike {strikes}/{args.max_strikes}) : '
                    f'rollback sur best, lr / 2', flush=True)
                policy.load_state_dict(best_sd)
                if hub is not None:
                    collector.sync(policy)
                lr *= 0.5
                if lr_oracle is not None:
                    lr_oracle = max(lr_oracle * 0.5, 1e-5)
                optimizer = torch.optim.Adam(
                    policy.param_groups(lr, lr_oracle), lr=lr)
                if strikes >= args.max_strikes:
                    save_checkpoint(
                        os.path.join(args.output_dir, 'latest.pt'), update)
                    print('[GARDE-FOU] arrêt après trop de strikes',
                          flush=True)
                    break
            save_checkpoint(
                os.path.join(args.output_dir, 'latest.pt'), update)

    if args.final_export:
        best_path = os.path.join(args.output_dir, 'best.pt')
        if os.path.isfile(best_path):
            best_state, best_ckpt = _checkpoint_state(best_path, 'cpu')
            policy.export_visible(
                args.final_export, best_state, step=best_ckpt.get('step'))
        else:
            print('[oracle] aucun best.pt (aucun gain positif confirmé) : '
                  'pas d’export candidat', flush=True)
    if args.final_export_c:
        # [v6.1] artefact plan C déployable (284 intact) : à distinguer de
        # --final-export (SL pur 279, plans+danger tronqués).
        best_path = os.path.join(args.output_dir, 'best.pt')
        if os.path.isfile(best_path):
            best_state, best_ckpt = _checkpoint_state(best_path, 'cpu')
            policy.export_plan_c(
                args.final_export_c, best_state, step=best_ckpt.get('step'),
                danger_head=os.path.abspath(args.danger_head))
            print(f'[plan C] export déployable 284 canaux : '
                  f'{args.final_export_c} (tête : '
                  f'{os.path.abspath(args.danger_head)})', flush=True)
        else:
            print('[oracle] aucun best.pt (aucun gain positif confirmé) : '
                  'pas d’export plan C', flush=True)
    return policy


def main():
    train(build_parser().parse_args())


if __name__ == '__main__':
    main()
