"""probe_oracle : diagnostic d'un checkpoint RL2-oracle.

Repond a la question : "pourquoi l'oracle ne rapporte rien ?" en 5 mesures.

Depuis la racine du depot (PowerShell) :

    python -m mahjong_ai.probe_oracle ^
        --checkpoint checkpoints\\rl2_oracle_kaiming1\\latest.pt ^
        --sl-discard checkpoints\\sl_unified\\discard.pt

Mesures :

  [1] POIDS      norme des 4 colonnes oracle de trunk.input_conv vs colonnes
                 SL, verification du gel SL, derive des blocs/tete
                 entraînables (meme metrique que weight_drift du trainer).
                 FIX v2 : l'init kaiming est appliquee au bloc (256,4,3,1)
                 -> fan_in = 4*3*1 = 12, std attendue = oracle_scale *
                 sqrt(2/12) ~= 0.102 (la v1 supposait fan_in=283 -> 0.021,
                 ce qui faisait SEMBLER que les colonnes avaient grandi 5x
                 alors qu'elles sont exactement a leur init).
  [2] SENSIBILITE sur observations REELLES : quelques parties sont jouees par
                 l'OracleCollector (gamma=1) pour recuperer de vraies
                 observations (279 canaux publics + 4 canaux oracle). On
                 compare ensuite, sur chaque decision :
                   L1 = logits du checkpoint avec l'oracle complet
                   L0 = logits du checkpoint avec l'oracle a zero
                   LS = logits du SL sur la partie publique
                 Sanity de plomberie : ref(oracle a zero) == SL exact.
                 Metric cle : accord top-1 L1 vs L0, KL(L1||L0), ecart de
                 logits. Si l'accord est ~100 % et la KL ~0, le reseau IGNORE
                 l'oracle -> aucune chance de gain, meme a gamma=1.
  [3] PAR CANAL  KL quand on met a zero chaque plan oracle separement
                 (0-2 = mains adverses, 3 = mur cache).
  [4] MARGE DEFENSIVE (labels exacts, nouveaux v2) : depuis les plans oracle
                 on reconstruit les mains adverses fermees (plane * 4) et on
                 calcule pour chaque tuile legale si elle complete une main
                 adverse tenpai (shanten(main+t) = -1). On mesure combien de
                 decisions le SL "deal-in maintenant" alors qu'une tuile
                 sure existe : c'est la marge minimale offerte par l'info
                 parfaite (borne basse : defense future/riichi non comptee).
  [5] PRESSION DE GRADIENT (nouveaux v2) : sur les memes etats, normes RMS
                 des gradients des colonnes oracle et de la tete sous cinq
                 pertes reelles : (a) le frein KL(pi||SL) de l'entraineur,
                 (b) un PG "defense" PPO avec avantages -1 sur les deal-ins
                 echantillonnes, (b') le gradient du TAUX DE DEAL-IN ATTENDU
                 sum_a pi(a)*risk(a) (independant du sampling : c'est ce
                 qu'optimiserait une perte auxiliaire de risque = plan B),
                 (c) un PG bruit +-1 (plancher), (d) v4 : la VRAIE perte CE
                 anti deal-in du plan B (cible = pi_SL renormalisee hors
                 deal-in, x --lambda-dealin, meme construction que
                 rl2/update.py) - la composante CONSTANTE du gradient.
                 Sous Adam, ce qui compte n'est pas la RMS instantanee mais
                 la composante de signe constant : le bilan CE vs frein KL
                 est imprime en fin de [5] et dans le verdict.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from mahjong_ai.agents.suphx_cnn import N_CHANNELS, ORACLE_DIM
from mahjong_ai.envs.tiles import shanten_of
from mahjong_ai.rl2.policy import exact_kl, masked_logits
from mahjong_ai.rl2_oracle.policy import (
    DANGER_DIM, ORACLE_INPUT_CHANNELS, OracleRLPolicy, _checkpoint_state,
)

ORACLE_CHANNEL_NAMES = ['main adv. 1', 'main adv. 2', 'main adv. 3',
                        'mur cache']
CHUNK = 1024
RECO_PATH = 'mahjong_ai/rl2_oracle/RECOMMANDATIONS.md'


def _legal_top1(logits, mask):
    lg = logits + (mask - 1.0) * 1e9
    return lg.argmax(-1)


def _mean_kl(logits_p, logits_q):
    """KL(P||Q) exacte (meme convention que exact_kl du trainer)."""
    return exact_kl(F.log_softmax(logits_p, dim=-1),
                    F.log_softmax(logits_q, dim=-1))


def weight_report(policy):
    """[1] Statistiques de poids : colonnes oracle, gel SL, derive."""
    w = policy.net.trunk.input_conv.weight.detach()
    w_sl = policy.sl_net.trunk.input_conv.weight.detach()
    w_pub, w_or = w[:, :N_CHANNELS], w[:, N_CHANNELS:]
    n_extra = int(w_or.shape[1])          # 4 plans (+ 1 danger, plan C)
    w_plans = w_or[:, :ORACLE_DIM]
    w_danger = w_or[:, ORACLE_DIM:]
    frozen_max = float((w_pub - w_sl).abs().max())
    sl_norm = float(w_sl.norm())
    pub_norm = float(w_pub.norm())
    or_norm = float(w_or.norm())
    # [v6.1] FIX attente kaiming : le code d'init réel pose le kaiming PAR
    # BLOC tronqué, pas sur l'ensemble (C, n_extra, 3, 1) :
    #   plans  : adapt_in_channels sur (C, 4, 3, 1)   -> fan_in = 4*3 = 12
    #            -> std attendue 0.25*sqrt(2/12) = 0.1021
    #   danger : _append_danger_block sur (C, 1, 3, 1) -> fan_in = 1*3 = 3
    #            -> std attendue 0.25*sqrt(2/3)  = 0.2041
    # (l'ancienne attente unique fan_in = n_extra*3 donnait ~0.0913 en plan
    #  C : fausse pour les DEUX blocs — un std « 2.3x l'attente » n'était
    #  donc PAS la preuve d'une croissance de la colonne danger.)
    k_hw = int(np.prod(w.shape[2:]))      # 3 : kernel (3, 1)
    kaiming_std_plans = 0.25 * (2.0 / (ORACLE_DIM * k_hw)) ** 0.5
    kaiming_std_danger = (0.25 * (2.0 / k_hw) ** 0.5
                          if w_danger.shape[1] else None)

    print('=' * 72)
    print('[1] POIDS')
    print(f'    input_conv                       : {tuple(w.shape)}')
    print(f'    norme bloc public SL             : {sl_norm:.3f}')
    print(f'    norme bloc public candidat       : {pub_norm:.3f}  '
          f'(max |diff| au SL = {frozen_max:.2e} -> '
          f'{"GEL OK" if frozen_max < 1e-6 else "GEL CASSE !"})')
    print(f'    norme bloc ORACLE ({n_extra} colonnes)'
          f'{" (4 plans + danger)" if n_extra > ORACLE_DIM else ""}   : '
          f'{or_norm:.3f}  '
          f'({100.0 * or_norm / max(sl_norm, 1e-9):.2f} % du bloc public)')
    if w_danger.shape[1]:
        print(f'    std colonne DANGER (plan C)      : '
              f'{float(w_danger.std()):.4f}  '
              f'(norme {float(w_danger.norm()):.4f} ; init kaiming*0.25 '
              f'attendu ~{kaiming_std_danger:.4f} [fan_in={k_hw}])')
        print(f'        lecture : std ~ init = colonne ENCORE A SON DEPART '
              f'(neutre tot dans le run) ; std ~0 = canal muet (init zero) ; '
              f'la LECTURE du canal se juge sur [2bis] (accord wt-vs-zero), '
              f'PAS sur std')
    print(f'    std colonnes PLANS               : {float(w_plans.std()):.4f}  '
          f'(init kaiming*0.25 attendu ~{kaiming_std_plans:.4f} '
          f'[fan_in={ORACLE_DIM * k_hw}], init zero = 0.0000)')
    print(f'    fraction |w_oracle| < 1e-6       : '
          f'{float((w_or.abs() < 1e-6).float().mean()):.3f}')
    drift = policy.weight_drift()
    print(f'    derive des params entraînables   : {drift:.3e}'
          '  (blocs PPO + tete + colonnes oracle)')
    print(f'    params entraînables              : {policy.n_trainable():,}')
    return {'oracle_std': float(w_or.std()), 'oracle_norm': or_norm,
            'kaiming_std': kaiming_std_plans,      # back-compat plan B
            'plans_std': float(w_plans.std()),
            'plans_kaiming_std': kaiming_std_plans,
            'danger_std': (float(w_danger.std())
                           if w_danger.shape[1] else None),
            'danger_kaiming_std': kaiming_std_danger,
            'frozen_ok': frozen_max < 1e-6, 'drift': drift}


def collect_real_observations(policy, n_games, device, seed,
                              danger_predictor=None):
    """[2a] Joue quelques parties en mode train (gamma=1) et retourne
    (obs 283/284 canaux, mask 34, actions) des decisions du learner."""
    from mahjong_ai.rl2_oracle.collector import OracleCollector
    col = OracleCollector(policy, {}, n_envs=4, seed=seed,
                          reward_mode='score', device=device,
                          danger_predictor=danger_predictor)
    col.set_oracle_gamma(1.0)
    eps = col.play(n_games, 1, mode='train')
    trans = [t for e in eps for t in e['transitions']]
    obs = np.stack([t['obs'] for t in trans])
    mask = np.stack([t['mask'] for t in trans])
    act = np.array([int(t['action']) for t in trans], dtype=np.int64)
    return obs.astype(np.float32), mask.astype(np.float32), act


def sensitivity(policy, obs, mask, device):
    """[2b] Compare L1 (oracle complet) / L0 (oracle zero) / LS (SL)."""
    net, ref, sl_net = policy.net, policy.ref, policy.sl_net
    agree01, agree_sl1, agree_sl0 = [], [], []
    kls, dlogits, sanity, kl_deploy = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(obs), CHUNK):
            x1 = torch.as_tensor(obs[s:s + CHUNK], device=device)
            m = torch.as_tensor(mask[s:s + CHUNK], device=device)
            x0 = x1.clone()
            x0[:, N_CHANNELS:] = 0.0
            pub = x1[:, :N_CHANNELS]
            l1 = masked_logits(net(x1), m, 1.0)
            l0 = masked_logits(net(x0), m, 1.0)
            ls = masked_logits(sl_net(pub), m, 1.0)
            lr0 = masked_logits(ref(x0), m, 1.0)
            legal = m > 0.5
            agree01.append((_legal_top1(l1, m) == _legal_top1(l0, m))
                           .float().mean().item())
            agree_sl1.append((_legal_top1(l1, m) == _legal_top1(ls, m))
                             .float().mean().item())
            agree_sl0.append((_legal_top1(l0, m) == _legal_top1(ls, m))
                             .float().mean().item())
            kls.append(_mean_kl(l1, l0).mean().item())
            dlogits.append(float(((l1 - l0).abs() * legal).sum()
                                 / legal.sum().clamp(min=1.0)))
            # plomberie exacte : ref (colonnes oracle a zero) == SL public
            sanity.append(float((lr0 - ls).abs().max()))
            # comportement deploy (oracle a zero) du checkpoint vs SL
            kl_deploy.append(_mean_kl(l0, ls).mean().item())
    return {'n': len(obs),
            'agree01': float(np.mean(agree01)),
            'agree_sl1': float(np.mean(agree_sl1)),
            'agree_sl0': float(np.mean(agree_sl0)),
            'kl10': float(np.mean(kls)),
            'dlogit': float(np.mean(dlogits)),
            'sanity_max': float(np.max(sanity)),
            'kl_deploy': float(np.mean(kl_deploy))}


def per_channel_kl(policy, obs, mask, device):
    """[3] KL(L1 || L_sans_canal_i) pour chaque canal ajoute (plans puis
    danger si present)."""
    net = policy.net
    n_extra = int(net.trunk.input_conv.weight.shape[1]) - N_CHANNELS
    out = []
    with torch.no_grad():
        for c in range(n_extra):
            kls, agrees = [], []
            for s in range(0, len(obs), CHUNK):
                x1 = torch.as_tensor(obs[s:s + CHUNK], device=device)
                m = torch.as_tensor(mask[s:s + CHUNK], device=device)
                xc = x1.clone()
                xc[:, N_CHANNELS + c] = 0.0
                l1 = masked_logits(net(x1), m, 1.0)
                lc = masked_logits(net(xc), m, 1.0)
                kls.append(_mean_kl(l1, lc).mean().item())
                agrees.append((_legal_top1(l1, m) == _legal_top1(lc, m))
                              .float().mean().item())
            out.append((float(np.mean(kls)), float(np.mean(agrees))))
    return out


def danger_sensitivity(policy, predictor, obs, mask, device):
    """[2bis, plan C] Le canal danger est-il LU, et la tete transfere-t-elle ?

    Compare, sur les memes etats reels :
      L_wt   : canal danger = labels exacts (tel que collecte en gamma=1)
      L_pred : canal danger remplace par la prediction de la tete
               (condition DEPLOYABLE, gamma=0)
      L_zero : canal danger a zero (plans conserves)
    + qualite de la tete sur ces etats : separation des predictions
      entre tuiles legales deal-in (wt=1) et sures (wt=0).
    """
    net = policy.net
    dcol = int(net.trunk.input_conv.weight.shape[1]) - 1   # dernier canal
    wt = obs[:, dcol]
    preds = predictor.probs(obs[:, :N_CHANNELS]).cpu().numpy()
    acc_wp, acc_w0, kl_wp, kl_w0 = [], [], [], []
    pos_p, neg_p = [], []
    with torch.no_grad():
        for s in range(0, len(obs), CHUNK):
            x1 = torch.as_tensor(obs[s:s + CHUNK], device=device)
            m = torch.as_tensor(mask[s:s + CHUNK], device=device)
            legal = (m > 0.5).cpu().numpy()
            w = wt[s:s + CHUNK]
            xp = x1.clone()
            xp[:, dcol] = torch.as_tensor(preds[s:s + CHUNK],
                                          device=device)
            xz = x1.clone()
            xz[:, dcol] = 0.0
            l_wt = masked_logits(net(x1), m, 1.0)
            l_pred = masked_logits(net(xp), m, 1.0)
            l_zero = masked_logits(net(xz), m, 1.0)
            acc_wp.append((_legal_top1(l_wt, m) == _legal_top1(l_pred, m))
                          .float().mean().item())
            acc_w0.append((_legal_top1(l_wt, m) == _legal_top1(l_zero, m))
                          .float().mean().item())
            kl_wp.append(_mean_kl(l_wt, l_pred).mean().item())
            kl_w0.append(_mean_kl(l_wt, l_zero).mean().item())
            pos_p.append(preds[s:s + CHUNK][(w > 0.5) & legal])
            neg_p.append(preds[s:s + CHUNK][(w <= 0.5) & legal])
    pos = float(np.concatenate(pos_p).mean()) if pos_p else float('nan')
    neg = float(np.concatenate(neg_p).mean()) if neg_p else float('nan')
    return {'n': len(obs),
            'acc_wt_pred': float(np.mean(acc_wp)),
            'acc_wt_zero': float(np.mean(acc_w0)),
            'kl_wt_pred': float(np.mean(kl_wp)),
            'kl_wt_zero': float(np.mean(kl_w0)),
            'pred_dealin': pos, 'pred_sure': neg,
            'mean_wt': float(wt.mean()),
            'wt_present': bool(wt.max() > 0)}


def oracle_stats(obs):
    """Contenu des plans oracle : sont-ils non nuls sur les vraies donnees ?"""
    orv = obs[:, N_CHANNELS:]
    return {'mean': float(orv.mean()),
            'frac_nonzero': float((orv > 1e-6).mean()),
            'per_channel_mean': [float(orv[:, c].mean())
                                 for c in range(ORACLE_DIM)]}


def exact_dealin_labels(obs, mask):
    """[4a] Labels de deal-in EXACTS reconstruits depuis les plans oracle.

    Pour chaque decision : canal c (c<3) = main fermee adverse /4 -> comptes
    entiers via *4. Si la main a 13 tuiles (fermee) et shanten = 0 (tenpai),
    toute tuile legale t avec shanten(main + t) = -1 est un deal-in immediat.
    Approximations annoncees : yaku/furiten ignores, chiitoitsu inclus,
    adversaires a combos ouvertes NON detectes (partie fermee seule) ->
    la marge mesuree est une borne BASSE.
    """
    n = len(obs)
    risk = np.zeros((n, 34), dtype=bool)
    n_tenpai_states = 0
    n_melded_skipped = 0
    for i in range(n):
        legal = mask[i] > 0.5
        any_tenpai = False
        for c in range(3):
            cnt = np.rint(obs[i, N_CHANNELS + c] * 4.0).astype(np.int64)
            cnt = np.clip(cnt, 0, 4)
            tot = int(cnt.sum())
            if tot == 0:
                continue
            if tot != 13:                 # main reduite par des combos
                n_melded_skipped += 1
                continue
            if shanten_of(cnt) != 0:      # pas tenpai -> pas de deal-in ici
                continue
            any_tenpai = True
            for t in np.flatnonzero(legal):
                cnt2 = cnt.copy()
                cnt2[t] += 1
                if shanten_of(cnt2) == -1:
                    risk[i, t] = True
        n_tenpai_states += int(any_tenpai)
    return risk, n_tenpai_states, n_melded_skipped


def defense_margin(risk, l1_top1, sl_top1, mask):
    """[4b] Marge : combien de decisions le SL perd-il par deal-in evitable ?"""
    n = len(risk)
    has_risk = risk.any(axis=1)
    sl_risky = risk[np.arange(n), sl_top1]
    l1_risky = risk[np.arange(n), l1_top1]
    safe_exists = ((~risk) & (mask > 0.5)).any(axis=1)
    n_danger = int(has_risk.sum())
    return {
        'n': n,
        'n_danger': n_danger,
        'states_with_danger': float(has_risk.mean()),
        'sl_top1_deals_in': (float(sl_risky[has_risk].mean())
                             if n_danger else 0.0),
        'l1_top1_deals_in': (float(l1_risky[has_risk].mean())
                             if n_danger else 0.0),
        'margin': float((sl_risky & safe_exists).mean()),
        'mean_danger_tiles': float(risk.sum(axis=1).mean()),
    }


def _group_grad_rms(policy, group):
    """Norme RMS des gradients d'un groupe ('cols' = colonnes oracle)."""
    w = policy.net.trunk.input_conv.weight
    if group == 'cols':
        if w.grad is None:
            return 0.0
        g = w.grad[:, N_CHANNELS:]
        return float(g.norm() / (max(g.numel(), 1) ** 0.5))
    sq, cnt = 0.0, 0
    for p in policy.net.head.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().square().sum())
            cnt += p.numel()
    return (sq / max(cnt, 1)) ** 0.5 if cnt else 0.0


def gradient_pressure(policy, obs, mask, actions, risk, device,
                      lda_dealin=3.0):
    """[5] Normes de gradient des colonnes oracle / tete sous 5 pertes.

    (a) frein_KL    : exact_kl(pi(.|x) || ref(.|x)) - la penalite de
                      l'entraineur, qui pousse les colonnes vers le silence ;
    (b) PG_defense  : -(A * logp(a)) avec A = -1 si l'action jouee deal-in
                      (labels exacts de [4]), 0 sinon (depend du sampling) ;
    (b')grad_risque : d/dtheta de sum_a pi(a|x) * risk(a) - le taux de
                      deal-in ATTENDU sous la policy courante. Non nul des
                      qu'une tuile dangereuse a une probabilite non nulle,
                      meme sans deal-in echantillonne : c'est la pression
                      qu'exercerait une perte auxiliaire de risque ;
    (c) PG_bruit    : idem avec A = +-1 aleatoire (plancher de bruit).
    (d) grad_CE     : la perte CE anti deal-in du plan B (x lda_dealin),
                      cible = pi_SL renormalisee sur les tuiles legales non
                      deal-in, moyennee sur les etats a marge (>= 1 deal-in
                      legal ET >= 1 tuile sure) - identique a
                      rl2/update.py lambda_dealin*aux_loss.
    Toutes les pertes sont des moyennes sur n -> normes comparables.
    """
    net, ref = policy.net, policy.ref
    x = torch.as_tensor(obs, device=device)
    m = torch.as_tensor(mask, device=device)
    a = torch.as_tensor(actions, device=device, dtype=torch.long)
    rng = np.random.RandomState(2026)
    adv_noise = torch.as_tensor(
        rng.choice([-1.0, 1.0], size=len(obs)).astype(np.float32),
        device=device)
    adv_def = torch.as_tensor(
        (-risk[np.arange(len(risk)), actions].astype(np.float32)),
        device=device)
    risk_f = torch.as_tensor(risk.astype(np.float32), device=device)
    # [v4] masques de la perte CE (meme construction que rl2/update.py)
    safe = torch.as_tensor((~risk) & (mask > 0.5), device=device)
    hb = torch.as_tensor(
        risk.any(-1) & (~risk & (mask > 0.5)).any(-1), device=device)
    with torch.no_grad():
        lq = F.log_softmax(masked_logits(ref(x), m, 1.0), dim=-1)
    out = {}
    for name, adv in (('frein_KL', None), ('PG_defense', adv_def),
                      ('grad_risque', 'risque'), ('PG_bruit', adv_noise),
                      ('grad_CE', 'ce')):
        net.zero_grad(set_to_none=True)
        lg = masked_logits(net(x), m, 1.0)
        lp_all = F.log_softmax(lg, dim=-1)
        if adv is None:
            loss = exact_kl(lp_all, lq).mean()
        elif adv == 'risque':
            loss = (lp_all.exp() * risk_f).sum(-1).mean()
        elif adv == 'ce':
            if bool(hb.any()):
                with torch.no_grad():
                    tgt = lq.exp() * safe
                    tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-8)
                loss = lda_dealin * (-(tgt * lp_all).sum(-1))[hb].mean()
            else:
                loss = lg.sum() * 0.0
        else:
            lp = lp_all.gather(1, a[:, None]).squeeze(1)
            loss = -(adv * lp).mean()
        loss.backward()
        out[name] = {'cols_rms': _group_grad_rms(policy, 'cols'),
                     'head_rms': _group_grad_rms(policy, 'head')}
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        lp_all = F.log_softmax(masked_logits(net(x), m, 1.0), dim=-1)
        out['expected_dealin'] = float(
            (lp_all.exp() * risk_f).sum(-1).mean())
    return out


def main():
    p = argparse.ArgumentParser(
        description='Diagnostic checkpoint RL2-oracle')
    p.add_argument('--checkpoint',
                   default='checkpoints/rl2_oracle_kaiming1/latest.pt')
    p.add_argument('--sl-discard',
                   default='checkpoints/sl_unified/discard.pt')
    p.add_argument('--probe-games', type=int, default=12,
                   help='parties reelles jouees pour collecter des obs '
                        '(~70-90 decisions du learner par partie)')
    p.add_argument('--lambda-dealin', type=float, default=3.0,
                   help='lambda de la supervision CE anti deal-in du run '
                        '(pour la ligne grad_CE de [5] et le bilan des '
                        'forces) ; mettre la valeur du run en cours')
    p.add_argument('--danger-head', default=None,
                   help='[plan C v6] checkpoint danger_head.pt : sonde la '
                        'policy 284 canaux (canal danger). Avec ce flag, '
                        'les parties de collecte remplissent le canal '
                        'danger (labels wt exacts a gamma=1) et [2bis] '
                        'compare wt exact / prediction de la tete / zero.')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=12345)
    args = p.parse_args()

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else args.device

    _, ck = _checkpoint_state(args.checkpoint, 'cpu')
    print(f'checkpoint : {args.checkpoint}')
    print(f"  step={ck.get('step')}  oracle_rl2={ck.get('oracle_rl2')}  "
          f"oracle_channels={ck.get('oracle_channels')}  "
          f"config={ck.get('config')}")
    lr_now = ck.get('lr_current')
    if isinstance(lr_now, (int, float)) and lr_now > 0:
        beta_now = ck.get('beta_ref_current')
        step = int(ck.get('step') or 0)
        est_steps = step * 14   # ordre de grandeur : 2 epochs x ~7 minibatch
        print(f"  lr actuel={lr_now:g}  beta_ref={beta_now}  "
              f"best_delta={ck.get('best_delta')}")
        print(f'  budget Adam / parametre (ordre de grandeur) : lr x '
              f'~{est_steps:,} pas -> deplacement max ~{lr_now * est_steps:.3f} '
              f'(borne haute : signe de gradient constant, irrealiste en PPO)')
    else:
        print('  (lr_current absent du checkpoint : budget Adam non estime)')

    danger_arch = args.danger_head is not None
    policy = OracleRLPolicy(args.sl_discard, device, train_blocks=0,
                            temperature=1.0, init_from=args.checkpoint,
                            danger_channel=danger_arch)
    danger_predictor = None
    if danger_arch:
        from mahjong_ai.rl2_oracle.collector import DangerPredictor
        danger_predictor = DangerPredictor(args.danger_head,
                                           policy.sl_net, device=device)
    wr = weight_report(policy)

    print('=' * 72)
    print(f'[2] SENSIBILITE sur {args.probe_games} parties reelles '
          f'(collecte gamma=1, decisions du learner)')
    try:
        obs, mask, act = collect_real_observations(
            policy, args.probe_games, device, args.seed,
            danger_predictor=danger_predictor)
        st = oracle_stats(obs)
        print(f'    {len(obs)} decisions collectees ; plans oracle : '
              f'moyenne={st["mean"]:.4f}, fraction tuiles>0 = '
              f'{st["frac_nonzero"]:.3f} '
              f'(mains adv: {st["per_channel_mean"][0]:.3f}/'
              f'{st["per_channel_mean"][1]:.3f}/'
              f'{st["per_channel_mean"][2]:.3f}, '
              f'mur: {st["per_channel_mean"][3]:.3f})')
        if st['frac_nonzero'] < 0.01:
            print('    !! PLANS ORACLE QUASI NULS -> bug cote simulateur : '
                  "l'oracle ne contient rien !")
        sens = sensitivity(policy, obs, mask, device)
        real_obs = True
    except Exception as exc:
        print(f'    !! collecte impossible ({type(exc).__name__}: {exc}) -> '
              'repli sur observations aleatoires (hors distribution, '
              'indicatif seulement)')
        rng = np.random.RandomState(args.seed)
        n = 4096
        n_extra = int(policy.net.trunk.input_conv.weight.shape[1]) \
            - N_CHANNELS
        obs = rng.randn(n, N_CHANNELS + n_extra, 34).astype(np.float32) * 0.1
        obs[:, N_CHANNELS:] = (rng.rand(n, n_extra, 34) > 0.8) * 0.25
        mask = np.zeros((n, 34), np.float32)
        for i in range(n):
            mask[i, rng.choice(34, size=int(rng.randint(1, 14)),
                               replace=False)] = 1.0
        act = np.array([int(np.flatnonzero(mask[i])[0]) for i in range(n)],
                       dtype=np.int64)
        sens = sensitivity(policy, obs, mask, device)
        real_obs = False

    print(f'    plomberie max|ref(zero) - SL|        = '
          f'{sens["sanity_max"]:.2e}   (doit etre ~0 : invariant zero-oracle)')
    print(f'    accord top-1 L1(oracle) vs L0(zero)  = '
          f'{100.0 * sens["agree01"]:.2f} %   <-- METRIC CLE')
    print(f'    accord top-1 L1(oracle) vs SL        = '
          f'{100.0 * sens["agree_sl1"]:.2f} %')
    print(f'    accord top-1 L0(zero)   vs SL        = '
          f'{100.0 * sens["agree_sl0"]:.2f} %')
    print(f'    KL(L1 || L0) moyenne                 = {sens["kl10"]:.4f}')
    print(f'    ecart moyen |L1-L0| (legal)          = {sens["dlogit"]:.4f}')
    print(f'    KL deploy(zero) || SL  sur etats reels = '
          f'{sens["kl_deploy"]:.4f}   (= le klSL0 des logs [upd])')

    print('=' * 72)
    print('[3] INFLUENCE PAR CANAL AJOUTE (KL si canal mis a zero)')
    n_extra = int(policy.net.trunk.input_conv.weight.shape[1]) - N_CHANNELS
    names = list(ORACLE_CHANNEL_NAMES)
    if n_extra > ORACLE_DIM:
        names.append('danger')
    for c, (kl_c, ag_c) in enumerate(
            per_channel_kl(policy, obs, mask, device)):
        print(f'    canal {c} ({names[c]:<12}) : '
              f'KL={kl_c:.4f}  changement top-1={100.0 * (1.0 - ag_c):.2f} %')

    # ---- [2bis] canal danger (plan C) ----
    if danger_arch:
        print('=' * 72)
        print('[2bis] CANAL DANGER (labels wt vs prediction tete vs zero)')
        try:
            ds = danger_sensitivity(policy, danger_predictor, obs, mask,
                                    device)
            if not ds['wt_present']:
                print('    !! canal danger tout nul dans les observations : '
                      'la collecte gamma=1 n a pas rempli wt (verifier que '
                      '--danger-head est bien passe) -> metriques sans '
                      'objet')
            else:
                print(f'    usage du canal : accord top-1 wt vs zero = '
                      f'{100.0 * ds["acc_wt_zero"]:.2f} %  '
                      f'KL(wt||zero)={ds["kl_wt_zero"]:.4f}   '
                      f'<= METRIC CLE plan C')
                print(f'    transfert      : accord top-1 wt vs pred = '
                      f'{100.0 * ds["acc_wt_pred"]:.2f} %  '
                      f'KL(wt||pred)={ds["kl_wt_pred"]:.4f}')
                print(f'    tete danger sur ces etats : p(deal-in) moyenne '
                      f'{ds["pred_dealin"]:.3f} sur tuiles deal-in exactes '
                      f'vs {ds["pred_sure"]:.3f} sur sures '
                      f'(separation {ds["pred_dealin"] - ds["pred_sure"]:+.3f})')
                if ds['acc_wt_zero'] >= 0.98:
                    print('    -> le reseau IGNORE encore le canal danger '
                          '(comme les plans) : verifier lr_oracle et le '
                          'nombre d updates depuis le debut du run')
                elif ds['acc_wt_pred'] >= 0.99:
                    print('    -> le canal est lu mais la tete ne change '
                          'rien a gamma=0 : surveiller le transfert '
                          'pendant l anneal gamma')
                else:
                    print('    -> le canal danger est LU et la tete '
                          'influence la policy : le plan C progresse.')
        except Exception as exc:
            print(f'    !! sensibilité danger impossible '
                  f'({type(exc).__name__}: {exc})')

    # ---- [4] marge defensive exacte ----
    print('=' * 72)
    margin = None
    if real_obs:
        print('[4] MARGE DEFENSIVE EXACTE (labels reconstruits des plans '
              'oracle ; borne basse)')
        try:
            risk, n_tenpai, n_melded = exact_dealin_labels(obs, mask)
            print(f'    mains adverses reconstruites : {n_tenpai} etats avec '
                  f'au moins un adversaire tenpai ferme, {n_melded} mains a '
                  f'combos ouvertes (ignorees, borne basse)')
            with torch.no_grad():
                l1t, slt = [], []
                for s in range(0, len(obs), CHUNK):
                    x1 = torch.as_tensor(obs[s:s + CHUNK], device=device)
                    m = torch.as_tensor(mask[s:s + CHUNK], device=device)
                    l1t.append(_legal_top1(
                        masked_logits(policy.net(x1), m, 1.0), m).cpu())
                    slt.append(_legal_top1(
                        masked_logits(
                            policy.sl_net(x1[:, :N_CHANNELS]), m, 1.0),
                        m).cpu())
                l1_top1 = torch.cat(l1t).numpy()
                sl_top1 = torch.cat(slt).numpy()
            margin = defense_margin(risk, l1_top1, sl_top1, mask)
            if margin['n_danger'] < 5:
                print('    (moins de 5 etats avec deal-in exact possible : '
                      'marge non mesurable sur cet echantillon - augmenter '
                      '--probe-games si les adversaires tenpai sont rares)')
            else:
                print(f"    etats avec >=1 tuile deal-in exacte : "
                      f"{100.0 * margin['states_with_danger']:.1f} %  "
                      f"(tuiles dangereuses/decision : "
                      f"{margin['mean_danger_tiles']:.2f})")
                print(f"    top-1 du SL = deal-in exact          : "
                      f"{100.0 * margin['sl_top1_deals_in']:.1f} % "
                      f"de ces etats")
                print(f"    top-1 du checkpoint (oracle) idem    : "
                      f"{100.0 * margin['l1_top1_deals_in']:.1f} %")
                print(f"    MARGE (SL deal-in ET tuile sure legale existe): "
                      f"{100.0 * margin['margin']:.1f} % des decisions")
                print('    (adversaires a combos ouvertes ignores -> borne '
                      'basse ; un defenseur parfait devierait sur ces etats)')
        except Exception as exc:
            print(f'    !! calcul des labels impossible '
                  f'({type(exc).__name__}: {exc})')
    else:
        print('[4] MARGE DEFENSIVE : sautee (observations aleatoires)')

    # ---- [5] pression de gradient ----
    print('=' * 72)
    grads = None
    print('[5] PRESSION DE GRADIENT (memes etats ; temperature=1)')
    try:
        grads = gradient_pressure(policy, obs, mask, act,
                                  risk if real_obs and margin else
                                  np.zeros((len(obs), 34), bool), device,
                                  lda_dealin=args.lambda_dealin)
        for name, g in grads.items():
            if name == 'expected_dealin':
                continue
            print(f'    {name:<11} : colonnes oracle RMS={g["cols_rms"]:.3e}  '
                  f'tete RMS={g["head_rms"]:.3e}')
        print(f'    (grad_CE = perte CE anti deal-in x lambda='
              f'{args.lambda_dealin:g}, meme construction que rl2/update.py)')
        if real_obs and margin is not None and margin['n_danger'] >= 5:
            ce_c = grads['grad_CE']['cols_rms']
            ce_h = grads['grad_CE']['head_rms']
            fk_c = grads['frein_KL']['cols_rms']
            fk_h = grads['frein_KL']['head_rms']
            beta_now = ck.get('beta_ref_current') or 0.001
            print('    bilan des forces (composantes de signe constant) :')
            print(f'      colonnes : CE(lambda)={ce_c:.3e}  '
                  f'frein KL(beta={beta_now:g})={fk_c:.3e}  '
                  f'net={ce_c - fk_c:+.3e}')
            print(f'      tete     : CE(lambda)={ce_h:.3e}  '
                  f'frein KL(beta={beta_now:g})={fk_h:.3e}  '
                  f'net={ce_h - fk_h:+.3e}')
            if args.lambda_dealin > 0:
                print(f'      avec beta-min 1e-4 : colonnes net='
                      f'{ce_c - fk_c * 1e-4 / max(beta_now, 1e-12):+.3e}  '
                      f'tete net='
                      f'{ce_h - fk_h * 1e-4 / max(beta_now, 1e-12):+.3e}')
        print(f'    taux de deal-in attendu sous la policy courante : '
              f'{grads["expected_dealin"]:.4f}')
        if real_obs and margin and margin['n_danger'] >= 5:
            gr = grads['grad_risque']['cols_rms']
            pb = max(grads['PG_bruit']['cols_rms'], 1e-30)
            pd = grads['PG_defense']['cols_rms']
            fk = grads['frein_KL']['cols_rms']
            # FIX v3 : le print redondant qui reference risk_f (local a
            # gradient_pressure) hors de portee est supprime -> NameError.
            # La valeur est deja affichee juste au-dessus via
            # grads['expected_dealin'] (meme quantite : somme pi*risk).
            if gr > 3.0 * pb:
                print(f'    -> le risque evitable se projette {gr / pb:.1f}x '
                      'au-dessus du bruit : une perte auxiliaire de risque '
                      '(plan B) aura de la traction sur les colonnes.')
            if pd > 3.0 * pb:
                print('    -> meme le PG pur porte le signal (deal-ins '
                      'echantillonnes suffisants) : le plan A peut suffire.')
            if pd <= 3.0 * pb and gr <= 3.0 * pb:
                print('    -> ni le PG ni le risque ne se projettent mieux '
                      'que du bruit sur les colonnes : le PG seul ne '
                      'suffira jamais ; la supervision CE (grad_CE '
                      'ci-dessus) est le seul signal de signe constant.')
            if fk > 3.0 * max(gr, pd, 1e-30):
                print("    le frein KL domine tout le reste : baisser "
                      "beta-min/beta-ref en phase oracle.")
    except Exception as exc:
        print(f'    !! mesure de gradient impossible '
              f'({type(exc).__name__}: {exc})')

    # ---- verdict ----
    print('=' * 72)
    std_obs, std_init = wr['oracle_std'], wr['kaiming_std']
    at_init = (abs(std_obs - std_init) / max(std_init, 1e-12) < 0.05)
    if sens['agree01'] >= 0.98:
        print("VERDICT : le reseau IGNORE l'oracle "
              f'(accord top-1 {100.0 * sens["agree01"]:.2f} %, '
              f'KL(L1||L0)={sens["kl10"]:.4f}).')
    else:
        print("VERDICT : le reseau UTILISE l'oracle "
              f'({100.0 * (1.0 - sens["agree01"]):.1f} % de decisions '
              f'changees, KL={sens["kl10"]:.3f}).')
    if wr.get('danger_std') is not None and wr.get('danger_kaiming_std'):
        # [v6.1] plan C : verdict PAR BLOC (attentes kaiming différentes).
        d_std, d_init = wr['danger_std'], wr['danger_kaiming_std']
        p_std, p_init = wr['plans_std'], wr['plans_kaiming_std']
        d_at = abs(d_std - d_init) / max(d_init, 1e-12) < 0.05
        p_at = abs(p_std - p_init) / max(p_init, 1e-12) < 0.05
        if d_at and p_at:
            print(f"  colonnes plans & danger A LEUR INITIALISATION "
                  f"(plans {p_std:.4f} ~ {p_init:.4f} ; danger {d_std:.4f} "
                  f"~ {d_init:.4f}) : NEUTRE tot dans le run. La lecture du "
                  f"canal danger se juge sur [2bis] (accord wt-vs-zero "
                  f"<= ~97 %, KL >= 0.01) et sur EVAL-ORACLE >= +0.05 vers "
                  f"upd ~200 — PAS sur std.")
        elif not d_at:
            print(f"  colonne danger EN MOUVEMENT (std {d_std:.4f} vs init "
                  f"{d_init:.4f}) : le gradient PPO passe par elle — "
                  f"comparer aux sondes précédentes pour la tendance.")
    elif at_init:
        lo = ck.get('lr_oracle_current')
        n_upd = int(ck.get('step') or 0)
        if isinstance(lo, (int, float)) and lo > 0 and n_upd > 0:
            n_steps = n_upd * 14
            # [v5] lecture SNR : le bilan [5] compare des RMS de gradient
            # sur UN batch ; sous Adam, un paramètre ne bouge que selon le
            # gradient MOYEN inter-batch divisé par son RMS. La dérive
            # observée des colonnes mesure directement ce rapport.
            drift = max(std_obs ** 2 - std_init ** 2, 0.0) ** 0.5
            budget = lo * n_steps
            snr = drift / budget if budget > 0 else 0.0
            print(f"  les colonnes oracle sont A LEUR INITIALISATION "
                  f"(std {std_obs:.4f} ~ init {std_init:.4f}, derive "
                  f"~{drift:.3f} ~ marche aleatoire) MALGRE un budget Adam "
                  f"lr_oracle={lo:g} x ~{n_steps:,} pas (deplacement "
                  f"possible ~{budget:.2f}/parametre) : le budget est "
                  f"disculpe. ATTENTION : le bilan [5] compare des RMS sur "
                  f"UN batch ; sous Adam seul le gradient MOYEN inter-batch "
                  f"compte, et sa composante constante sur les colonnes est "
                  f"~{100.0 * snr:.1f} % du bruit (derive/budget) -> la "
                  f"supervision CE ne se projette PAS de facon consistante "
                  f"sur les colonnes a travers 16 blocs geles (pas de chemin "
                  f"court). Le frein KL a beta-min n'est PAS le coupable.")
        else:
            print(f"  les colonnes oracle sont A LEUR INITIALISATION "
                  f"(std {std_obs:.4f} ~ init kaiming {std_init:.4f}) : elles "
                  f"n'ont jamais bouge de facon consistante.")
    if real_obs and margin is not None and margin['n_danger'] >= 5 \
            and margin['margin'] > 0.03:
        print(f"  l'info parfaite offerte par l'oracle laisse au moins "
              f"{100.0 * margin['margin']:.1f} % de decisions evitables par "
              f"defense immediate : le gain potentiel est REEL, c'est la "
              f"voie d'apprentissage qui manque.")
    if grads is not None and real_obs and margin and margin['n_danger'] >= 5:
        gr, pb, pd, fk = (grads['grad_risque']['cols_rms'],
                          max(grads['PG_bruit']['cols_rms'], 1e-30),
                          grads['PG_defense']['cols_rms'],
                          grads['frein_KL']['cols_rms'])
        if gr > 3.0 * pb or pd > 3.0 * pb:
            print("  lecture [5] : le signal defense traverse l'architecture "
                  "-> Plan A (lr-oracle eleve + frein assoupli) d'abord ; "
                  "plan B (perte de risque) si la sensibilite ne decolle pas "
                  "en ~300 updates.")
        else:
            print("  lecture [5] : signal defense ~ bruit sur les colonnes "
                  "-> Plan B (supervision dense par labels exacts) requis "
                  "des le depart.")
        if fk > 3.0 * max(gr, pd, 1e-30):
            print("  le frein KL domine le signal : baisser beta-min/beta-ref "
                  "en phase oracle.")
    print(f'  plan A (hyperparametres) et plan B (supervision dense) : '
          f'{RECO_PATH}')
    print('=' * 72)


if __name__ == '__main__':
    main()
