"""Tests de la source de danger wt (étape 3b) : checkpoint RL3 -> sweep.

    python -m mahjong_ai.test_wt_danger

Checkpoints factices 32ch x 4 blocs, CPU, sans partie jouée. Invariants :

  W1. WtDangerSource refuse un checkpoint sans clé 'aux' ;
  W2. p_tensor refuse une source NON calibrée (leçon sweep v1) ;
  W3. calibration température : T retrouvée sur un signal planté NON
      séparable (labels = Bernoulli(sigma(2 * z_normalise))) — T vrai =
      std(z_brut)/2 puisque la calibration ajuste sur les logits BRUTS de
      la tête, ECE améliorée, AUC > 0.60 ;
  W4. blend (source wt) == calcul manuel : score = logit − λ·p sur les
      quasi-égalités légales, argmax exact ;
  W5. blend inactif == PPOAgent pur (argmax SL, zéro swap) ;
  W6. incohérence d'arch checkpoint RL3 / SL refusée ;
  W7. la tête danger supervisée (chemin head) n'est pas affectée :
      DangerBlendAgent(danger_head) fonctionne toujours sans danger_source.
"""
import os
import sys
import tempfile

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
from mahjong_ai.envs.suphx_features import N_TILES
from mahjong_ai.rl2.auxiliary import AuxHeads
from mahjong_ai.rl.train_danger_head import DangerHead
from mahjong_ai.rl.wt_danger import WtDangerSource
from mahjong_ai.rl.eval_danger_blend import DangerBlendAgent

CH, NB, TB, RB = 32, 4, 2, 2      # tronc 4 blocs : 2 rep + 2 PPO
HID = 16

ok = True
def check(c, m):
    global ok
    print(("  [OK  ] " if c else "  [FAIL] ") + m); ok &= bool(c)


def make_sl_dir(d):
    torch.manual_seed(7)
    os.makedirs(d, exist_ok=True)
    for head in ['discard', 'riichi', 'chow', 'pong', 'kong']:
        m = build_model(head, channels=CH, n_blocks=NB, binary_hidden=64,
                        in_channels=N_CHANNELS)
        torch.save({'model_state_dict': m.state_dict(), 'val_acc': 0.5,
                    'config': {'channels': CH, 'n_blocks': NB,
                               'binary_hidden': 64}},
                   os.path.join(d, f'{head}.pt'))
    return os.path.join(d, 'discard.pt')


def make_rl3_ckpt(path, sl_discard):
    """Checkpoint RL3 factice : policy = poids SL (au pas 0), têtes aux."""
    torch.manual_seed(11)
    ck = torch.load(sl_discard, map_location='cpu', weights_only=False)
    sd = {k: v.clone() for k, v in ck['model_state_dict'].items()}
    aux = AuxHeads(CH, HID, tasks=['wt', 'tp'])
    torch.save({'policy': sd, 'model_state_dict': sd, 'rl2': True,
                'config': {'channels': CH, 'n_blocks': NB,
                           'in_channels': N_CHANNELS},
                'aux': aux.state_dict(),
                'aux_cfg': aux.config()},
               path)
    return path


def make_shards(d, src, slope=3.0, n_rows=512, n_games=50, seed=5):
    """Shards danger synthétiques : label = sigma(slope * logit_wt(obs)).

    La relation plantée est sigma(2 * z_normalise) : en unités de logits
    BRUTS (celles que calibrate() ajuste), T vrai = std(z_brut) / 2."""
    os.makedirs(d, exist_ok=True)
    rng = np.random.RandomState(seed)
    obs = rng.randn(n_rows, N_CHANNELS, N_TILES).astype(np.float32)
    with torch.no_grad():
        z = src.wt_logits(obs).numpy().astype(np.float64)   # (N, 34)
    z_std = float(z.std())                                  # unités brutes
    z = (z - z.mean()) / max(z.std(), 1e-9)                 # signal planté
    p = 1.0 / (1.0 + np.exp(-slope * z))
    danger = (rng.uniform(size=p.shape) < p).astype(np.float32)
    mask = np.zeros((n_rows, N_TILES), np.float32)
    for i in range(n_rows):
        mask[i, rng.choice(N_TILES, 14, replace=False)] = 1.0
    danger *= mask                                          # légales only
    game = rng.randint(0, n_games, n_rows).astype(np.int64)
    action = np.zeros(n_rows, np.int64)
    np.savez(os.path.join(d, 'danger_shard_00.npz'),
             obs_normal=obs, mask=mask, danger=danger, action=action,
             game=game)
    return z_std


def main():
    torch.set_num_threads(2)
    tmp = tempfile.mkdtemp(prefix='wt_danger_')
    sl_discard = make_sl_dir(tmp)
    rl3 = make_rl3_ckpt(os.path.join(tmp, 'rl3_latest.pt'), sl_discard)

    print("\n== W1 : checkpoint sans clé 'aux' refusé ==")
    try:
        WtDangerSource(sl_discard, sl_discard, 'cpu',
                       train_blocks=TB, rep_blocks=RB)
        check(False, "source acceptée sans 'aux' (aurait dû refuser)")
    except SystemExit:
        check(True, "checkpoint sans 'aux' refusé")

    print("\n== W2 : source non calibrée refusée ==")
    src = WtDangerSource(rl3, sl_discard, 'cpu',
                         train_blocks=TB, rep_blocks=RB)
    obs = np.random.RandomState(0).randn(3, N_CHANNELS, N_TILES)\
        .astype(np.float32)
    try:
        src.p_tensor(obs)
        check(False, "p_tensor accepté sans calibration")
    except SystemExit:
        check(True, "p_tensor refuse sans calibration (allow_raw=False)")
    z = src.wt_logits(obs)
    check(tuple(z.shape) == (3, N_TILES), f"logits wt {tuple(z.shape)}")

    print("\n== W3 : calibration température sur signal planté ==")
    shards = os.path.join(tmp, 'danger_data')
    # slope 2 + z normalisé : p = sigma(2z) reste non séparable -> le MLE
    # de T est bien défini ; un slope trop fort rend les données
    # séparables et T diverge vers 0 (comportement attendu, pas un bug).
    # La calibration ajuste sur les logits BRUTS : T vrai = z_std/slope.
    z_std = make_shards(shards, src, slope=2.0)
    t_true = z_std / 2.0
    calib = src.calibrate(shards, val_fold=0, batch_size=256, steps=200)
    check(abs(calib['T'] - t_true) < 0.3 * t_true,
          f"T={calib['T']:.4f} ~ std(z_brut)/2={t_true:.4f}")
    check(calib['ece_after'] <= calib['ece_before'] + 1e-9,
          f"ECE {calib['ece_before']:.4f} -> {calib['ece_after']:.4f}")
    check(calib['auc'] > 0.60, f"AUC={calib['auc']:.4f} > 0.60")
    p = src.p_numpy(obs)
    check(p.shape == (3, N_TILES) and p.min() >= 0 and p.max() <= 1,
          "p calibrée dans [0,1]")

    print("\n== W4 : blend (source wt) == calcul manuel ==")
    torch.manual_seed(3)
    agent = DangerBlendAgent(None, tau=2.0, lam=1.0, danger_source=src,
                             sl_discard_path=sl_discard,
                             sl_frozen_dir=tmp, device='cpu')
    B = 6
    on = np.random.RandomState(1).randn(B, N_CHANNELS, N_TILES)\
        .astype(np.float32)
    oo = np.zeros((B, 4, N_TILES), np.float32)
    mk = np.zeros((B, N_TILES), np.float32)
    for i in range(B):
        mk[i, np.random.RandomState(2 + i).choice(N_TILES, 14,
                                                  replace=False)] = 1.0
    agent.blend_active = True
    a1, _, _, _ = agent.act_rl(on, oo, mk, gamma_t=0.0, deterministic=True)
    # calcul manuel (réplique de act_rl)
    with torch.no_grad():
        x = torch.cat([torch.as_tensor(on), torch.zeros(B, 4, N_TILES)],
                      dim=1)
        logits = agent.policy(x)
        masked = logits + (torch.as_tensor(mk) - 1.0) * 1e9
        top1 = masked.max(dim=-1, keepdim=True).values
        near = (masked > top1 - 2.0) & (torch.as_tensor(mk) > 0)
        p_t = src.p_tensor(on)
        a_exp = ((masked - p_t).masked_fill(~near, -1e9)).argmax(dim=-1)
    check((a1 == a_exp.numpy()).all(), "actions == argmax du score manuel")

    print("\n== W5 : blend inactif == PPOAgent pur ==")
    agent.reset_counters()            # les compteurs de W4 ne comptent plus
    agent.blend_active = False
    a2, _, _, _ = agent.act_rl(on, oo, mk, gamma_t=0.0, deterministic=True)
    with torch.no_grad():
        a_sl = masked.argmax(dim=-1)
    check((a2 == a_sl.numpy()).all(), "argmax SL inchangé (baseline)")
    check(agent.n_blend_swaps == 0, "0 swap compté hors blend")

    print("\n== W6 : arch RL3 / SL incohérente refusée ==")
    m16 = build_model('discard', channels=16, n_blocks=NB,
                      in_channels=N_CHANNELS)
    d16 = os.path.join(tmp, 'discard16.pt')
    torch.save({'model_state_dict': m16.state_dict(),
                'config': {'channels': 16, 'n_blocks': NB}}, d16)
    try:
        DangerBlendAgent(None, tau=2.0, lam=1.0, danger_source=src,
                         sl_discard_path=d16, sl_frozen_dir=tmp,
                         device='cpu')
        check(False, "couple incohérent accepté")
    except SystemExit:
        check(True, "arch RL3 != SL refusée")

    print("\n== W7 : chemin head inchangé (tête danger supervisée) ==")
    dh = DangerHead(CH, 128)
    dh_path = os.path.join(tmp, 'danger_head_cal.pt')
    torch.save({'head': dh.state_dict(),
                'config': {'channels': CH, 'n_blocks': NB, 'hidden': 128},
                'calib': {'method': 'temperature', 'T': 1.0},
                'metrics': {'auc': 0.8, 'ece': 0.01}}, dh_path)
    agent2 = DangerBlendAgent(dh_path, tau=2.0, lam=1.0,
                              sl_discard_path=sl_discard,
                              sl_frozen_dir=tmp, device='cpu')
    check(agent2.danger_source is None, "head path : danger_source None")
    a3, _, _, _ = agent2.act_rl(on, oo, mk, gamma_t=0.0, deterministic=True)
    check(a3.shape == (B,), "head path : act_rl fonctionne")

    print("\n" + ("TOUS LES TESTS PASSENT" if ok else "ÉCHECS"))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
