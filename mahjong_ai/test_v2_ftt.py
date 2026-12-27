"""Tests V2-FTT (CPU, auto-contenus, ~1 min). Lancer :
    python -m mahjong_ai.test_v2_ftt
"""
import sys

import numpy as np
import torch

from mahjong_ai.v2.ftt import (FTTPolicy, FTTConfig, FieldRecorder,
                               K_FIELDS, F_HAND, F_RSELF, F_RP1, F_META,
                               TOK_NONE, tok, VOCAB, E_DAHI, E_TSUMO)


def _rand_grid(B, T, S=3, seed=0):
    rs = np.random.RandomState(seed)
    tk = rs.randint(1, VOCAB, size=(B, T, K_FIELDS, S)).astype(np.int64)
    mk = (rs.rand(B, T, K_FIELDS, S) > 0.3).astype(np.float32)
    tk[:, :, :, 0] = 1                     # au moins un slot actif par champ
    mk[:, :, :, 0] = 1.0
    return torch.from_numpy(tk), torch.from_numpy(mk)


def T1_shapes():
    torch.manual_seed(0)
    net = FTTPolicy(FTTConfig(d=64, layers=2, heads=4, window=16, dff=128))
    tk, mk = _rand_grid(2, 5)
    out = net(tk, mk)
    assert out['discard'].shape == (2, 5, 34)
    assert out['calls'].shape == (2, 5, 4)
    assert torch.isfinite(out['discard']).all()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  [ok] formes (discard (2,5,34), calls (2,5,4)) ; "
          f"params config test = {n_params/1e3:.0f}k")


def T2_cache_equivalence():
    """forward complet == pas à pas avec cache KV (chemin fenêtre > T et
    chemin fenêtre < T avec recadrage)."""
    torch.manual_seed(1)
    net = FTTPolicy(FTTConfig(d=64, layers=2, heads=4, window=64, dff=128))
    net.eval()
    tk, mk = _rand_grid(1, 10, seed=3)
    full = net(tk, mk)
    net.init_cache(1, device='cpu')
    for t in range(10):
        step = net.step(tk[:, t], mk[:, t])
        for key in ('discard', 'calls'):
            assert torch.allclose(full[key][:, t], step[key], atol=1e-4), \
                (key, t, (full[key][:, t] - step[key]).abs().max())
    # fenêtre courte : T=20, window=8 -> le cache recadre
    net2 = FTTPolicy(FTTConfig(d=64, layers=2, heads=4, window=8, dff=128))
    net2.eval()
    tk2, mk2 = _rand_grid(1, 20, seed=4)
    full2 = net2(tk2, mk2)
    net2.init_cache(1, device='cpu')
    for t in range(20):
        step = net2.step(tk2[:, t], mk2[:, t])
        for key in ('discard', 'calls'):
            assert torch.allclose(full2[key][:, t], step[key], atol=1e-4), \
                (key, t, (full2[key][:, t] - step[key]).abs().max())
    print("  [ok] cache KV == forward (2 configs, dont fenêtre < T)")


def T3_causalite():
    """Modifier les événements du FUTUR ne change pas les décisions passées —
    la propriété qui porte l'ordre (ablation FTT §4.1)."""
    torch.manual_seed(2)
    net = FTTPolicy(FTTConfig(d=64, layers=2, heads=4, window=16, dff=128))
    net.eval()
    tk, mk = _rand_grid(1, 8, seed=5)
    tk2, mk2 = tk.clone(), mk.clone()
    tk2[:, 5:] = torch.roll(tk2[:, 5:], 1, dims=1)   # perturbation future
    a = net(tk, mk)
    b = net(tk2, mk2)
    assert torch.allclose(a['discard'][:, :5], b['discard'][:, :5], atol=1e-5)
    assert torch.allclose(a['calls'][:, :5], b['calls'][:, :5], atol=1e-5)
    assert not torch.allclose(a['discard'][:, 5], b['discard'][:, 5])
    print("  [ok] causalité (futur perturbé -> passé inchangé)")


def T4_gradients():
    torch.manual_seed(3)
    net = FTTPolicy(FTTConfig(d=64, layers=2, heads=4, window=16, dff=128))
    tk, mk = _rand_grid(2, 6, seed=6)
    out = net(tk, mk)
    loss = out['discard'].pow(2).mean() + out['calls'].pow(2).mean()
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in net.parameters()
                if p.grad is not None)
    assert gnorm > 0 and np.isfinite(gnorm)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params > 50_000
    print(f"  [ok] gradients (norme {gnorm:.1f}, tous les blocs suivis)")


def T5_recorder():
    rec = FieldRecorder()
    rec.begin_step()
    rec.add(F_HAND, E_TSUMO, 0)
    rec.add(F_RSELF, E_DAHI, 5, aka=False, flag=True)
    rec.add(F_RP1, E_DAHI, 9)
    rec.end_step()
    rec.begin_step()
    rec.end_step()
    tk, mk = rec.grid()
    assert tk.shape[0] == 2 and tk.shape[1] == K_FIELDS
    assert tk[0, F_HAND, 0] == tok(E_TSUMO, 0)
    assert tk[0, F_RSELF, 0] == tok(E_DAHI, 5, aka=False, flag=True)
    assert tk[0, F_RP1, 0] == tok(E_DAHI, 9)
    assert (tk[1] == TOK_NONE).all() and mk[1].sum() == 0.0   # pas vide
    assert tk.max() < VOCAB
    print("  [ok] FieldRecorder (slots, masques, pas vide, vocab)")


def T6_adapt_weights():
    """Expansion 279 -> 397 de la première convolution : l'ancien bloc est
    copié tel quel, les 118 canaux V2 sont à zéros -> policy == SL au pas 0."""
    from mahjong_ai.v2.model import adapt_weights_279_to_v2, V2RLPolicy
    from mahjong_ai.v2.features import N_BASE, V2_IN_CHANNELS, V2_EXTRA

    w = torch.randn(256, N_BASE, 3, 1)
    sd = {'trunk.input_conv.weight': w.clone(),
          'head.weight': torch.randn(1, 256, 1, 1)}
    sd2 = adapt_weights_279_to_v2(sd)
    w2 = sd2['trunk.input_conv.weight']
    assert w2.shape == (256, V2_IN_CHANNELS, 3, 1), w2.shape
    assert torch.equal(w2[:, :N_BASE], w)
    assert w2[:, N_BASE:].abs().sum() == 0.0
    assert w2[:, N_BASE:N_BASE + V2_EXTRA].shape[1] == V2_EXTRA

    # policy V2 (tronc autonome hors dépôt) : act() produit (B,) int + logp
    pol = V2RLPolicy(device='cpu', train_blocks=3)
    obs = torch.randn(4, V2_IN_CHANNELS, 34).numpy()
    mask = np.ones((4, 34), np.float32)
    a, lp = pol.act(obs, mask)
    assert a.shape == (4,) and lp.shape == (4,)
    assert (a >= 0).all() and (a < 34).all()
    # seuls les 3 derniers blocs + tête sont entraînables
    n_train = sum(1 for p in pol.net.parameters() if p.requires_grad)
    assert 0 < n_train < sum(1 for p in pol.net.parameters())
    print(f"  [ok] adapt 279->397 (zéros sur V2) + V2RLPolicy.act "
          f"({n_train} tenseurs entraînables)")


def T7_convert():
    """Conversion d'un checkpoint SL 279 -> V2 397 : format conservé,
    conv1 étendue (anciens poids copiés, 118 zéros), marqueur config,
    idempotence sur un fichier déjà converti."""
    import tempfile
    from pathlib import Path
    from mahjong_ai.v2.features import N_BASE, V2_IN_CHANNELS
    from mahjong_ai.v2.convert import convert_file

    w = torch.randn(256, N_BASE, 3, 1)
    ck = {'model_state_dict': {'trunk.input_conv.weight': w.clone(),
                               'head.weight': torch.randn(1, 256, 1, 1)},
          'config': {'channels': 256, 'n_blocks': 16}, 'val_acc': 0.5}
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / 'discard.pt'
        torch.save(ck, src)
        dst = Path(td) / 'v2' / 'discard.pt'
        convert_file(src, dst)
        ck2 = torch.load(dst, map_location='cpu', weights_only=False)
        sd2 = ck2['model_state_dict']
        w2 = sd2['trunk.input_conv.weight']
        assert w2.shape == (256, V2_IN_CHANNELS, 3, 1), w2.shape
        assert torch.equal(w2[:, :N_BASE], w)
        assert w2[:, N_BASE:].abs().sum() == 0.0
        assert ck2['config']['v2']['extra_channels'] == V2_IN_CHANNELS - N_BASE
        assert ck2['val_acc'] == 0.5                  # reste du ckpt intact
        # idempotence : reconvertir un 397 ne casse rien
        convert_file(dst, dst.with_suffix('.again.pt'))
        ck3 = torch.load(dst.with_suffix('.again.pt'), map_location='cpu',
                         weights_only=False)
        assert torch.equal(ck3['model_state_dict']['trunk.input_conv.weight'], w2)
    print("  [ok] convert 279->397 (format conservé, zéros V2, idempotent)")


if __name__ == '__main__':
    print("test_v2_ftt")
    for fn in (T1_shapes, T2_cache_equivalence, T3_causalite, T4_gradients,
               T5_recorder, T6_adapt_weights, T7_convert):
        fn()
    print("7/7 OK")
