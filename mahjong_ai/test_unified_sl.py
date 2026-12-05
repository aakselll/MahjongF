"""
Tests du SL multi-tache (tronc partage + blocs dedies).

    PYTHONPATH=. python mahjong_ai/test_unified_sl.py        (~1 min CPU)

T1  export_head(h) == SuphxModel(h) strict, sorties IDENTIQUES (eval)
T2  forward_mixed == forward_head par tete
T3  les checkpoints exportes se chargent comme le fait oracle_agent
    (build_model(config) + load_state_dict strict)
T4  rl2.RLPolicy(train_blocks=D) n'entraine QUE les blocs dedies de discard
T5  entrainement bout en bout sur un cache synthetique : la loss baisse, les
    5 fichiers sont exportes et rechargeables
"""
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
from mahjong_ai.agents.suphx_unified import SuphxUnified, HEADS, HEAD_N_OUT
from mahjong_ai.sl.dataset import HEAD_TO_ACTION_TYPE, SAMPLE_VERSION

OK = '\033[92mOK\033[0m'


def randomize_bn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.normal_(0, 0.3)


def make_model(ch=16, shared=3, ded=None):
    torch.manual_seed(0)
    m = SuphxUnified(channels=ch, n_shared=shared, binary_hidden=32,
                     dedicated=ded or {'discard': 2, 'riichi': 1, 'chow': 1,
                                       'pong': 1, 'kong': 1})
    randomize_bn(m)
    return m.eval()


def test_export_equivalence():
    m = make_model()
    x = torch.randn(5, N_CHANNELS, 34)
    for h in HEADS:
        sd, cfg = m.export_head(h)
        ref = build_model(h, channels=cfg['channels'],
                          n_blocks=cfg['n_blocks'],
                          binary_hidden=cfg['binary_hidden'],
                          in_channels=N_CHANNELS)
        ref.load_state_dict(sd, strict=True)
        ref.eval()
        with torch.no_grad():
            a, b = m.forward_head(x, h), ref(x)
        assert a.shape == (5, HEAD_N_OUT[h])
        assert torch.allclose(a, b, atol=1e-6), h
    print(f'T1 export == SuphxModel (5 tetes, strict)      {OK}')


def test_mixed():
    m = make_model()
    x = torch.randn(10, N_CHANNELS, 34)
    ids = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 4, 0])
    with torch.no_grad():
        out = m.forward_mixed(x, ids)
        for h, (idx, lg) in out.items():
            assert torch.allclose(lg, m.forward_head(x[idx], h), atol=1e-5), h
    assert set(out) == set(HEADS)
    print(f'T2 forward_mixed == forward_head                {OK}')


def test_loaders(tmp):
    m = make_model()
    for h in HEADS:
        sd, cfg = m.export_head(h)
        path = os.path.join(tmp, f'{h}.pt')
        torch.save({'model_state_dict': sd, 'head_type': h, 'config': cfg},
                   path)
        ck = torch.load(path, weights_only=False)
        c = ck['config']
        mm = build_model(h, channels=c.get('channels', 256),
                         n_blocks=c.get('n_blocks', 16),
                         binary_hidden=c.get('binary_hidden', 256),
                         in_channels=N_CHANNELS)
        mm.load_state_dict(ck['model_state_dict'])
    print(f'T3 chargement style oracle_agent                {OK}')

    from mahjong_ai.rl2.policy import RLPolicy
    D = m.dedicated['discard']
    pol = RLPolicy(os.path.join(tmp, 'discard.pt'), 'cpu', train_blocks=D)
    n = len(pol.net.trunk.blocks)
    assert n == m.n_shared + D and pol.first_trainable == m.n_shared
    # seuls les blocs dedies (et la tete) ont requires_grad
    for i, b in enumerate(pol.net.trunk.blocks):
        want = i >= m.n_shared
        assert all(p.requires_grad == want for p in b.parameters()), i
    print(f'T4 rl2 --train-blocks {D} = blocs dedies seuls    {OK}')


def make_synthetic_cache(d, n_files=40):
    """Cache factice au format reel. Etiquettes apprenables depuis l'obs."""
    sd = os.path.join(d, '_shards')
    os.makedirs(sd)
    rng = np.random.RandomState(0)
    samples = []
    for fid in range(n_files):
        for _ in range(60):
            h = HEADS[rng.choice(5, p=[0.5, 0.125, 0.125, 0.125, 0.125])]
            o = np.zeros((N_CHANNELS, 34), np.uint8)
            if h == 'discard':
                t = rng.randint(34)
                o[0, t] = 255
                lab = t
            elif h == 'chow':
                lab = rng.randint(4)
                o[1, lab] = 255
            else:
                lab = rng.randint(2)
                o[2, 0] = 255 if lab else 0
            samples.append((o, HEAD_TO_ACTION_TYPE[h], lab, fid, 'tonpuu'))
    for s in range(0, n_files, 20):
        part = [x for x in samples if s <= x[3] < s + 20]
        with open(os.path.join(sd, f'shard_{s:06d}_{s+20:06d}.pkl'),
                  'wb') as f:
            pickle.dump(part, f)
    with open(os.path.join(d, '_meta.pkl'), 'wb') as f:
        pickle.dump({'signature': 'x', 'n_channels': N_CHANNELS,
                     'sample_version': SAMPLE_VERSION}, f)


def test_end_to_end(tmp):
    import argparse
    from mahjong_ai.sl import train_unified_sl as T
    cache = os.path.join(tmp, 'cache')
    out = os.path.join(tmp, 'out')
    make_synthetic_cache(cache)
    a = argparse.Namespace(
        cache_dir=cache, output_dir=out, device='cpu', seed=1, resume=False,
        channels=16, n_shared=2, dedicated_discard=1, dedicated_binary=1,
        binary_hidden=32, cap_discard=5000, cap_other=2000,
        val_fraction=0.2, batch_size=64, discard_frac=0.5, epochs=3,
        steps_per_epoch=40, lr=3e-3, weight_decay=1e-4, warmup_steps=5,
        grad_clip=5.0, w_discard=1.0, weighted_heads=['chow', 'riichi'],
        log_every=1000)
    T.train(a)
    for h in HEADS:
        p = os.path.join(out, f'{h}.pt')
        assert os.path.isfile(p), p
        ck = torch.load(p, weights_only=False)
        c = ck['config']
        mm = build_model(h, channels=c['channels'], n_blocks=c['n_blocks'],
                         binary_hidden=c['binary_hidden'],
                         in_channels=N_CHANNELS)
        mm.load_state_dict(ck['model_state_dict'])
    ck = torch.load(os.path.join(out, 'discard.pt'), weights_only=False)
    assert ck['val_acc'] > 1.0 / 34 * 3, ck['val_acc']   # >> hasard
    assert os.path.isfile(os.path.join(out, 'unified_last.pt'))
    # resume : ne doit rien re-entrainer (epochs deja faits)
    a.resume = True
    T.train(a)
    print(f'T5 bout en bout (discard val_acc={ck["val_acc"]:.2f})'
          f'            {OK}')


if __name__ == '__main__':
    tmp = tempfile.mkdtemp()
    try:
        test_export_equivalence()
        test_mixed()
        test_loaders(tmp)
        test_end_to_end(tmp)
        print('\nTous les tests passent.')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
