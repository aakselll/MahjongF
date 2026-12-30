# -*- coding: utf-8 -*-
"""Équivalence step_ring (anneau batché) vs step() (per-seat) du FTT.

À placer à la racine du dépôt (D:\\MahjongF) et lancer :
    python test_ftt_ring.py
Durée ~10 s. Doit finir par « ÉQUIVALENCE step_ring : PASS ».
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mahjong_ai.v2.ftt import FTTConfig, FTTPolicy, K_FIELDS, TOK_NONE  # noqa

torch.manual_seed(0)

cfg = FTTConfig(d=32, layers=3, heads=4, window=8, dff=64)   # petite fenêtre
# pour tester le dépassement de fenêtre et le wrap d'anneau
net = FTTPolicy(cfg)
net.eval()


def rand_step(S=6, empty=False):
    tokens = torch.randint(0, 1000, (1, K_FIELDS, S))
    mask = torch.zeros(1, K_FIELDS, S)
    if not empty:
        mask = (torch.rand(1, K_FIELDS, S) < 0.5).float()
        tokens = tokens * mask.long()
        tokens[mask == 0] = TOK_NONE
    return tokens, mask


def check(name, a, b, tol=2e-5):
    da = (a - b).abs().max().item()
    ok = da <= tol
    print(f"  {name}: écart max {da:.2e} -> {'OK' if ok else 'ÉCHEC'}")
    assert ok, name


# ---------------------------------------------------------------- T1 ---- #
print("T1 : un siège, 20 pas (fenêtre W=8, wrap inclus)")
net.init_cache(batch=1)
net.init_cache_ring(1)
seq = [rand_step() for _ in range(20)]
for t, (tok_, mk) in enumerate(seq):
    out1 = net.step(tok_, mk)
    rows = torch.tensor([0])
    out2 = net.step_ring(tok_, mk, rows,
                         torch.tensor([t]), torch.tensor([t]))
    check(f"pas {t:02d} discard", out1['discard'], out2['discard'])
    check(f"pas {t:02d} calls  ", out1['calls'], out2['calls'])

# ---------------------------------------------------------------- T2 ---- #
print("T2 : 4 sièges, longueurs différentes, ordre quelconque (batch)")
net2 = FTTPolicy(cfg)
net2.load_state_dict(net.state_dict())
net2.eval()
net2.init_cache_ring(4)
per_seat_steps = {0: 7, 1: 3, 2: 12, 3: 5}
seat_seq = {s: [rand_step(S=4 + s) for _ in range(n)]
            for s, n in per_seat_steps.items()}
seat_caches = [None] * 4          # cache per-seat persistant par siège
pos = [0] * 4
order = [0, 2, 1, 2, 3, 0, 2, 0, 1, 2, 3, 2, 0, 2, 3, 1, 2, 2, 0, 3, 2, 2,
         2, 2, 2, 2, 2]
for s in order:
    if not seat_seq[s]:
        continue
    tok_, mk = seat_seq[s].pop(0)
    t_cur = pos[s]
    # --- per-seat (même mécanique que MIAIAgent.step_seat) ---
    net._cache = seat_caches[s]
    if net._cache is None:
        net.init_cache(batch=1)
        net._t = 0
    else:
        net._t = t_cur
    out1 = net.step(tok_, mk)
    seat_caches[s] = net._cache
    pos[s] = t_cur + 1
    # --- batché (s + lignes dormantes) ---
    B_all = 4
    tok_full = torch.full((B_all, K_FIELDS, tok_.shape[-1]), TOK_NONE,
                          dtype=torch.long)
    mk_full = torch.zeros(B_all, K_FIELDS, tok_.shape[-1])
    tok_full[s] = tok_[0]
    mk_full[s] = mk[0]
    rows = torch.tensor([s])
    t_rows = torch.tensor([t_cur])
    t_full = torch.tensor([t_cur if i == s else pos[i]
                           for i in range(B_all)])
    out2 = net2.step_ring(tok_full, mk_full, rows, t_rows, t_full)
    check(f"siège {s} t={pos[s] - 1} discard", out1['discard'],
          out2['discard'])
    check(f"siège {s} t={pos[s] - 1} calls  ", out1['calls'], out2['calls'])

# ---------------------------------------------------------------- T3 ---- #
print("T3 : reset de ligne = nouvelle manche (cache vierge)")
tok_, mk = rand_step()
B_all = 4
tok_full = torch.full((B_all, K_FIELDS, tok_.shape[-1]), TOK_NONE,
                      dtype=torch.long)
mk_full = torch.zeros(B_all, K_FIELDS, tok_.shape[-1])
tok_full[0], mk_full[0] = tok_[0], mk[0]
net.init_cache(batch=1)                       # cache vierge per-seat
out1 = net.step(tok_, mk)
net2.reset_ring_rows(torch.tensor([0]))       # ring : reset ligne 0
out2 = net2.step_ring(tok_full, mk_full, torch.tensor([0]),
                      torch.tensor([0]), torch.tensor([0, 3, 5, 2]))
check("après reset discard", out1['discard'], out2['discard'])
check("après reset calls  ", out1['calls'], out2['calls'])

# ---------------------------------------------------------------- T4 ---- #
print("T4 : batch 2 requêtes simultanées vs per-seat séparés")
s1, s2 = rand_step(), rand_step()
net.init_cache(batch=1); net._t = 0
o1 = net.step(*s1)
net.init_cache(batch=1); net._t = 0
o2 = net.step(*s2)
net2.init_cache_ring(4)
tok_full = torch.full((4, K_FIELDS, s1[0].shape[-1]), TOK_NONE,
                      dtype=torch.long)
mk_full = torch.zeros(4, K_FIELDS, s1[0].shape[-1])
tok_full[1], mk_full[1] = s1[0], s1[1]
tok_full[2], mk_full[2] = s2[0], s2[1]
rows = torch.tensor([1, 2])
out = net2.step_ring(tok_full, mk_full, rows,
                     torch.tensor([0, 0]), torch.tensor([0, 0, 0, 0]))
check("batch[0] vs seat1", out['discard'][0], o1['discard'][0])
check("batch[1] vs seat2", out['discard'][1], o2['discard'][0])

print("\n=== ÉQUIVALENCE step_ring : PASS ===")
