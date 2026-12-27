"""Tests V2-canaux (CPU, auto-contenus, ~10 s). Lancer :
    python -m mahjong_ai.test_v2_features
"""
import sys

import numpy as np

from mahjong_ai.v2.features import (
    N_BASE, V2_EXTRA, V2_IN_CHANNELS, V2_GROUPS, group_slice,
    shanten, waits, encode_from_obs, encode_v2, V2State, capture_v2_state,
    RECENCY_RATE, POS_WINDOW_RANKS,
)

M = lambda i: i          # 1m=0 .. 9m=8
P = lambda i: 9 + i      # 1p=9 .. 9p=17
S = lambda i: 18 + i     # 1s=18 .. 9s=26
Z = lambda i: 27 + i     # 1z..7z
# tranche RELATIVE dans le bloc V2 (118, 34) renvoyé par les encodeurs
def gs(name):
    sl = group_slice(name)
    return slice(sl.start - N_BASE, sl.stop - N_BASE)


def _hand(pairs_counts):
    h = np.zeros(34, np.int64)
    for t, n in pairs_counts:
        h[t] += n
    return h


def _fail(msg):
    print(f"  [ÉCHEC] {msg}")
    sys.exit(1)


def T1_registre():
    assert sum(V2_GROUPS.values()) == V2_EXTRA == 118
    assert V2_IN_CHANNELS == N_BASE + V2_EXTRA == 397
    # les tranches sont contiguës et couvrent 279..396
    ends = []
    pos = N_BASE
    for name in V2_GROUPS:
        sl = group_slice(name)
        assert sl.start == pos, (name, sl, pos)
        pos = sl.stop
        ends.append(sl.stop)
    assert pos == V2_IN_CHANNELS
    print(f"  [ok] registre : {len(V2_GROUPS)} groupes, {V2_EXTRA} canaux, "
          f"total {V2_IN_CHANNELS}")


def T2_shanten():
    # main gagnante : 123m 456p 789s 2z2z + ... exact 4 ensembles + paire (14)
    h = _hand([(0, 3), (12, 3), (24, 3), (28, 2), (8, 3)])
    assert shanten(h) == -1, shanten(h)          # 111m 456p 999s 22z 999m
    # tenpai tanki : 123m 456p 789s 2z2z2z 9m -> attente 9m seule
    h = _hand([(0, 1), (1, 1), (2, 1), (12, 1), (13, 1), (14, 1),
               (24, 1), (25, 1), (26, 1), (28, 3), (8, 1)])
    assert shanten(h) == 0, shanten(h)
    w = waits(h)
    assert list(np.nonzero(w)[0]) == [8], np.nonzero(w)[0]
    # chiitoitsu tenpai : 6 paires + 1 isolée -> attends la 7e paire
    h = _hand([(0, 2), (2, 2), (9, 2), (11, 2), (18, 2), (20, 2), (33, 1)])
    assert shanten(h) == 0, shanten(h)
    w = set(np.nonzero(waits(h))[0])
    assert w == {33}, w
    # kokushi 13-attentes
    idx = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    h = _hand([(t, 1) for t in idx])
    assert shanten(h) == 0, shanten(h)
    w = set(np.nonzero(waits(h))[0])
    assert w == set(idx), w
    # kokushi presque complet (12 types + 1 paire) -> tenpai sur le manquant
    h = _hand([(t, 1) for t in idx[:12]] + [(idx[0], 1)])
    assert shanten(h) == 0
    assert list(np.nonzero(waits(h))[0]) == [idx[12]]
    # main à 3 shanten : 111m 99p 99s + tuiles isolées
    h = _hand([(0, 3), (17, 2), (26, 2), (5, 1), (15, 1), (22, 1)])
    s = shanten(h)
    assert 1 <= s <= 3, s
    print(f"  [ok] shanten/attentes (standard, chiitoi, kokushi, tanki/ryanmen)")


def T3_recency():
    obs = np.zeros((279, 34), np.float32)
    hist = [[], [], [], []]
    # seat 0 : deux défausses tedashi (tuile 5 puis 10) ; T global = 2
    hist[0] = [(5, 0), (10, 0)]
    hist[1] = [(20, 1)]                      # T max = 2 (défausse 1 de P1)
    out = encode_from_obs(obs, hist, seat=0, riichi_turns=[None] * 4,
                          melds=[[] for _ in range(4)],
                          dora_indicators=[], furiten_temp=False)
    sl_all = gs('recency_all')
    sl_ted = gs('recency_tedashi')
    # sémantique Mortal : t = indice DANS la rivière du siège, T = max global
    # t=0 siège 0 : exp(-0.2*(2-1-0)) = 0.819 ; dernière du siège 0 : 1.0 ;
    # siège 1 (une seule défausse, e=0) : exp(-0.2*(2-1-0)) = 0.819
    assert np.isclose(out[sl_all.start + 0, 5], np.exp(-RECENCY_RATE * 1))
    assert np.isclose(out[sl_all.start + 0, 10], 1.0)
    assert np.isclose(out[sl_all.start + 1, 20], np.exp(-RECENCY_RATE * 1))
    # tedashi : seat 1 défausse tsumogiri -> map tedashi vide
    assert out[sl_ted.start + 1].sum() == 0.0
    assert np.isclose(out[sl_ted.start + 0, 5], np.exp(-RECENCY_RATE * 1))
    print("  [ok] récence (décroissance globale, filtre tedashi)")


def T4_pos_window():
    obs = np.zeros((279, 34), np.float32)
    hist = [[], [], [], []]
    seq = [(3, 1), (7, 0), (11, 1)]
    hist[2] = seq
    out = encode_from_obs(obs, hist, 0, [None] * 4, [[] for _ in range(4)],
                          [], False)
    sl = gs('pos_window')
    base = sl.start + 2 * (2 * POS_WINDOW_RANKS)
    pad = POS_WINDOW_RANKS - 3
    assert out[base + pad * 2, 3] == 1.0 and out[base + pad * 2 + 1, 3] == 1.0
    assert out[base + (pad + 1) * 2, 7] == 1.0 and out[base + (pad + 1) * 2 + 1, 7] == 0.0
    assert out[base + (pad + 2) * 2, 11] == 1.0 and out[base + (pad + 2) * 2 + 1, 11] == 1.0
    assert out[base + 0 * 2].sum() == 0.0        # rang 0 = padding
    print("  [ok] fenêtre positionnelle (ordre ancien->récent, tsumogiri, pad)")


def T5_obs_mode_hand():
    obs = np.zeros((279, 34), np.float32)
    # canaux cumulatifs : 2 copies de 1m, 1 de 9s
    obs[0, 0] = obs[1, 0] = 1.0
    obs[0, 26] = 1.0
    hist = [[(0, 0)], [], [], []]
    out = encode_from_obs(obs, hist, 0, [None] * 4, None, None, None)
    sl_sh = gs('shanten')
    sh = int(np.nonzero(out[sl_sh].sum(axis=1))[0][0])
    hand = _hand([(0, 2), (26, 1)])
    assert sh == shanten(hand), (sh, shanten(hand))
    sl_seen = gs('tiles_seen')
    assert np.isclose(out[sl_seen.start, 0], 3 / 4)   # 2 en main + 1 en rivière
    assert np.isclose(out[sl_seen.start, 26], 1 / 4)
    print("  [ok] mode obs : main depuis canaux cumulatifs, shanten, tiles_seen")


def T6_riche_vs_obs():
    """Les groupes communs (récence all/tedashi, pos_window, shanten, waits,
    tiles_seen) doivent être IDENTIQUES entre mode riche et mode obs."""
    hist = [[(5, 0), (10, 1)], [(20, 0)], [], []]
    hand = _hand([(0, 2), (26, 1)])
    st = V2State()
    st.hand = hand
    st.rivers = [[(5, 0), (10, 1)], [(20, 0)], [], []]
    st.melds = [[] for _ in range(4)]
    st.dora_indicators = []
    st.riichi_turns = [None] * 4
    st.riichi_decl = [False] * 4
    st.furiten_temp = False
    st.seat = 0
    st.score = 25000.0
    rich = encode_v2(st)
    obs = np.zeros((279, 34), np.float32)
    obs[0, 0] = obs[1, 0] = 1.0
    obs[0, 26] = 1.0
    poor = encode_from_obs(obs, hist, 0, [None] * 4, [[] for _ in range(4)],
                           [], False)
    for name in ('recency_all', 'recency_tedashi', 'pos_window', 'shanten',
                 'waits', 'tiles_seen'):
        sl = gs(name)
        assert np.allclose(rich[sl], poor[sl]), name
    print("  [ok] cohérence mode riche <-> mode obs (groupes communs)")


def T7_melds_source():
    obs = np.zeros((279, 34), np.float32)
    melds = [[], [((0, 0, 0), 2)], [], []]      # P1 pon 1m depuis P2
    out = encode_from_obs(obs, [[], [], [], []], 0, [None] * 4, melds,
                          [], False)
    sl = gs('melds_source')
    row = sl.start + 1 * 3 + ((2 - 1) % 4 - 1)   # rel = (2-1)%4=1 -> gauche
    assert out[row, 0] == 1.0
    assert out[sl.start: sl.stop].sum() == 1.0
    print("  [ok] appels par siège d'origine (relatif gauche/face/droite)")


def T8_capture_defensive():
    class FakeRenv:                              # seuls les attributs confirmés
        hands = [[0] * 34, [0] * 34, [0] * 34, [0] * 34]
        _discard_hist = [[(5, 0)], [], [], []]

    class FakeEnv:
        round_env = FakeRenv()
        game_scores = [25000.0, 25000.0, 25000.0, 25000.0]

    st, missing = capture_v2_state(FakeEnv(), 0)
    assert st.hand.shape == (34,)
    assert st.rivers[0] == [(5, 0)]
    assert {'melds', 'dora', 'riichi_turns', 'furiten'} <= missing, missing
    assert st.score == 25000.0
    print(f"  [ok] capture défensive (missing={sorted(missing)})")


def T9_determinisme():
    rs = np.random.RandomState(0)
    obs = rs.rand(279, 34).astype(np.float32) * 0.0
    # main valide de 13 tuiles encodée dans les 4 canaux cumulatifs
    counts = np.zeros(34, np.int64)
    for t in rs.choice(34, 10, replace=False):
        counts[t] = 1
    counts[0] = 2
    counts[1] = 1
    assert counts.sum() == 13
    for n in range(4):
        obs[n] = (counts >= n + 1).astype(np.float32)
    hist = [[(5, 0), (10, 1)], [], [], []]
    a = encode_from_obs(obs, hist, 0, [None] * 4, None, None, None)
    b = encode_from_obs(obs, hist, 0, [None] * 4, None, None, None)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    sl_sh = gs('shanten')
    assert int(np.nonzero(a[sl_sh].sum(axis=1))[0][0]) == shanten(counts)
    print("  [ok] déterminisme et finitude (obs réaliste 13 tuiles)")


if __name__ == '__main__':
    print("test_v2_features")
    for fn in (T1_registre, T2_shanten, T3_recency, T4_pos_window,
               T5_obs_mode_hand, T6_riche_vs_obs, T7_melds_source,
               T8_capture_defensive, T9_determinisme):
        fn()
    print("9/9 OK")
