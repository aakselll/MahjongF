"""Canaux V2 : ce que l'encodage Suphx 279 perd et que Mortal/FTT gardent.

Layout — les canaux V2 sont APPOSÉS après les 279 canaux SL (indices
279..396), ce qui permet de charger un checkpoint 279 avec la première
convolution étendue par des zéros (adapt_weights_279_to_v2, model.py) :
au pas 0 la policy V2 est EXACTEMENT la policy SL (philosophie
adapt_in_channels du dépôt, appliquée à l'ajout et non au retrait).

Registre V2_GROUPS (118 canaux, puis 34 colonnes de tuiles) :

  recency_all    4   carte de récence des défausses par siège,
                     poids exp(-0.2 * (T-1-t)) façon Mortal (T = tour
                     GLOBAL, max des longueurs de rivières)
  recency_tedashi 4  idem, défausses de la main uniquement (tedashi)
  recency_riichi 4   idem, tuile de déclaration de riichi uniquement
  pos_window     80  fenêtre positionnelle : 10 dernières défausses par
                     siège, 2 canaux par rang (masque de tuile, tsumogiri),
                     du plus ancien au plus récent
  riichi_tile    4   identité (one-hot sur colonnes) de la tuile de
                     déclaration de riichi de chaque siège
  furiten_temp   1   furiten TEMPORAIRE du joueur (1 canal broadcast)
  shanten        7   shanten de la main (standard/chiitoitsu/kokushi),
                     one-hot par buckets 0..6 (broadcast)
  waits          1   carte des attentes (tuiles qui complètent la main)
  tiles_seen     1   nombre de copies visibles par tuile / 4
  melds_source   12  tuiles appelées par siège × siège d'origine relatif
                     (gauche/en face/droite)

Deux modes d'alimentation :
  * mode RICHE (V2State + encode_v2) : tous les champs, tous les canaux ;
  * mode OBS (encode_from_obs) : à partir de l'obs 279 existante et de
    round_env._discard_hist (attribut confirmé du dépôt) — fonctionne
    DÈS MAINTENANT ; les groupes nécessitant des attributs du moteur non
    exposés (recency_riichi, riichi_tile, melds_source, furiten_temp)
    valent zéro, avec un avertissement affiché UNE SEULE FOIS par groupe.
    Les branches à ajouter côté moteur sont listées dans LISEZMOI_V2.md.

Le shanten est auto-contenu (standard + chiitoitsu + kokushi, avec
détection d'agari et attentes) : aucune dépendance au moteur.
"""
from __future__ import annotations

import warnings
from collections import OrderedDict
from functools import lru_cache

import numpy as np

try:  # ids des cinqs rouges du dépôt (34, 35, 36 = 5mr/5pr/5sr)
    from mahjong_ai.envs.suphx_features import RED_TYPES  # noqa: F401
except Exception:                                        # hors dépôt (tests)
    RED_TYPES = (34, 35, 36)

N_BASE = 279

# ---------------------------------------------------------------- registre -- #
V2_GROUPS = OrderedDict([
    ('recency_all', 4),
    ('recency_tedashi', 4),
    ('recency_riichi', 4),
    ('pos_window', 80),
    ('riichi_tile', 4),
    ('furiten_temp', 1),
    ('shanten', 7),
    ('waits', 1),
    ('tiles_seen', 1),
    ('melds_source', 12),
])
V2_EXTRA = sum(V2_GROUPS.values())          # 118
V2_IN_CHANNELS = N_BASE + V2_EXTRA          # 397
POS_WINDOW_RANKS = 10                       # défausses mémorisées par siège
RECENCY_RATE = 0.2                          # exp(-0.2 * (T-1-t)), cf Mortal v3/v4

# attributs moteur candidats pour le mode riche (LISEZMOI_V2.md, §Brancher)
_MELD_ATTRS = ('melds', 'calls', 'fuuro', '_melds', 'meld_hist', 'call_hist')
_DORA_ATTRS = ('dora_indicators', 'dora', '_dora', 'dora_ind')
_RIICHI_TURN_ATTRS = ('riichi_turns', 'riichi_declared_turns', '_riichi_hist',
                      'reach_turns')
_FURITEN_ATTRS = ('furiten_temp', '_furiten_temp', 'furiten')

_logger = print
_warned: set[str] = set()


def set_logger(fn) -> None:
    global _logger
    _logger = fn


def _warn_once(group: str, detail: str) -> None:
    if group not in _warned:
        _warned.add(group)
        _logger(f"[v2] groupe '{group}' indisponible ({detail}) -> canaux "
                f"à zéro ; branche moteur à ajouter (LISEZMOI_V2.md)")


def group_slice(name: str) -> slice:
    """Intervalle d'indices de la matrice 397 pour un groupe donné."""
    assert name in V2_GROUPS, name
    start = N_BASE + sum(v for k, v in V2_GROUPS.items() if k != name
                         and list(V2_GROUPS).index(k) < list(V2_GROUPS).index(name))
    return slice(start, start + V2_GROUPS[name])


def _deaka(tile: int) -> int:
    """34/35/36 (cinqs rouges) -> type de base 4/13/22 ; déjà base -> tel quel."""
    if tile in RED_TYPES:
        return {RED_TYPES[0]: 4, RED_TYPES[1]: 13, RED_TYPES[2]: 22}[tile]
    if 0 <= tile < 34:
        return tile
    raise ValueError(f"tuile hors domaine: {tile}")


# ------------------------------------------------------------------ shanten -- #
@lru_cache(maxsize=1 << 20)
def shanten_34(counts: bytes) -> int:
    """Shanten minimal (standard / chiitoitsu / kokushi) pour une main
    de tuiles cachées ; -1 = main gagnante. `counts` : bytes de 34 compteurs."""
    c = np.frombuffer(counts, dtype=np.uint8)
    s_std = _std_shanten([int(x) for x in c])
    s_chi = _chiitoi_shanten(c)
    s_kok = _kokushi_shanten(c)
    return min(s_std, s_chi, s_kok)


def _std_shanten(c: list[int]) -> int:
    """Décomposition standard 4 ensembles + paire, DFS complet."""
    best = 8

    def finalize(melds: int, pairs: int, partials: int) -> int:
        """Formule canonique : 4 emplacements d'ensembles + 1 paire. Les
        paires surnuméraires servent d'éléments partiels (attente de brelan),
        plafonnées aux emplacements restants."""
        sets_left = max(0, 4 - melds)
        extra_pairs = max(0, pairs - 1)
        used_partials = min(partials + extra_pairs, sets_left)
        pair_used = 1 if pairs >= 1 else 0
        return 8 - 2 * melds - used_partials - pair_used

    def rec(i: int, melds: int, pairs: int, partials: int) -> None:
        nonlocal best
        if melds + pairs + partials >= 5:
            v = finalize(melds, pairs, partials)
            if v < best:
                best = v
            return
        while i < 34 and c[i] == 0:
            i += 1
        if i >= 34:
            v = finalize(melds, pairs, partials)
            if v < best:
                best = v
            return
        # Kan (compte comme ensemble pour le shanten)
        if c[i] == 4:
            c[i] -= 4
            rec(i, melds + 1, pairs, partials)
            c[i] += 4
        # Brelan
        if c[i] >= 3:
            c[i] -= 3
            rec(i, melds + 1, pairs, partials)
            c[i] += 3
        # Suite (i, i+1, i+2) — uniquement chiffres
        if i < 27 and i % 9 <= 6 and c[i + 1] > 0 and c[i + 2] > 0:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            rec(i, melds + 1, pairs, partials)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        # Paire
        if c[i] >= 2:
            c[i] -= 2
            rec(i, melds, pairs + 1, partials)
            c[i] += 2
            # Paire comme élément partiel (attente sur brelan)
            c[i] -= 2
            rec(i, melds, pairs, partials + 1)
            c[i] += 2
        # Élément partiel de suite (i, i+1) / (i, i+2)
        if i < 27 and i % 9 <= 7 and c[i + 1] > 0:
            c[i] -= 1; c[i + 1] -= 1
            rec(i, melds, pairs, partials + 1)
            c[i] += 1; c[i + 1] += 1
        if i < 27 and i % 9 <= 5 and c[i + 2] > 0:
            c[i] -= 1; c[i + 2] -= 1
            rec(i, melds, pairs, partials + 1)
            c[i] += 1; c[i + 2] += 1
        # Tuile isolée : on la laisse de côté (ne compte pas)
        rec(i + 1, melds, pairs, partials)

    rec(0, 0, 0, 0)
    return best


def _chiitoi_shanten(c) -> int:
    pairs = int((c >= 2).sum())
    return 6 - pairs


def _kokushi_shanten(c) -> int:
    idx = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    kinds = int(sum(1 for i in idx if c[i] > 0))
    has_pair = any(c[i] >= 2 for i in idx)
    return 13 - kinds - (1 if has_pair else 0)


def _valid_hand(hand: np.ndarray) -> bool:
    return 0 < int(hand.sum()) <= 14        # 13-14 tuiles, jamais plus


def shanten(hand34) -> int:
    c = np.asarray(hand34, dtype=np.int64)
    return shanten_34(c.astype(np.uint8).tobytes())


def waits(hand34) -> np.ndarray:
    """Masque 34 des tuiles d'attente (tirage -> main gagnante)."""
    c = np.asarray(hand34, dtype=np.int64).copy()
    out = np.zeros(34, dtype=np.float32)
    if not _valid_hand(c):
        return out
    for t in range(34):
        if c[t] >= 4:
            continue
        c[t] += 1
        if shanten_34(c.astype(np.uint8).tobytes()) == -1:
            out[t] = 1.0
        c[t] -= 1
    return out


# ------------------------------------------------------------- états d'entrée -- #
class V2State:
    """État public complet pour le mode RICHE.

    rivers[s]      : liste ORDONNÉE (tile_base, tsumogiri) — tile_base ∈ 0..33
    melds[s]       : liste (tuple_de_tuiles_base, source_seat_absolu)
    riichi_turns[s]: tour t de déclaration du riichi (ou None) — le tuile de
                     riichi est rivers[s][t][0]
    riichi_decl[s] : riichi déclaré (bâton posé)
    """
    __slots__ = ('hand', 'rivers', 'melds', 'dora_indicators', 'riichi_turns',
                 'riichi_decl', 'furiten_temp', 'seat', 'score')


def encode_v2(st: V2State) -> np.ndarray:
    """Mode RICHE : (118, 34) float32 complet."""
    out = np.zeros((V2_EXTRA, 34), dtype=np.float32)
    i = 0
    tmax = max((len(r) for r in st.rivers), default=1)

    # recency_all / recency_tedashi / recency_riichi
    for s in range(4):
        for e, (tile, tg) in enumerate(st.rivers[s]):
            w = float(np.exp(-RECENCY_RATE * (tmax - 1 - e)))
            out[i + s, tile] = max(out[i + s, tile], w)
            if not tg:
                out[i + 4 + s, tile] = max(out[i + 4 + s, tile], w)
            if st.riichi_turns[s] is not None and e == st.riichi_turns[s]:
                out[i + 8 + s, tile] = max(out[i + 8 + s, tile], w)
    i += 12

    # pos_window : 10 derniers rangs, du plus ancien au plus récent
    for s in range(4):
        window = st.rivers[s][-POS_WINDOW_RANKS:]
        pad = POS_WINDOW_RANKS - len(window)
        for r, (tile, tg) in enumerate(window):
            row = i + s * (2 * POS_WINDOW_RANKS) + (pad + r) * 2
            out[row, tile] = 1.0
            if tg:
                out[row + 1, tile] = 1.0
    i += 80

    # riichi_tile
    for s in range(4):
        if st.riichi_turns[s] is not None and st.riichi_turns[s] < len(st.rivers[s]):
            out[i + s, st.rivers[s][st.riichi_turns[s]][0]] = 1.0
    i += 4

    # furiten_temp (broadcast)
    if st.furiten_temp:
        out[i, :] = 1.0
    i += 1

    # shanten (broadcast, buckets 0..6)
    if _valid_hand(st.hand):
        sh = int(np.clip(shanten(st.hand), 0, 6))
        out[i + sh, :] = 1.0
    else:
        _warn_once('shanten', f'main invalide ({int(st.hand.sum())} tuiles)'
                   ' -> shanten/waits à zéro')
    i += 7

    # waits
    out[i] = waits(st.hand)
    i += 1

    # tiles_seen
    seen = st.hand.astype(np.float32)
    for s in range(4):
        for tile, _ in st.rivers[s]:
            seen[tile] += 1.0
        for tiles, _src in st.melds[s]:
            for tile in tiles:
                seen[tile] += 1.0
    for d in st.dora_indicators:
        if 0 <= int(d) < 34:         # ignore '?'/tuiles inconnues
            seen[_deaka(d)] += 1.0
    out[i] = np.clip(seen / 4.0, 0.0, 1.0)
    i += 1

    # melds_source : tuiles appelées, groupées par siège d'origine relatif
    for s in range(4):
        for tiles, src in st.melds[s]:
            rel = (src - s) % 4          # 1 = gauche, 2 = en face, 3 = droite
            if rel == 0:                 # kan fermé/augmenté : pas de source
                continue
            row = i + s * 3 + (rel - 1)
            for tile in tiles:
                out[row, tile] = 1.0
    return out


def encode_from_obs(obs279, discard_hist, seat: int, riichi_turns=None,
                    melds=None, dora_indicators=None, furiten_temp=None) -> np.ndarray:
    """Mode OBS : (118, 34) à partir de l'obs 279 existante et de
    round_env._discard_hist (listes ordonnées (tuile, tsumogiri) par siège).

    Main extraite des 4 canaux cumulatifs de l'obs (canal n = au moins n+1
    exemplaires). Les groupes nécessitant des attributs du moteur non
    fournis valent zéro avec avertissement unique : recency_riichi et
    riichi_tile (si riichi_turns=None), melds_source (si melds=None),
    furiten_temp (si furiten_temp=None)."""
    obs = np.asarray(obs279, dtype=np.float32)
    out = np.zeros((V2_EXTRA, 34), dtype=np.float32)
    i = 0

    rivers = []
    for s in range(4):
        hist = discard_hist[s] if discard_hist is not None and s < len(discard_hist) else []
        rivers.append([(_deaka(int(t)), int(bool(tg))) for t, tg in hist])

    # main : compteurs exacts depuis les 4 canaux cumulatifs de l'obs
    # (canal n actif = le joueur possède au moins n+1 exemplaires)
    hand = np.zeros(34, dtype=np.int64)
    for n in range(4):
        hand += (obs[n] > 0.5).astype(np.int64)

    tmax = max((len(r) for r in rivers), default=1)

    # recency_all + recency_tedashi (confirmés) ; riichi si fourni
    for s in range(4):
        for e, (tile, tg) in enumerate(rivers[s]):
            w = float(np.exp(-RECENCY_RATE * (tmax - 1 - e)))
            out[i + s, tile] = max(out[i + s, tile], w)
            if not tg:
                out[i + 4 + s, tile] = max(out[i + 4 + s, tile], w)
        if riichi_turns is None:
            _warn_once('recency_riichi', 'riichi_turns non fourni')
        else:
            rt = riichi_turns[s]
            if rt is not None and 0 <= rt < len(rivers[s]):
                out[i + 8 + s, rivers[s][rt][0]] = 1.0
    i += 12

    # pos_window
    for s in range(4):
        window = rivers[s][-POS_WINDOW_RANKS:]
        pad = POS_WINDOW_RANKS - len(window)
        for r, (tile, tg) in enumerate(window):
            row = i + s * (2 * POS_WINDOW_RANKS) + (pad + r) * 2
            out[row, tile] = 1.0
            if tg:
                out[row + 1, tile] = 1.0
    i += 80

    # riichi_tile
    if riichi_turns is not None:
        for s in range(4):
            rt = riichi_turns[s]
            if rt is not None and 0 <= rt < len(rivers[s]):
                out[i + s, rivers[s][rt][0]] = 1.0
    else:
        _warn_once('riichi_tile', 'riichi_turns non fourni')
    i += 4

    # furiten_temp
    if furiten_temp is not None:
        if furiten_temp:
            out[i, :] = 1.0
    else:
        _warn_once('furiten_temp', 'attribut furiten non fourni')
    i += 1

    # shanten
    if _valid_hand(hand):
        sh = int(np.clip(shanten(hand), 0, 6))
        out[i + sh, :] = 1.0
    else:
        _warn_once('shanten', f'main invalide ({int(hand.sum())} tuiles '
                   'extraite de l\'obs) -> shanten/waits à zéro')
    i += 7

    # waits
    out[i] = waits(hand)
    i += 1

    # tiles_seen : main + rivières (+ dora/melds si fournis)
    seen = hand.astype(np.float32)
    for s in range(4):
        for tile, _ in rivers[s]:
            seen[tile] += 1.0
    if melds is not None:
        for s in range(4):
            for tiles, _src in melds[s]:
                for tile in tiles:
                    seen[tile] += 1.0
    else:
        _warn_once('tiles_seen', 'melds non fournis -> compteurs SANS les '
                   'melds (incomplets mais utilisés)')
    if dora_indicators is not None:
        for d in dora_indicators:
            if 0 <= int(d) < 34:     # ignore '?'/tuiles inconnues
                seen[_deaka(int(d))] += 1.0
    out[i] = np.clip(seen / 4.0, 0.0, 1.0)
    i += 1

    # melds_source
    if melds is not None:
        for s in range(4):
            for tiles, src in melds[s]:
                rel = (int(src) - s) % 4
                if rel == 0:             # kan fermé/augmenté : pas de source
                    continue
                row = i + s * 3 + (rel - 1)
                for tile in tiles:
                    out[row, tile] = 1.0
    else:
        _warn_once('melds_source', 'melds non fournis')
    return out


# -------------------------------------------------------------- capture riche -- #
def _counts_from(x):
    """Compteurs 34 depuis divers formats plausibles de round_env.hands."""
    a = np.asarray(x)
    if a.ndim == 1 and a.shape[0] in (34, 37):
        a = a[:34]
        return np.minimum(a.astype(np.int64), 4)
    if a.ndim == 2 and a.shape[0] in (34, 37):
        return (a[:34] > 0).astype(np.int64).sum(axis=0)
    if a.ndim == 1:  # liste de tuiles
        out = np.zeros(34, dtype=np.int64)
        for t in a:
            out[_deaka(int(t))] += 1
        return out
    raise ValueError(f"format hands non reconnu: {getattr(a, 'shape', a)}")


def capture_v2_state(env, seat: int):
    """Mode RICHE : lit le GameEnv (attributs confirmés + candidats) et
    renvoie (V2State, missing:set). Les noms confirmés du dépôt sont
    round_env.hands et round_env._discard_hist ; les autres sont cherchés
    parmi des candidats documentés — s'ils manquent, ils sont reportés dans
    `missing` (et le groupe correspondant reste à zéro via encode_from_obs)."""
    st = V2State()
    renv = env.round_env
    missing: set[str] = set()

    st.hand = _counts_from(renv.hands[seat])
    hist = getattr(renv, '_discard_hist', None)
    st.rivers = [([(_deaka(int(t)), int(bool(tg))) for t, tg in (hist[s] or [])]
                  if hist is not None else []) for s in range(4)]

    melds_src = next((getattr(renv, a) for a in _MELD_ATTRS
                      if hasattr(renv, a)), None)
    if melds_src is None:
        missing.add('melds')
        st.melds = [[] for _ in range(4)]
    else:
        st.melds = [list(getattr(melds_src, '__getitem__', list)(s) or [])
                    for s in range(4)]

    dora = next((getattr(renv, a) for a in _DORA_ATTRS
                 if hasattr(renv, a)), None)
    if dora is None:
        missing.add('dora')
        st.dora_indicators = []
    else:
        st.dora_indicators = list(dora)

    rt = next((getattr(renv, a) for a in _RIICHI_TURN_ATTRS
               if hasattr(renv, a)), None)
    st.riichi_turns = list(rt) if rt is not None else [None] * 4
    if rt is None:
        missing.add('riichi_turns')

    st.riichi_decl = [rt is not None for rt in st.riichi_turns]
    fu = next((getattr(renv, a) for a in _FURITEN_ATTRS
               if hasattr(renv, a)), None)
    st.furiten_temp = bool(fu[seat]) if fu is not None else False
    if fu is None:
        missing.add('furiten')
    st.seat = seat
    st.score = float(getattr(env, 'game_scores', [0.0] * 4)[seat])
    return st, missing
