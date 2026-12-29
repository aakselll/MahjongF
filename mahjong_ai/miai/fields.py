"""Grilles de tokens par siège (FieldRecorder) — le pont moteur/mjai -> FTT.

Chaque décision d'un siège = un PAS de la grille (T, K, S) : le recorder
ré-affiche la main complète du siège (champ MAIN) et n'empile que les
ÉVÉNEMENTS PUBLICS NOUVEAUX depuis sa décision précédente (rivières,
melds, dora, riichi) — la fenêtre RoPE porte l'ordre, le champ méta porte
le contexte de partie (scores des 4 sièges, vent/ronde, honba/kyoutaku).

Deux alimentations, mêmes conventions de tokens :

  * ROLLOUT : read_engine_state(round_env, seat) lit le GameEnv vivant
    (attributs confirmés du dépôt : round_env.hands, round_env._discard_hist ;
    melds/dora/riichi cherchés parmi les candidats documentés — s'ils
    manquent, le groupe reste silencieux, sans crash) ;
  * SL PRETRAIN : le walker de mahjong_ai.miai.sl_pretrain rejoue les logs
    mjai via sl.mjai_parser.GameState (hand/rivers/melds/dora/riichi_turn
    exacts) et appelle observe_and_record au même endroit que
    events_to_samples produit ses échantillons.

Fragments = manches : un SeatRecorder couvre UNE manche d'UN siège —
frontière d'épisode exacte (jamais d'attention à travers une nouvelle
donne), cf. papier FTT §entraînement.
"""
from __future__ import annotations

import numpy as np

from mahjong_ai.v2 import ftt as F
from mahjong_ai.v2.features import (_counts_from, _deaka)

_META_MAX_SLOTS = 8            # 4 scores + wind + honba/kyoutaku + marge
_SLOTS = 32                    # S max de la grille (main 14 + deltas)

# types de melds -> événement FTT (ftt.py : E_CHI, E_PON, E_KAN)
_MELD_EVENT = {'chi': F.E_CHI, 'pon': F.E_PON,
               'kan_open': F.E_KAN, 'daiminkan': F.E_KAN,
               'kakan': F.E_KAN, 'shouminkan': F.E_KAN,
               'kan_closed': F.E_KAN, 'ankan': F.E_KAN}


def _score_bucket(score: float) -> int:
    return int(np.clip(score / 30000.0 * 11, 0, 11))


def _norm_melds(raw, seen_hint: int = 0) -> list[tuple[str, list[int], int]]:
    """Normalise les melds d'un siège -> [(type, tuiles_base, src_seat)].

    Formats acceptés : dict mjai {type, tiles, src} ; tuple (tiles, src) ;
    objet à attributs .type/.tiles/.src. `type` inféré si absent
    (3 tuiles = pon si identiques sinon chi ; 4 = kan)."""
    out = []
    for m in raw or []:
        if isinstance(m, dict):
            tiles = [int(_deaka(t)) for t in m.get('tiles', []) if 0 <= int(t) < 34]
            src = m.get('src', m.get('source', 0))
            mtype = m.get('type')
        elif isinstance(m, (tuple, list)):
            tiles = [int(_deaka(t)) for t in m[0]]
            src = m[1] if len(m) > 1 else 0
            mtype = None
        else:
            tiles = [int(_deaka(t)) for t in getattr(m, 'tiles', [])]
            src = getattr(m, 'src', 0)
            mtype = getattr(m, 'type', None)
        if not tiles:
            continue
        if mtype not in _MELD_EVENT:
            mtype = ('kan_open' if len(tiles) >= 4
                     else ('pon' if len(set(tiles)) == 1 else 'chi'))
        out.append((mtype, tiles, int(src) % 4))
    return out


class SeatRecorder:
    """Grille de tokens d'UN siège pour UNE manche + suivi des deltas."""

    def __init__(self, seat: int):
        self.seat = int(seat)
        self.rec = F.FieldRecorder()
        self.rivers_seen = [0, 0, 0, 0]
        self.melds_seen = [0, 0, 0, 0]
        self.dora_seen = 0
        self.riichi_seen = [False] * 4
        self._n_steps = 0

    # ------------------------------------------------------------------ #
    def observe_and_record(self, *, hand, rivers, melds, dora_indicators,
                           riichi_turns, scores, round_idx, honba,
                           kyoutaku) -> None:
        """Ajoute UN pas de grille depuis l'état public courant.

        hand            : compteurs 34 du siège (numpy/liste)
        rivers          : 4 listes ordonnées (tile_base, tsumogiri)
        melds           : 4 listes brutes (formats _norm_melds)
        dora_indicators : liste de tuiles indicatrices
        riichi_turns    : 4 × (tour de déclaration | None)
        scores          : 4 scores (points)
        round_idx       : index de ronde 0..7 (E1..S4)
        honba, kyoutaku : compteurs
        """
        rec = self.rec
        rec.begin_step()
        seat = self.seat

        # --- main complète (slots = tuiles présentes, multiplicité <= 2) ---
        counts = np.asarray(hand, dtype=np.int64)
        for t in range(34):
            for _ in range(min(int(counts[t]), 2)):
                rec.add(F.F_HAND, F.E_TSUMO, t)

        # --- rivières : deltas depuis la dernière décision du siège ---
        for s in range(4):
            field = (F.F_RSELF if s == seat
                     else F.F_RP1 + ((s - seat) % 4 - 1))
            riv = rivers[s] if s < len(rivers) else []
            rt = riichi_turns[s] if (riichi_turns and s < len(riichi_turns)
                                     and riichi_turns[s] is not None) else None
            for e in range(self.rivers_seen[s], len(riv)):
                tile, tg = riv[e]
                is_riichi_tile = (rt is not None and e == int(rt))
                rec.add(field, F.E_DAHI, int(tile) % 34,
                        flag=bool(tg) or is_riichi_tile)
                if is_riichi_tile and not self.riichi_seen[s]:
                    rec.add(field, F.E_RIICHI, int(tile) % 34)
                    self.riichi_seen[s] = True
            self.rivers_seen[s] = len(riv)

        # --- melds : deltas ---
        for s in range(4):
            field = (F.F_MSELF if s == seat
                     else F.F_MP1 + ((s - seat) % 4 - 1))
            melds_s = _norm_melds(melds[s] if s < len(melds) else None)
            for mtype, tiles, src in melds_s[self.melds_seen[s]:]:
                ev = _MELD_EVENT.get(mtype, F.E_KAN)
                # tuile appelée = première ; les suivantes sont implicites
                rec.add(field, ev, int(tiles[0]) % 34,
                        flag=0 if src == s else 1)
            self.melds_seen[s] = len(melds_s)

        # --- dora : deltas ---
        dora = list(dora_indicators or [])
        for d in dora[self.dora_seen:]:
            if 0 <= int(d) < 34:
                rec.add(F.F_DORA, F.E_DORA, int(d))
        self.dora_seen = len(dora)

        # --- méta : scores des 4 sièges (flag = siège relatif) ---
        for s in range(4):
            sc = float(scores[s]) if s < len(scores) else 0.0
            rec.add(F.F_META, F.E_SCORE, _score_bucket(sc),
                    flag=(s - seat) % 4)
        rec.add(F.F_META, F.E_WIND, int(round_idx) % 34)
        rec.add(F.F_META, F.E_HONBA, min(int(honba), 3),
                flag=min(int(kyoutaku), 3))
        rec.end_step()
        self._n_steps += 1

    # ------------------------------------------------------------------ #
    def grid(self):
        """(tokens int32 (T,K,S), slot_mask float32 (T,K,S)) numpy paddé."""
        tk, mk = self.rec.grid()
        T, K, S = tk.shape
        tokens = np.full((T, K, _SLOTS), F.TOK_NONE, np.int32)
        mask = np.zeros((T, K, _SLOTS), np.float32)
        s_cp = min(S, _SLOTS)
        tokens[:, :, :s_cp] = tk[:, :, :s_cp]
        mask[:, :, :s_cp] = mk[:, :, :s_cp]
        return tokens, mask

    @property
    def n_steps(self) -> int:
        return self._n_steps

    def last_step(self):
        """(tokens (K,S) int32, slot_mask (K,S) float32) du dernier pas
        enregistré — alimentation pas à pas du FTT en rollout."""
        K = F.K_FIELDS
        row = self.rec.rows[-1] if self.rec.rows else None
        tokens = np.full((K, _SLOTS), F.TOK_NONE, np.int32)
        mask = np.zeros((K, _SLOTS), np.float32)
        if row is None:
            return tokens, mask
        S = max(1, max((len(sl) for sl in row), default=1))
        for k, sl in enumerate(row):
            for j, id_ in enumerate(sl[:_SLOTS]):
                tokens[k, j] = id_
                mask[k, j] = 1.0
        return tokens, mask


# ------------------------------------------------------------- moteur vivant -- #
_MELD_ATTRS = ('melds', 'calls', 'fuuro', '_melds', 'meld_hist', 'call_hist')
_DORA_ATTRS = ('dora_indicators', 'dora', '_dora', 'dora_ind')
_RIICHI_ATTRS = ('riichi_turns', 'riichi_declared_turns', '_riichi_hist',
                 'reach_turns')


def read_engine_state(round_env, seat: int) -> dict:
    """État public depuis le GameEnv vivant (attributs confirmés +
    candidats) — même contrat que v2.features.capture_v2_state.

    Renvoie un dict compatible observe_and_record ; les groupes sans
    attribut disponible tombent sur des valeurs neutres (jamais de crash):
    melds=[], riichi_turns=[None]*4 (pas de marqueur E_RIICHI), scores=4×0."""
    renv = round_env
    st: dict = {}

    hand = _counts_from(renv.hands[seat]) if hasattr(renv, 'hands') else \
        np.zeros(34, np.int64)
    st['hand'] = hand

    hist = getattr(renv, '_discard_hist', None)
    st['rivers'] = [([(_deaka(int(t)), int(bool(tg)))
                      for t, tg in (hist[s] or [])] if hist is not None
                     else []) for s in range(4)]

    melds_src = next((getattr(renv, a) for a in _MELD_ATTRS
                      if hasattr(renv, a)), None)
    st['melds'] = [list(melds_src[s] or []) if melds_src is not None
                   and s < len(melds_src) else [] for s in range(4)]

    dora = next((getattr(renv, a) for a in _DORA_ATTRS
                 if hasattr(renv, a)), None)
    st['dora_indicators'] = list(dora) if dora is not None else []

    rt = next((getattr(renv, a) for a in _RIICHI_ATTRS
               if hasattr(renv, a)), None)
    st['riichi_turns'] = (list(rt)[:4] if rt is not None
                          and len(rt) >= 4 else [None] * 4)

    scores = getattr(renv, 'scores', None)
    if scores is None:
        ctx = getattr(renv, 'game_context', None) or {}
        scores = ctx.get('scores', None)
    st['scores'] = [float(x) for x in scores] if scores is not None \
        else [0.0] * 4
    st['round_idx'] = int(getattr(renv, 'round_idx', 0) or 0)
    st['honba'] = int(getattr(renv, 'honba', 0) or 0)
    st['kyoutaku'] = int(getattr(renv, 'riichi_deposits', 0) or 0)
    return st


__all__ = ["SeatRecorder", "read_engine_state", "_norm_melds",
           "_score_bucket", "_SLOTS", "_META_MAX_SLOTS"]
