"""Intégration V2 dans la boucle rl2/rl3 — SANS modifier le moteur.

Point d'ancrage réel (confirmé dans le dépôt) : le collector reçoit les
requêtes du GameEnv avec req['obs'] (279, 34) et req['mask'], et accède au
moteur vivant via slot.env.round_env (déjà utilisé par rl3/temporal.py pour
_capture_seq et par rl3/probe.py). augment_req(req, round_env, seat)
remplace req['obs'] par l'obs 397 (279 + 118 canaux V2) AVANT la décision :
policy, stockage de transition et ancre KL voient tous la même obs étendue.

Recette complète (3 points, tous documentés dans LISEZMOI_V2.md §Intégration) :
  1. rl2/collector.py : après le bloc [danger] pré-décision, appeler
     augment_req(req, slot.env.round_env, req['seat']) si le drapeau V2 est
     actif ;
  2. rl3/train.py : construire la policy via V2RLPolicy (poids SL 279
     adaptés 279→397) quand --v2-channels est passé ;
  3. export : le checkpoint garde le format du dépôt (policy 397) —
     sniffer/inférence doivent alors appeler augment_req côté jeu.
"""
from __future__ import annotations

import numpy as np

from mahjong_ai.v2.features import (V2_IN_CHANNELS, encode_from_obs,
                                    capture_v2_state, encode_v2)

_WARNED_SHAPE = False


def augment_req(req: dict, round_env, seat: int,
                riichi_turns=None, melds=None, dora_indicators=None,
                furiten_temp=None) -> np.ndarray:
    """Remplace req['obs'] (279, 34) par (397, 34) — canaux V2 calculés
    depuis l'état public vivant. Renvoie la nouvelle obs (même objet).

    Les champs optionnels, s'ils sont fournis (mode riche, voir
    capture_v2_state), activent les groupes recency_riichi / riichi_tile /
    melds_source / furiten_temp ; sinon ils restent à zéro avec un
    avertissement unique."""
    global _WARNED_SHAPE
    obs = np.asarray(req['obs'])
    if obs.shape[0] != 279:
        if not _WARNED_SHAPE:
            print(f"[v2] obs déjà étendue ({obs.shape[0]} canaux) — augment "
                  f"ignoré (idempotent)", flush=True)
            _WARNED_SHAPE = True
        return obs
    hist = getattr(round_env, '_discard_hist', None)
    extra = encode_from_obs(obs, hist, seat, riichi_turns=riichi_turns,
                            melds=melds, dora_indicators=dora_indicators,
                            furiten_temp=furiten_temp)
    new_obs = np.concatenate([obs.astype(np.float32), extra], axis=0)
    req['obs'] = new_obs
    return new_obs


# --------------------------------------------------- pont vers le FTT --------- #
def record_round_fields(rec, st, seat: int) -> None:
    """Alimente un FieldRecorder (mahjong_ai.v2.ftt) depuis un V2State capturé
    à un pas de décision : les NOUVEAUX événements publics depuis l'appel
    précédent sont ajoutés comme slots du pas courant. À appeler à CHAQUE
    décision, après capture_v2_state.

    Conventions de champs :
      F_HAND   : un slot par tuile de la main (E_TSUMO, tuile) — la main
                 complète est ré-affichée chaque pas (simple et stable ; la
                 fenêtre temporelle donne les deltas) ;
      rivières : un slot par défausse NOUVELLE depuis le dernier appel
                 (E_DAHI, tuile, aka, tsumogiri) — l'ordre est porté par la
                 séquence de pas et la fenêtre RoPE ;
      melds    : un slot par meld nouveau (E_CHI/E_PON/E_KAN, tuile) ;
      dora     : indicateur révélé (E_DORA) ;
      méta     : bucket de score du siège (E_SCORE) + vent/ronde (E_WIND)."""
    from mahjong_ai.v2 import ftt as F

    rec.begin_step()
    # main complète (slots = tuiles présentes, avec multiplicité ≤ 2)
    for t in range(34):
        for _ in range(min(int(st.hand[t]), 2)):
            rec.add(F.F_HAND, F.E_TSUMO, t)
    # rivières : seulement les défausses postérieures à la dernière vue ;
    # champ = rivière soi ou rivière de l'adversaire relatif (1/2/3)
    last = getattr(rec, '_seen', [0, 0, 0, 0])
    for s in range(4):
        field = F.F_RSELF if s == seat else F.F_RP1 + ((s - seat) % 4 - 1)
        for e, (tile, tg) in enumerate(st.rivers[s]):
            if e >= last[s]:
                is_r = (st.riichi_turns[s] is not None
                        and e == st.riichi_turns[s])
                rec.add(field, F.E_DAHI, tile, aka=False,
                        flag=bool(tg) or is_r)
        rec_seen = getattr(rec, '_seen', None)
        if rec_seen is not None:
            rec_seen[s] = len(st.rivers[s])
    if not hasattr(rec, '_seen'):
        rec._seen = [len(st.rivers[s]) for s in range(4)]
    # melds nouveaux (hors dépôt : placeholder — brancher l'attribut melds)
    # dora
    prev_d = getattr(rec, '_dora_n', 0)
    for d in st.dora_indicators[prev_d:]:
        rec.add(F.F_DORA, F.E_DORA, int(d) % 34)
    rec._dora_n = len(st.dora_indicators)
    # méta : bucket de score (0..11) du siège + honba/kyoutaku via flag
    sc = float(getattr(st, 'score', 0.0))
    bkt = int(np.clip(sc / 30000.0 * 11, 0, 11))
    rec.add(F.F_META, F.E_SCORE, bkt)
    rec.end_step()
