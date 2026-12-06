"""Signaux PRIVILÉGIÉS du simulateur (information cachée à l'agent).

Le simulateur connaît ce que la policy ne voit jamais : mains des adversaires,
leurs attentes, leur état tenpai. Ces signaux servent à deux choses, toutes
deux SANS BIAIS (cf. RL3.md) :

  1. des TARGETS auxiliaires denses et sans bruit de chance (auxiliary.py) :
     la représentation apprend à inférer l'état caché sans passer par un
     retour de partie de variance ~7 ;
  2. des FEATURES de baseline (advantage.py). Elles sont des fonctions de
     l'état (caché inclus) AU MOMENT de la décision, jamais de l'action
     choisie : b(h_t, i_t) avec i_t un signal privilégié est un baseline
     non biaisé (Baisero & Amato 2022 ; Lambrechts et al. 2025).

Tout est calculé AVANT que l'action soit appliquée.
"""
import numpy as np

from mahjong_ai.envs.tiles import shanten_of

N_TILES = 34
PRIV_DIM = 8


def extract(renv, seat, mask=None):
    """État caché du point de vue du siège `seat` (avant son action).

    renv : MultiAgentMahjongEnv (GameEnv.round_env) ; mask : masque des
    défausses légales (34,) ou None.
    Retourne (priv (PRIV_DIM,) float32, aux dict de labels uint8) :
        aux['oh'] (3, 34) mains concélées des 3 adversaires (ordre _others)
        aux['wt'] (34,)   tuiles attendues par un adversaire tenpai non
                          furiten (= _danger_labels : mêmes critères)
        aux['tp'] (3,)    adversaire tenpai (furiten inclus)
    """
    opps = renv._others(seat)
    oh = np.zeros((3, N_TILES), np.uint8)
    wt = np.zeros(N_TILES, np.uint8)
    tp = np.zeros(3, np.uint8)
    sh = np.full(3, 6.0, np.float32)
    n_dama = 0
    for i, o in enumerate(opps):
        oh[i] = np.clip(renv.hands[o], 0, 4)
        base = renv._shanten_counts(o)
        if int(base.sum()) != 13:
            continue
        s = shanten_of(base.tolist())
        sh[i] = float(min(max(s, 0), 6))
        if s != 0:
            continue
        tp[i] = 1
        if not renv.riichi[o]:
            n_dama += 1                     # tenpai SANS riichi : invisible
        if renv._is_furiten(o):
            continue
        for t in range(N_TILES):
            if base[t] >= 4:
                continue
            trial = base.copy()
            trial[t] += 1
            if shanten_of(trial.tolist()) == -1:
                wt[t] = 1
    hand = np.asarray(renv.hands[seat])
    legal = (np.asarray(mask, dtype=np.float32) > 0.5) if mask is not None \
        else (hand > 0)
    n_leg = int(legal.sum())
    dang = (wt[legal] > 0) if n_leg else np.zeros(0, bool)
    priv = np.array([
        tp.sum() / 3.0,                                   # nb d'adversaires tenpai
        sh.min() / 6.0,                                   # adversaire le plus avancé
        sh.mean() / 6.0,
        wt.sum() / float(N_TILES),                        # nb de tuiles attendues
        ((hand > 0) & (wt > 0)).sum() / 14.0,             # types dangereux en main
        float(dang.mean()) if n_leg else 0.0,             # part de défausses dangereuses
        float(n_leg > 0 and (~dang).any()),               # existe-t-il une défausse sûre
        n_dama / 3.0,                                     # tenpai cachés (dama)
    ], dtype=np.float32)
    return priv, {'oh': oh, 'wt': wt, 'tp': tp}
