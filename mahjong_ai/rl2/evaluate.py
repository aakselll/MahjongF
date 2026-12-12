"""Évaluation APPARIÉE contre le SL de départ.

Le moteur n'utilise son RNG que pour la donne (mélange du mur) : à graine et
siège égaux, le candidat et le SL jouent EXACTEMENT les mêmes donnes (dans le
même ordre) contre les mêmes adversaires SL déterministes. La différence de
rang partie par partie annule l'essentiel de la chance : c'est un test
contrôlé, pas deux moyennes bruitées comparées à l'œil. Tant que le candidat
est proche du SL, une grande part des parties est IDENTIQUE (différence
exactement 0), ce qui réduit encore la variance.

delta_rank > 0  <=>  le candidat finit mieux que le SL (rang moyen plus bas).
"""
import numpy as np

from mahjong_ai.training.game_env import RANK_REWARDS


def _ranks(eps):
    return np.array([e['final_rank'][e['learners'][0]] for e in eps],
                    dtype=np.float64)


def paired_eval(collector, n_games, seed_base, cache=None, oracle_gamma=0.0,
                dealin_mask=False):
    """Candidat (policy) vs SL (ref) sur les mêmes graines/sièges.

    cache : dict facultatif {(seed, seat): rang SL} pour ne pas rejouer la
    référence si on réutilise des graines.
    oracle_gamma : oracle donné au candidat; la référence SL reste sans oracle.
    dealin_mask : [v5 EVAL-MASK] la candidate ne peut pas défausser une
    tuile de deal-in exacte (labels priv) quand une tuile sûre légale
    existe ; la référence SL n'est jamais masquée.
    """
    oracle_gamma = float(oracle_gamma)
    if not 0.0 <= oracle_gamma <= 1.0:
        raise ValueError(
            f'oracle_gamma must be in [0, 1], got {oracle_gamma}')
    set_eval_gamma = getattr(collector, 'set_eval_oracle_gamma', None)
    if set_eval_gamma is None and oracle_gamma != 0.0:
        raise ValueError(
            'collector does not support oracle-enabled evaluation')

    n = (n_games // 4) * 4 or 4
    seeds = [seed_base + i // 4 for i in range(n)]       # 4 sièges / graine
    seats = [i % 4 for i in range(n)]
    if set_eval_gamma is not None:
        set_eval_gamma(oracle_gamma)
    try:
        cand = collector.play(n, mode='eval', learner_net='policy',
                              seeds=seeds, seats=seats,
                              dealin_mask=dealin_mask)
    finally:
        if set_eval_gamma is not None:
            set_eval_gamma(0.0)
    keys = list(zip(seeds, seats))
    if cache is not None and all(k in cache for k in keys):
        cached = [cache[k] for k in keys]
        if all(isinstance(c, tuple) for c in cached):
            # [v5c] entrée (rang, scores) : identiques reste calculable même
            # quand le SL est servi du cache (avant : identical=None -> crash
            # du format :.3f dans train.py au 2e appel).
            base_rank = np.array([float(c[0]) for c in cached])
            base_scores = [c[1] for c in cached]
        else:                                  # entrée héritée (rang seul)
            base_rank = np.array([float(c) for c in cached])
            base_scores = None
    else:
        base = collector.play(n, mode='eval', learner_net='ref',
                              seeds=seeds, seats=seats)
        base_rank = _ranks(base)
        base_scores = [b['final_scores'] for b in base]
        if cache is not None:
            for k, r, s in zip(keys, base_rank, base_scores):
                cache[k] = (float(r), s)
    cand_rank = _ranks(cand)
    diff = base_rank - cand_rank                      # > 0 : mieux que le SL
    pts = np.array([RANK_REWARDS[int(b)] - RANK_REWARDS[int(c)]
                    for b, c in zip(base_rank, cand_rank)])
    ident = None
    if (base_scores is not None
            and all(s is not None for s in base_scores)):
        ident = float(np.mean([bs == c['final_scores']
                               for bs, c in zip(base_scores, cand)]))
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float('inf')
    return {'n': n, 'rank_cand': float(cand_rank.mean()),
            'rank_sl': float(base_rank.mean()),
            'delta_rank': float(diff.mean()), 'se': se,
            'delta_pts': float(-pts.mean()), 'identical': ident}
