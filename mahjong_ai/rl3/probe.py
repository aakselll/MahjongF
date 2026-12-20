"""Sonde contrefactuelle façon Mikiri : --analyze --top-k + probe sans mutation.

Mikiri sait, pour l'état courant d'une session, classer les options (top-k)
avec leur valeur, et « tester une hypothèse sans modifier la session ». La
sonde transpose ces deux propriétés à l'apprentissage : pour une décision de
défausse du learner,

    1. candidats = action jouée + top-k légal selon la policy (même esprit que
       l'option --top-k de mikiri) ;
    2. chaque candidat est rejoué JUSQU'À LA FIN DE LA MANCHE dans un moteur
       restauré (rl3.session) : même donne exacte, suite jouée en argmax par
       la policy candidate côté learner et par les mêmes adversaires que la
       partie réelle. La partie réelle continue sans jamais être touchée ;
    3. chaque candidat reçoit le PAIEMENT BRUT de la manche (unité moteur,
       /1000) — la valeur « par option » de mikiri, mais mesurée par le
       simulateur du dépôt.

Ce que ça donne (et ce que ça ne donne pas) :

* `ev_gap` = moyenne sur les décisions sondées de (meilleur candidat -
  candidat joué), en unités moteur : la valeur laissée sur la table PAR
  DÉCISION sur la même donne. C'est la métrique qui n'est pas noyée dans le
  bruit (contrairement à delta_rank ± 0.04 : le bruit de chance est
  rigoureusement le même entre candidats — seules les actions diffèrent).
* `top1_match` = part des décisions où le meilleur candidat au sens du
  simulateur est aussi le top-1 de la policy.
* `topk_mean` = moyenne des paiements sur le top-k DÉTERMINISTE de la policy
  (sans l'action jouée ajoutée) : fonction de l'état et de la policy, jamais
  de l'action ÉCHANTILLONNÉE -> utilisable comme feature de baseline sans
  biais (même argument que les features danger [T2]).

Coût : un replay = ~le reste d'une manche (~30-100 décisions, quelques
forwards chacun) PAR CANDIDAT. Déclencher sur une fraction --probe-frac des
défauusses learner (0.01-0.02 ≈ +50-100 % de temps de collecte).
"""
import numpy as np
import torch

from mahjong_ai.envs.multi_agent import DISCARD
from mahjong_ai.rl2.policy import masked_logits
from mahjong_ai.rl3.session import (
    make_fresh_game, replay_to, run_round, round_score, ContinuationPolicy)

PROBE_FEAT_DIM = 4       # [topk_mean, n_legal, topk_best, k_norm]


class Prober:
    """Sonde top-k sur une trace de manche restaurée (session intacte)."""

    def __init__(self, policy, heads, device='cpu', topk=4,
                 continuation='policy', opp_net=None):
        self.policy, self.heads, self.device = policy, heads, device
        self.topk = int(topk)
        self.cont = ContinuationPolicy(policy, heads, device=device,
                                       opp_net=opp_net)
        # cont.opp_net_fn est posé par le collecteur avant chaque sonde
        # (resolver siège -> réseau adverse du pool de la partie réelle).

    @torch.no_grad()
    def candidates(self, obs, mask, chosen):
        """Action jouée + top-k légal de la policy (ordre de préférence)."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32),
                            device=self.device).unsqueeze(0)
        m = torch.as_tensor(np.asarray(mask, dtype=np.float32),
                            device=self.device).unsqueeze(0)
        lg = masked_logits(self.policy.net(x), m,
                           self.policy.temperature)[0]
        order = lg.argsort(descending=True).tolist()
        legal = [a for a in order if int(mask[a]) > 0.5]
        top = legal[:self.topk]
        chosen = int(chosen)
        if chosen not in top:
            top = top + [chosen]
        return top, legal

    def probe(self, trace, upto, chosen, seat, obs, mask):
        """Rejoue chaque candidat depuis le pas `upto` de la trace.

        trace      : RoundTrace de la manche EN COURS (au moins `upto` pas)
        chosen     : action effectivement jouée à cette décision
        seat       : siège réel du learner (paiement brut suivi pour lui)
        obs, mask  : observation/masque de la décision (pour le top-k)
        Retourne (résultat dict, None) ou (None, raison).
        """
        if upto > len(trace):
            return None, 'trace'
        mask_a = np.asarray(mask, dtype=np.float32)
        if not (0 <= int(chosen) < 34) or int(mask_a[int(chosen)]) <= 0.5:
            return None, 'illegal'
        cands, legal = self.candidates(obs, mask, chosen)
        returns = {}
        for a in cands:
            g = make_fresh_game(trace)
            first = g.reset_round()
            req = replay_to(g, first, trace, upto, expected_type=DISCARD)
            if req is None:
                return None, 'sync'
            res, err = run_round(g, a, self.cont, seat)
            if res is None:
                return None, err
            returns[a] = round_score(res, seat)
        if chosen not in returns:
            return None, 'candidat'
        # métriques (candidats = top-k + action jouée)
        best_a = max(returns, key=returns.get)
        chosen_ret = returns[chosen]
        gap = float(max(returns.values()) - chosen_ret)
        # top-1 de la policy = premier légal par ordre de préférence
        pol_top1 = legal[0] if legal else chosen
        top1_match = bool(best_a == pol_top1)
        # feature de baseline : top-k DÉTERMINISTE seulement (sans l'action
        # jouée ajoutée) -> fonction de l'état, jamais de l'action échantill.
        k = min(self.topk, len(legal))
        topk_mean = float(np.mean([returns[a] for a in legal[:k]])) \
            if k else float(chosen_ret)
        topk_best = float(max(returns[a] for a in legal[:k])) if k \
            else float(chosen_ret)
        return {
            'returns': {int(a): float(v) for a, v in returns.items()},
            'chosen': int(chosen), 'best': int(best_a),
            'gap': gap, 'top1_match': top1_match,
            'topk_mean': topk_mean, 'n_legal': int(len(legal)),
            'k': int(k), 'topk_best': topk_best,
        }, None


def probe_features(probe):
    """(PROBE_FEAT_DIM,) pour la ridge : [topk_mean, n_legal, topk_best,
    k] — fonctions de l'état et de la policy, jamais de l'action jouée."""
    if not probe or probe.get('err'):
        return np.zeros(PROBE_FEAT_DIM, np.float32)
    return np.array([probe['topk_mean'], probe['n_legal'] / 34.0,
                     probe['topk_best'], probe['k'] / 34.0],
                    dtype=np.float32)
