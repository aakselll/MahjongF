"""Export/restauration de session de manche, façon Mikiri (session save/restore).

Le moteur est une boucle à générateur (`round_env._gen`) : son état suspendu
n'est ni copiable ni sérialisable — un deepcopy de la session en cours est
impossible. Mikiri contourne le même problème en exportant la session
(« save/restore » : slots KV + défausse de riichi en attente) et en la
restaurant dans un moteur neuf.

Ici, l'équivalent exact d'une manche est reproductible SANS cloner le
générateur, parce que la donne ne dépend que de l'état du RNG à l'ouverture
de la manche et que le contexte de partie est porté par des attributs
simples de GameEnv :

    * rng_state   : round_env.rng.get_state() capturé AVANT le tirage
                    (_deal : shuffle du mur, force_closed, ...) ;
    * game_state  : round_num, honba, dealer_seat, kyoku_count, game_scores,
                    is_enchousen, kyoutaku (le mapping des sièges vaut
                    [(dealer + i) % 4] : déterministe) ;
    * trace       : la liste (action, action_type) appliquées DEPUIS
                    l'ouverture de la manche.

Restauration : un GameEnv neuf (sans GRP), attributs de partie recopiés,
rng réinitialisé à l'état capturé, reset_round() rejoue la MÊME donne ; la
trace est réinjectée pas à pas (sécurisée : on vérifie à chaque pas que le
type d'action attendu correspond), puis on branche à l'indice voulu. Le
moteur qui joue la partie réelle n'est JAMAIS touché : c'est la propriété
« probe without modifying the session » de mikiri.
"""
import numpy as np
import torch

from mahjong_ai.envs.multi_agent import DISCARD, RIICHI, CHOW, PONG, KONG, RON
from mahjong_ai.rl2.policy import masked_logits
from mahjong_ai.training.game_env import GameEnv, PredictorHolder

GAME_KEYS = ('round_num', 'honba', 'dealer_seat', 'kyoku_count',
             'is_enchousen', 'kyoutaku')
_HEAD_MODEL = {RIICHI: 'riichi', CHOW: 'chow', PONG: 'pong', KONG: 'kong'}
MAX_STEPS = 2000            # garde anti-boucle (~560 décisions par partie)


class RoundTrace:
    """Instantané d'une manche : état de partie + RNG + actions appliquées."""

    __slots__ = ('rng_state', 'game_state', 'actions', 'types')

    def __init__(self, rng_state, game_state):
        self.rng_state = rng_state
        self.game_state = dict(game_state)
        self.actions = []           # actions appliquées depuis l'ouverture
        self.types = []             # action_type attendu à chaque pas

    def record(self, action, action_type):
        self.actions.append(int(action))
        self.types.append(int(action_type))

    def __len__(self):
        return len(self.actions)


def snapshot_game(env):
    """État de partie GameEnv -> dict (attributs simples, copiés)."""
    st = {k: getattr(env, k) for k in GAME_KEYS}
    st['game_scores'] = [float(s) for s in env.game_scores]
    return st


def make_fresh_game(trace, compute_lookahead=False):
    """GameEnv neuf restauré dans l'état de la manche d'origine (sans deal).

    Le GRP est volontairement absent (predictor model None) : les replays
    jugent en paiements bruts (raw_round_rewards), indépendants du shaping.
    Appeler ensuite open_round(g) pour obtenir la première requête.
    """
    g = GameEnv(seed=None, predictor_holder=PredictorHolder(),
                game_log_buffer=None, n_rounds=4, game_format='tonpuu',
                compute_lookahead=compute_lookahead)
    for k in GAME_KEYS:
        setattr(g, k, trace.game_state[k])
    g.game_scores = list(trace.game_state['game_scores'])
    g.round_env.rng.set_state(trace.rng_state)
    return g


def replay_to(g, first_req, trace, upto, expected_type=None):
    """Réinjecte la trace jusqu'au pas `upto` (0 = première décision).

    `first_req` : requête renvoyée par g.reset_round(). `upto` peut valoir
    len(trace) (branchement sur la prochaine décision non encore
    journalisée). Retourne la requête en attente, ou None si la
    synchronisation échoue (type d'action différent : la manche ne peut
    plus être reproduite — on abandonne la sonde sans jamais lever).
    """
    req = first_req
    for i in range(upto):
        if req is None or req['action_type'] != trace.types[i]:
            return None
        res = g.step(trace.actions[i])
        if res.get('round_done'):
            return None
        req = res['next_request']
    if req is None:
        return None
    if expected_type is not None and req['action_type'] != expected_type:
        return None
    return req


class ContinuationPolicy:
    """Décide les coups APRÈS le branchement, pour tous les sièges.

    Siège learner : argmax de la policy candidate (comportement de
    déploiement, indépendant de la température). Autres sièges : le MÊME
    réseau adverse que la partie réelle — `opp_net_fn(seat)` (pool PFSP) ou
    `opp_net` / SL. Têtes figées : argmax. ron : toujours oui ; fallback :
    0 (mêmes conventions que le collecteur).
    """

    def __init__(self, policy, heads, device='cpu', opp_net=None,
                 opp_net_fn=None):
        self.policy, self.heads, self.device = policy, heads, device
        self.opp_net = opp_net          # None = SL de départ (policy.ref)
        self.opp_net_fn = opp_net_fn    # siège -> réseau (prioritaire)

    @torch.no_grad()
    def _argmax(self, net, obs, mask):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32),
                            device=self.device).unsqueeze(0)
        m = torch.as_tensor(np.asarray(mask, dtype=np.float32),
                            device=self.device).unsqueeze(0)
        return int(masked_logits(net(x), m, 1.0).argmax(-1).item())

    def act(self, req, learner_seat):
        t = req['action_type']
        if t == RON:
            return 1
        if t == DISCARD:
            if req['seat'] == learner_seat:
                return self._argmax(self.policy.net, req['obs'], req['mask'])
            if self.opp_net_fn is not None:
                net = self.opp_net_fn(req['seat'])
            else:
                net = (self.opp_net if self.opp_net is not None
                       else self.policy.ref)
            return self._argmax(net, req['obs'], req['mask'])
        model = self.heads.get(_HEAD_MODEL.get(t)) if t in _HEAD_MODEL else None
        if model is not None:
            # [RL3-calls] siège learner : tête RL d'appel si elle existe
            # (comportement de déploiement du candidat, argmax sans T) ;
            # sinon (tête non entraînée ou replay du SL) : SL figé.
            h = _HEAD_MODEL.get(t)
            pc = getattr(self.policy, 'calls', None)
            if (req['seat'] == learner_seat and pc is not None
                    and h in pc):
                return self._argmax(pc[h]['net'], req['obs'], req['mask'])
            return self._argmax(model, req['obs'], req['mask'])
        return 0


def run_round(g, first_action, cont, learner_seat):
    """Applique `first_action` puis joue la manche jusqu'au bout avec `cont`.

    Retourne (res_fin_de_manche, None) ou (None, raison) en cas d'échec.
    """
    res = g.step(int(first_action))
    steps = 0
    while not res.get('round_done'):
        req = res.get('next_request')
        if req is None or steps > MAX_STEPS:
            return None, 'boucle'
        res = g.step(cont.act(req, learner_seat))
        steps += 1
    return res, None


def round_score(res, seat):
    """Paiement brut de la manche pour `seat` (unité moteur : /1000)."""
    raw = res.get('raw_round_rewards') or res.get('final_rewards') or {}
    return float(raw.get(seat, 0.0))
