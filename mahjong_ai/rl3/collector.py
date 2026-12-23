"""Collecteur RL3 : trace de manche, sonde top-k, séquences, bonus placement.

Sous-classe de rl2.collector.Collector (même modèle que rl2_oracle).
Trois mécanismes, tous DÉSACTIVÉS PAR DÉFAUT et tous branchés par un proxy
qui n'intercepte QUE env.step(action) — la boucle de collecte de rl2 est
réutilisée telle quelle :

    * trace de manche : à chaque ouverture de manche, l'état du RNG (avant
      tirage) et l'état de partie sont instantanés (rl3.session) ; chaque
      action appliquée est journalisée -> une manche est rejouable à
      l'identique dans un moteur neuf ;
    * sonde top-k (Prober) : avant d'appliquer une défausse learner tirée au
      sort (--probe-frac), rejouer les candidats jusqu'à la fin de manche
      dans des moteurs restaurés ; la partie réelle n'est jamais touchée ;
    * séquences d'événements : la fenêtre des dernières défausses par siège
      est capturée AVANT chaque décision learner (--seq) et transportée dans
      la transition (tr['seq']) ;
    * bonus de placement (BotScoring) : ajouté au reward terminal.

En défaut (place='none', probe_frac=0, seq off) le collecteur produit des
épisodes BIT À BIT identiques à rl2 (aucun appel supplémentaire).
"""
import numpy as np

from mahjong_ai.envs.multi_agent import DISCARD, PONG, CHOW, KONG, RIICHI, RON
from mahjong_ai.rl2.collector import (
    Collector, _Slot, load_heads, load_grp, load_discard_net,
    load_danger_head, payoff_summary)
from mahjong_ai.training.game_env import RANK_REWARDS
from mahjong_ai.rl3.placement import BotScoring
from mahjong_ai.rl3.probe import Prober
from mahjong_ai.rl3.session import RoundTrace, snapshot_game
from mahjong_ai.rl3.temporal import capture_seq


class R3Slot(_Slot):
    """_Slot + instantané de manche (RNG à l'ouverture + état de partie)."""

    def start(self, game_id, seed, learners):
        self.trace = None
        self._probe_used_round = -1
        super().start(game_id, seed, learners)

    def _open_round(self):
        # capturer AVANT super()._open_round() : le tirage (_deal) consomme
        # le RNG ; l'état capturé doit être celui d'avant la donne.
        self.trace = RoundTrace(self.env.round_env.rng.get_state(),
                                snapshot_game(self.env))
        super()._open_round()


class _GameProxy:
    """Intercepte uniquement step(action) ; tout le reste délègue.

    Ordre à chaque pas learner (collecte) :
      1. capture de la séquence d'événements AVANT l'action (état réel) ;
      2. sonde top-k AVANT l'action (moteurs restaurés, session intacte) ;
      3. journalisation de l'action dans la trace de manche ;
      4. step réel.
    """

    def __init__(self, real, slot, collector):
        object.__setattr__(self, '_real', real)
        object.__setattr__(self, '_slot', slot)
        object.__setattr__(self, '_col', collector)

    @property
    def round_env(self):
        return self._real.round_env

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_real'), name)

    def step(self, action):
        slot, col, real = (object.__getattribute__(self, '_slot'),
                           object.__getattribute__(self, '_col'),
                           object.__getattribute__(self, '_real'))
        a = int(action)
        req = slot.req
        collect = bool(slot.is_train and req is not None)
        if collect and req['action_type'] == DISCARD \
                and req['seat'] in slot.learners:
            if col.collect_seq and slot.trans:
                slot.trans[-1]['seq'] = capture_seq(real.round_env)
            if col.prober is not None and slot.trace is not None \
                    and col._probe_trigger(slot):
                col._run_probe(slot, req, a, len(slot.trace))
        if collect and slot.trace is not None:
            slot.trace.record(a, req['action_type'])
        return real.step(a)


class R3Collector(Collector):
    """Collector rl2 + trace/sonde/séquences/bonus de placement."""

    def __init__(self, policy, heads, grp=None, n_envs=8, seed=0,
                 reward_mode='grp', device='cpu', place=None, prober=None,
                 probe_frac=0.0, seq_mode=False, call_policy=False):
        super().__init__(policy, heads, grp=grp, n_envs=n_envs, seed=seed,
                         reward_mode=reward_mode, device=device,
                         call_policy=call_policy)
        self.place = place if place is not None else BotScoring('none')
        self.prober = prober
        self.probe_frac = float(probe_frac)
        self.probe_rng = np.random.RandomState(seed + 91981)
        self.collect_seq = bool(seq_mode)
        self.probe_stats = {'n': 0, 'err': 0, 'skip': 0}
        # réarmer les slots : classe étendue + proxy d'interception
        for slot in self.slots:
            slot.__class__ = R3Slot
            slot.trace = None
            slot._probe_used_round = -1
            slot.env = _GameProxy(slot.env, slot, self)

    # ------------------------------------------------------------------ #
    def _probe_trigger(self, slot):
        """Tire au sort une décision à sonder (au plus une par manche)."""
        if self.probe_frac <= 0 or self.prober is None:
            return False
        if getattr(slot, '_probe_used_round', -1) == slot.round_idx:
            return False
        if self.probe_rng.random_sample() >= self.probe_frac:
            return False
        slot._probe_used_round = slot.round_idx
        return True

    def _opp_for(self, slot):
        """resolver siège réel -> réseau adverse du pool (ou SL/opp_net)."""
        pool = self.opp_pool

        def resolve(seat):
            idx = slot.opp_idx.get(seat)
            if idx is not None and idx < len(pool):
                return pool[idx]
            return (self.opp_net if self.opp_net is not None
                    else self.policy.ref)
        return resolve

    def _run_probe(self, slot, req, action, upto):
        self.prober.cont.opp_net_fn = self._opp_for(slot)
        res, err = self.prober.probe(slot.trace, upto, action,
                                     req['seat'], req['obs'], req['mask'])
        rec = res if res is not None else {'err': 1, 'reason': err}
        if res is not None:
            self.probe_stats['n'] += 1
        else:
            self.probe_stats['err'] += 1
        if slot.trans:
            slot.trans[-1]['probe'] = rec

    # ------------------------------------------------------------------ #
    def _after_step(self, slot, res):
        """Copie de rl2.collector._after_step avec [RL3-mikiri] : le reward
        terminal reçoit le bonus de placement (BotScoring)."""
        if not res['round_done']:
            slot.req = res['next_request']
            return False
        out = res.get('outcome', 'unknown')
        key = ('tsumo' if out == 'tsumo' else
               'ron' if out in ('ron', 'multi_ron') else
               'exhaustive' if out == 'exhaustive' else
               'abortive' if str(out).startswith('abortive') else None)
        if key:
            slot.outcomes[key] += 1
        slot.n_rounds += 1
        fr = res['final_rewards']
        raw = res.get('raw_round_rewards', fr)
        for s in slot.learners:
            if self.reward_mode == 'grp':
                r = float(fr.get(s, 0.0))
            elif self.reward_mode == 'score':
                r = float(raw.get(s, 0.0))
            else:
                r = 0.0
            r = max(-20.0, min(20.0, r))
            slot.grp_sum[s] += r
            slot.round_rewards[(s, slot.round_idx)] = r
        slot.round_idx += 1
        if not res.get('game_done', False):
            slot._open_round()
            return False
        # ---- fin de partie : reward de rang vrai ----
        sc = slot.env.game_scores
        order = sorted(range(4), key=lambda p: (-sc[p], p))
        slot.final_rank = {p: order.index(p) + 1 for p in range(4)}
        if slot.is_train:                           # [T3] stats PFSP
            self._record_game_outcome(slot)
        last = slot.round_idx - 1
        for s in slot.learners:
            true_r = RANK_REWARDS[slot.final_rank[s]]
            if self.reward_mode == 'grp':
                slot.round_rewards[(s, last)] += true_r - slot.grp_sum[s]
            elif self.reward_mode == 'rank':
                slot.round_rewards[(s, last)] = true_r
            # [RL3-mikiri] bonus de placement : Σ r_k = rang + bonus.
            # S'applique aussi en 'score' (l'objectif devient score + uma).
            if self.place is not None and self.place.active():
                slot.round_rewards[(s, last)] += self.place.bonus_rank(
                    slot.final_rank[s])
        return True
