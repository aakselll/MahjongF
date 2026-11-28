"""Collecteur de parties : n_envs parties entrelacées, forwards batchés.

Écrit de zéro pour le fine-tuning (pas d'oracle, pas d'instrumentation de
diagnostic). Réutilise uniquement le moteur de jeu (GameEnv) et le prédicteur
GRP.

Joueurs :
    * sièges "learner" (1 à 4 par partie) : discard = policy RL (échantillonné
      à température T, ou argmax en évaluation) ; TOUTES les décisions sont
      enregistrées (obs, masque, action, log-probs complètes de la policy qui a
      joué -> KL exacte à l'update) ;
    * autres sièges : discard du SL figé (argmax par défaut) ;
    * riichi / kan / pon / chi : têtes SL figées (argmax) ; ron : toujours oui
      (comme l'ancien pipeline, pour rester comparable).

Récompenses (par manche et par siège learner) :
    reward_mode='grp'   delta GRP Phi_k - Phi_{k-1} + correction terminale
                        (somme des rewards de la partie = reward de rang VRAI)
    reward_mode='score' delta de points de manche (/1000)
    reward_mode='rank'  0 partout sauf dernière manche = reward de rang vrai
Chaque transition porte l'index de sa manche ; le reward est stocké PAR MANCHE
(episode['round_rewards'][(seat, round)]), l'attribution aux décisions et la
baseline se font dans advantage.py.
"""
import numpy as np
import torch

from mahjong_ai.envs.multi_agent import (
    DISCARD, PONG, CHOW, KONG, RIICHI, RON)
from mahjong_ai.training.game_env import (
    GameEnv, PredictorHolder, RANK_REWARDS)
from mahjong_ai.rl2.policy import masked_logits, NEG
from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS

FROZEN_HEADS = ['riichi', 'chow', 'pong', 'kong']
_KEY = {DISCARD: 'discard', RIICHI: 'riichi', KONG: 'kong', PONG: 'pong',
        CHOW: 'chow', RON: 'ron'}


def load_heads(sl_dir, device='cpu'):
    import os
    heads = {}
    for h in FROZEN_HEADS:
        path = os.path.join(sl_dir, f'{h}.pt')
        if not os.path.isfile(path):
            print(f"[rl2] tête SL '{h}' absente ({path}) -> action 0",
                  flush=True)
            continue
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck.get('config', {})
        m = build_model(h, channels=cfg.get('channels', 256),
                        n_blocks=cfg.get('n_blocks', 16),
                        binary_hidden=cfg.get('binary_hidden', 256),
                        in_channels=N_CHANNELS).to(device)
        m.load_state_dict(ck['model_state_dict'])
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        heads[h] = m
    return heads


def load_discard_net(path, device='cpu'):
    """Charge un discard.pt (SL ou rl2) comme réseau adverse figé."""
    from mahjong_ai.rl2.policy import load_state_any
    sd, cfg, _ = load_state_any(path, device)
    net = build_model('discard', in_channels=N_CHANNELS,
                      channels=cfg.get('channels', 256),
                      n_blocks=cfg.get('n_blocks', 16)).to(device)
    net.load_state_dict(sd)
    net.eval()
    for q in net.parameters():
        q.requires_grad = False
    return net


def load_grp(path, device='cpu'):
    from mahjong_ai.agents.reward_predictor import RewardPredictor, FEATURE_DIM
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck.get('model_state_dict', ck)
    m = RewardPredictor(input_dim=ck.get('feature_dim', FEATURE_DIM),
                        hidden_dim=ck.get('hidden_dim', 64),
                        num_layers=2).to(device)
    m.load_state_dict(sd)
    m.eval()
    return m


class _Slot:
    def __init__(self, env, idx):
        self.env, self.idx = env, idx
        self.req = None
        self.learners = ()
        self.game_id = None
        self.opp_idx = {}      # siège -> indice dans opp_pool (ou absent)

    def start(self, game_id, seed, learners):
        env = self.env
        env._reset_game_state()
        env.round_env.rng = np.random.RandomState(seed)
        self.game_id, self.seed, self.learners = game_id, seed, tuple(learners)
        self.trans = []                  # transitions des sièges learner
        self.round_idx = 0
        self.round_rewards = {}          # (seat, round) -> reward
        self.grp_sum = {s: 0.0 for s in range(4)}
        self.round_ctx = {}              # (seat, round) -> features début manche
        self.n_rounds = 0
        self.outcomes = {'tsumo': 0, 'ron': 0, 'exhaustive': 0, 'abortive': 0}
        self._open_round()

    def _open_round(self):
        """Enregistre le contexte de début de manche, puis ouvre la manche."""
        e = self.env
        self.round_start = {
            'scores': list(e.game_scores), 'dealer': e.dealer_seat,
            'honba': e.honba, 'kyoutaku': e.kyoutaku,
            'round_num': e.round_num, 'enchou': float(e.is_enchousen)}
        self.req = e.reset_round()
        for s in self.learners:
            self.round_ctx[(s, self.round_idx)] = _round_features(
                self.round_start, s)


def _round_features(rs, seat):
    sc = np.asarray(rs['scores'], dtype=np.float32)
    me = sc[seat]
    rank = 1 + int((sc > me).sum())
    return np.array([
        float(rs['dealer'] == seat), me / 10.0, (rank - 1) / 3.0,
        (sc.max() - me) / 10.0, (me - sc.min()) / 10.0,
        min(rs['honba'], 4) / 4.0, min(rs['kyoutaku'], 4) / 4.0,
        rs['round_num'] / 4.0, rs['enchou']], dtype=np.float32)


ROUND_FEAT_DIM = 9


class Collector:
    def __init__(self, policy, heads, grp=None, n_envs=8, seed=0,
                 reward_mode='grp', device='cpu'):
        self.policy, self.heads, self.device = policy, heads, device
        if reward_mode == 'grp' and grp is None:
            print("[rl2] pas de GRP -> reward_mode 'score'", flush=True)
            reward_mode = 'score'
        self.reward_mode = reward_mode
        self.slots = []
        for i in range(max(1, n_envs)):
            holder = PredictorHolder()
            holder.model = grp if reward_mode == 'grp' else None
            env = GameEnv(seed=seed + i, predictor_holder=holder,
                          game_log_buffer=None, n_rounds=4,
                          game_format='tonpuu', compute_lookahead=False)
            env.round_env.frozen_sl = None
            self.slots.append(_Slot(env, i))
        self.rng = np.random.RandomState(seed + 4242)
        self.opp_net = None   # discard des adversaires ; None = SL de départ
        # Pool d'adversaires pour l'ENTRAÎNEMENT : liste de réseaux discard.
        # Chaque siège non-learner d'une partie tire un réseau du pool (au
        # hasard, par siège). Vide = comportement historique. L'évaluation
        # (mode 'eval') ignore le pool : elle reste comparable d'un run à l'autre.
        self.opp_pool = []

    # ------------------------------------------------------------------ #
    def play(self, n_games, n_learner_seats=1, mode='train',
             learner_net='policy', seeds=None, seats=None,
             sample_opponents=False):
        """Joue n_games parties.

        mode='train' : learner échantillonné (T), transitions enregistrées.
        mode='eval'  : learner argmax, rien d'enregistré.
        learner_net  : 'policy' (modèle entraîné) | 'ref' (SL de départ).
        seeds/seats  : listes (len n_games) -> parties reproductibles
                       (évaluation appariée). Défaut : graines aléatoires.
        Retour : liste d'episodes (dict) triés par game_id.
        """
        collect = (mode == 'train')
        sample = (mode == 'train')
        if seeds is None:
            seeds = [int(self.rng.randint(1, 2 ** 31 - 1))
                     for _ in range(n_games)]
        if seats is None:
            seats = [None] * n_games
        free, active, done, nxt = list(self.slots), [], [], 0
        while len(done) < n_games:
            while free and nxt < n_games:
                slot = free.pop()
                if seats[nxt] is None:
                    ls = self.rng.permutation(4)[:n_learner_seats].tolist()
                else:
                    ls = list(np.atleast_1d(seats[nxt]))
                slot.start(nxt, seeds[nxt], ls)
                slot.opp_idx = {}
                if mode == 'train' and self.opp_pool:
                    for seat in range(4):
                        if seat not in slot.learners:
                            slot.opp_idx[seat] = int(
                                self.rng.randint(len(self.opp_pool)))
                active.append(slot)
                nxt += 1
            groups = {}
            for pos, slot in enumerate(active):
                groups.setdefault(self._key(slot), []).append(pos)
            actions = {}
            for key, positions in groups.items():
                reqs = [active[p].req for p in positions]
                acts, extra = self._decide(key, reqs, sample, learner_net,
                                           sample_opponents)
                for i, p in enumerate(positions):
                    actions[p] = (acts[i], None if extra is None else extra[i])
            finished = []
            for p in sorted(actions):
                slot = active[p]
                a, ex = actions[p]
                if ex is not None and collect:
                    slot.trans.append({
                        'seat': slot.req['seat'], 'round': slot.round_idx,
                        'obs': np.asarray(slot.req['obs'], dtype=np.float16),
                        'mask': np.asarray(slot.req['mask'],
                                           dtype=np.float16),
                        'action': int(a), 'logp_all': ex})
                res = slot.env.step(int(a))
                if self._after_step(slot, res):
                    done.append(self._episode(slot))
                    finished.append(p)
            for p in reversed(finished):
                free.append(active.pop(p))
        done.sort(key=lambda e: e['game_id'])
        return done

    # ------------------------------------------------------------------ #
    def _key(self, slot):
        t = slot.req['action_type']
        if t == DISCARD:
            if slot.req['seat'] in slot.learners:
                return 'learner'
            return ('opp', slot.opp_idx.get(slot.req['seat']))
        return _KEY.get(t, 'fallback')

    @torch.no_grad()
    def _decide(self, key, reqs, sample, learner_net, sample_opp):
        B = len(reqs)
        opp_idx = None
        if isinstance(key, tuple):
            key, opp_idx = key
        if key == 'ron':
            return np.ones(B, dtype=np.int64), None
        if key == 'fallback':
            return np.zeros(B, dtype=np.int64), None
        x = torch.as_tensor(np.stack([r['obs'] for r in reqs]),
                            dtype=torch.float32, device=self.device)
        m = torch.as_tensor(np.stack([r['mask'] for r in reqs]),
                            dtype=torch.float32, device=self.device)
        if key in self.heads or key in FROZEN_HEADS:
            model = self.heads.get(key)
            if model is None:
                return np.zeros(B, dtype=np.int64), None
            lg = model(x) + (m - 1.0) * 1e9
            return lg.argmax(-1).cpu().numpy().astype(np.int64), None
        if key == 'opp':
            if opp_idx is not None:
                net = self.opp_pool[opp_idx]
            else:
                net = (self.opp_net if self.opp_net is not None
                       else self.policy.ref)
            lg = masked_logits(net(x), m, 1.0)
            if sample_opp:
                a = torch.multinomial(torch.softmax(lg, -1), 1).squeeze(1)
            else:
                a = lg.argmax(-1)
            return a.cpu().numpy().astype(np.int64), None
        # learner
        net = self.policy.net if learner_net == 'policy' else self.policy.ref
        lg = masked_logits(net(x), m, self.policy.temperature)
        logp = torch.log_softmax(lg, -1)
        if sample:
            a = torch.multinomial(logp.exp(), 1).squeeze(1)
        else:
            a = lg.argmax(-1)
        return (a.cpu().numpy().astype(np.int64),
                list(logp.cpu().numpy().astype(np.float32)))

    # ------------------------------------------------------------------ #
    def _after_step(self, slot, res):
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
        last = slot.round_idx - 1
        for s in slot.learners:
            true_r = RANK_REWARDS[slot.final_rank[s]]
            if self.reward_mode == 'grp':
                slot.round_rewards[(s, last)] += true_r - slot.grp_sum[s]
            elif self.reward_mode == 'rank':
                slot.round_rewards[(s, last)] = true_r
        return True

    def _episode(self, slot):
        return {'game_id': slot.game_id, 'seed': slot.seed,
                'learners': slot.learners, 'final_rank': slot.final_rank,
                'final_scores': list(slot.env.game_scores),
                'n_rounds': slot.n_rounds, 'outcomes': dict(slot.outcomes),
                'transitions': slot.trans,
                'round_rewards': dict(slot.round_rewards),
                'round_ctx': dict(slot.round_ctx)}
