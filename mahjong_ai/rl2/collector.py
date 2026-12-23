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
from collections import deque

import numpy as np
import torch

from mahjong_ai.envs.multi_agent import (
    DISCARD, PONG, CHOW, KONG, RIICHI, RON)
from mahjong_ai.training.game_env import (
    GameEnv, PredictorHolder, RANK_REWARDS)
from mahjong_ai.rl2.policy import masked_logits, NEG
from mahjong_ai.rl2.priv import extract as extract_priv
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
        self.is_train = False  # True = les stats PFSP peuvent être mises à jour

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
        self.grp_ctx = {}                # (seat, round) -> Phi(x_{k-1}) GRP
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
            # [T2] prédiction GRP AVANT la manche (Phi(x_{k-1})) : fonction
            # de l'état au début de la manche (indépendante des actions de
            # la manche) -> baseline/feature sans biais. 0.0 à la manche 1
            # (Phi(x_0) = 0). Hors mode grp, prev_phi reste 0 (feature
            # constante, ignorée par la ridge).
            self.grp_ctx[(s, self.round_idx)] = float(
                getattr(e, 'prev_phi', [0.0] * 4)[s])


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
                 reward_mode='grp', device='cpu', call_policy=False):
        self.policy, self.heads, self.device = policy, heads, device
        # [RL3-calls] les décisions d'appels (riichi/chow/pong/kong) des
        # sièges learner sont échantillonnées par les têtes RL de la policy
        # (au lieu de l'argmax SL figé) et enregistrées comme transitions
        # ('head' = nom de la tête). Les adversaires restent au SL figé.
        self.call_policy = bool(call_policy)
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
        # Chaque siège non-learner d'une partie tire un réseau du pool.
        # Vide = comportement historique. L'évaluation (mode 'eval') ignore
        # le pool : elle reste comparable d'un run à l'autre.
        self.opp_pool = []
        # [T3] PFSP : priorisation des adversaires autour du niveau propre
        # (f_var = p(1-p), AlphaStar) au lieu du tirage uniforme. Une part
        # (1 - pfsp_frac) du tirage reste uniforme pour couvrir tous les
        # styles. p_i = taux de victoire glissant du learner contre
        # l'adversaire i (résultats par siège, fenêtre opp_window).
        self.pfsp_frac = 0.7
        self.opp_window = 2000
        self.opp_stats = {}   # idx pool -> deque de résultats 0/1
        # [T2] tête de danger optionnelle (features de baseline) ; voir
        # load_danger_head(). Passe en forward sur le TRONC SL figé
        # (policy.ref), comme à l'entraînement de la tête.
        self.danger_head = None
        # [RL3] capture des signaux privilégiés (mains/attentes adverses)
        # sur chaque décision learner, AVANT l'action. Coût ~1 ms/décision.
        self.collect_priv = False
        # [v5 EVAL-MASK] compteur du masque de défense exacte (éval seule) :
        # decisions = décisions learner évaluées avec labels, applied =
        # décisions où le masque a réellement été soustrait (>= 1 deal-in
        # légal ET >= 1 tuile sûre légale).
        self._mask_stats = {'decisions': 0, 'applied': 0}

    # ------------------------------------------------------------------ #
    def _opp_weight(self, idx):
        """Poids PFSP f_var = p(1-p) de l'adversaire idx (p = taux de
        victoire glissant, prior Beta(10,10) -> 0.5 pour un adversaire
        nouveau ou peu joué)."""
        st = self.opp_stats.get(idx)
        if not st:
            return 0.25                       # p = 0.5 (prior)
        arr = np.asarray(st, dtype=np.float64)
        p = (arr.sum() + 10.0) / (len(arr) + 20.0)
        return max(p * (1.0 - p), 1e-4)

    def _sample_opponent(self):
        """Tire un adversaire du pool : pfsp_frac en f_var(p), le reste
        uniforme (couverture des styles)."""
        n = len(self.opp_pool)
        if n <= 1:
            return 0
        if self.rng.random_sample() >= self.pfsp_frac:
            return int(self.rng.randint(n))
        w = np.array([self._opp_weight(i) for i in range(n)],
                     dtype=np.float64)
        w += 1e-4
        w /= w.sum()
        return int(self.rng.choice(n, p=w))

    def _record_game_outcome(self, slot):
        """[T3] Met à jour les stats PFSP : pour chaque siège adversaire,
        résultat par siège learner (1 si le learner finit mieux)."""
        if not slot.opp_idx:
            return
        fr = slot.final_rank
        for o_seat, o_idx in slot.opp_idx.items():
            st = self.opp_stats.setdefault(
                int(o_idx), deque(maxlen=self.opp_window))
            for s in slot.learners:
                st.append(1.0 if fr[s] < fr[o_seat] else 0.0)

    def play(self, n_games, n_learner_seats=1, mode='train',
             learner_net='policy', seeds=None, seats=None,
             sample_opponents=False, opp_map=None, keep_rounds=False,
             dealin_mask=False):
        """Joue n_games parties.

        mode='train' : learner échantillonné (T), transitions enregistrées.
        mode='eval'  : learner argmax, rien d'enregistré.
        learner_net  : 'policy' (modèle entraîné) | 'ref' (SL de départ).
        seeds/seats  : listes (len n_games) -> parties reproductibles
                       (évaluation appariée). Défaut : graines aléatoires.
        opp_map      : liste (len n_games) de dicts {siège: idx pool} ->
                       force les adversaires du pool (replays de contrôle
                       [T1] : mêmes adversaires que la partie d'origine).
        keep_rounds  : sans effet en local (les épisodes complets sont
                       toujours retournés) ; utilisé par le mode distribué.
        dealin_mask  : [v5 EVAL-MASK] éval uniquement : chaque décision
                       learner de la POLICY candidate porte les labels de
                       deal-in exacts (rl2.priv.extract, calculés AVANT
                       l'action) ; _decide soustrait ces tuiles des logits
                       quand une tuile sûre légale existe. Mesure la valeur
                       de la défense parfaite sans aucun entraînement. Le
                       SL de référence (learner_net='ref') n'est JAMAIS
                       masqué.
        Retour : liste d'episodes (dict) triés par game_id.
        """
        collect = (mode == 'train')
        sample = (mode == 'train')
        # [v5c] compteur du masque cumulé sur TOUT l'appel (avant : reset à
        # chaque tick -> le masque=N/D affiché ne reflétait que le DERNIER
        # tick, quasi toujours vide en fin de partie : masque=0/0 trompeur).
        if dealin_mask and not collect and learner_net == 'policy':
            self._mask_stats = {'decisions': 0, 'applied': 0}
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
                slot.is_train = collect
                slot.opp_idx = {}
                if self.opp_pool:
                    # [T1] adversaires imposés (replays de contrôle : mêmes
                    # adversaires que la partie d'origine, train OU eval) ;
                    # sinon tirage PFSP en train, rien en éval (comportement
                    # historique : l'éval appariée joue contre opp_net/SL).
                    forced = opp_map[nxt] if opp_map is not None else None
                    if forced:
                        slot.opp_idx = {int(s): int(i)
                                        for s, i in forced.items()}
                    elif collect:
                        for seat in range(4):
                            if seat not in slot.learners:
                                slot.opp_idx[seat] = self._sample_opponent()
                active.append(slot)
                nxt += 1
            # [v5 EVAL-MASK / plan C] labels de deal-in exacts pour ce
            # tick, sur le VRAI état du simulateur et AVANT la décision
            # (même machinerie que la supervision plan B : furiten exclus,
            # mains à combos ouvertes ignorées -> borne basse de la défense).
            # Réfacturé en hook [v6] pour que l'OracleCollector (canal
            # danger) y accroche aussi les labels wt du canal d'entrée.
            if (dealin_mask and not collect and learner_net == 'policy') \
                    or self._need_danger_labels(collect, learner_net):
                self._pre_decision_labels(active, collect, learner_net,
                                          dealin_mask)
            groups = {}
            for pos, slot in enumerate(active):
                groups.setdefault(self._key(slot), []).append(pos)
            actions = {}
            for key, positions in groups.items():
                reqs = [active[p].req for p in positions]
                # [RL3-calls] le groupe d'appels mélange sièges learner et
                # adversaires : flags par requête pour décider chaque seat
                # avec le bon réseau.
                lf = [active[p].req['seat'] in active[p].learners
                      for p in positions]
                acts, extras, dangers = self._decide(
                    key, reqs, sample, learner_net, sample_opponents, collect,
                    lf)
                for i, p in enumerate(positions):
                    actions[p] = (
                        acts[i],
                        None if extras is None else extras[i],
                        None if dangers is None else dangers[i])
            finished = []
            for p in sorted(actions):
                slot = active[p]
                a, ex, dng = actions[p]
                if ex is not None and collect:
                    at = slot.req['action_type']
                    tr = {
                        'seat': slot.req['seat'], 'round': slot.round_idx,
                        'obs': np.asarray(slot.req['obs'], dtype=np.float16),
                        'mask': np.asarray(slot.req['mask'],
                                           dtype=np.float16),
                        'action': int(a), 'logp_all': ex,
                        'danger': dng}
                    if at != DISCARD:
                        # [RL3-calls] transition d'appel : tête émettrice,
                        # pas de features spécifiques discard (danger/priv/
                        # seq/sonde restent réservées aux défauusses).
                        tr['head'] = _KEY.get(at, 'call')
                    elif self.collect_priv:
                        tr['priv'], tr['aux'] = extract_priv(
                            slot.env.round_env, slot.req['seat'],
                            slot.req['mask'])
                    slot.trans.append(tr)
                res = slot.env.step(int(a))
                if self._after_step(slot, res):
                    done.append(self._episode(slot))
                    finished.append(p)
            for p in reversed(finished):
                free.append(active.pop(p))
        done.sort(key=lambda e: e['game_id'])
        return done

    # ------------------------------------------------------------------ #
    def _need_danger_labels(self, collect, learner_net):
        """[v6 hook] True si les labels wt exacts doivent être calculés
        avant chaque décision learner. Base : jamais (le canal danger est
        une fonctionnalité de l'OracleCollector)."""
        return False

    def _pre_decision_labels(self, active, collect, learner_net,
                             dealin_mask):
        """[v5 EVAL-MASK / v6 plan C] extract_priv sur le vrai état du
        simulateur, AVANT la décision : req['_dealin'] (masque d'éval) et
        req['_wt'] (canal danger exact de l'OracleCollector)."""
        want_wt = self._need_danger_labels(collect, learner_net)
        for slot in active:
            req = slot.req
            if (req.get('action_type') == DISCARD
                    and req['seat'] in slot.learners):
                _, aux = extract_priv(slot.env.round_env,
                                      req['seat'], req['mask'])
                if dealin_mask and not collect:
                    req['_dealin'] = (aux['wt'] > 0)
                if want_wt:
                    req['_wt'] = aux['wt']

    def _key(self, slot):
        t = slot.req['action_type']
        if t == DISCARD:
            if slot.req['seat'] in slot.learners:
                return 'learner'
            return ('opp', slot.opp_idx.get(slot.req['seat']))
        return _KEY.get(t, 'fallback')

    @torch.no_grad()
    def _danger_probs(self, x, m):
        """[T2] Probabilité de deal-in par tuile (tête danger sur le tronc
        SL figé). Retourne (B, 34) — ou None si pas de tête chargée."""
        if self.danger_head is None:
            return None
        feats = self.policy.ref.trunk(x.unsqueeze(-1))
        return torch.sigmoid(self.danger_head(feats))

    @torch.no_grad()
    def _decide(self, key, reqs, sample, learner_net, sample_opp,
                collect=False, learner_flags=None):
        """Retourne (actions, logp_all | None, danger | None).

        danger : par requête [p_max légal, p_moyenne légale] — features de
        baseline qui ne dépendent QUE de l'état (jamais de l'action choisie,
        sinon biais du gradient) ; calculé seulement en collecte train.
        [RL3-calls] pour une tête d'appel : les sièges learner passent par la
        tête RL de la policy (échantillonnée à T en train, argmax en éval ;
        logp_all renvoyé pour le PPO), les autres sièges restent à l'argmax
        SL figé (comportement historique)."""
        B = len(reqs)
        opp_idx = None
        if isinstance(key, tuple):
            key, opp_idx = key
        if key == 'ron':
            return np.ones(B, dtype=np.int64), None, None
        if key == 'fallback':
            return np.zeros(B, dtype=np.int64), None, None
        x = torch.as_tensor(np.stack([r['obs'] for r in reqs]),
                            dtype=torch.float32, device=self.device)
        m = torch.as_tensor(np.stack([r['mask'] for r in reqs]),
                            dtype=torch.float32, device=self.device)
        want_danger = collect and key == 'learner' \
            and self.danger_head is not None
        if key in self.heads or key in FROZEN_HEADS:
            model = self.heads.get(key)
            if model is None:
                return np.zeros(B, dtype=np.int64), None, None
            pc = getattr(self.policy, 'calls', None)
            rl = (self.call_policy and learner_net == 'policy' and pc is not
                  None and key in pc and learner_flags is not None
                  and any(learner_flags))
            if not rl:
                lg = model(x) + (m - 1.0) * 1e9
                return lg.argmax(-1).cpu().numpy().astype(np.int64), \
                    None, None
            n_out = pc[key]['n_out']
            acts = np.zeros(B, dtype=np.int64)
            extras = [None] * B
            rl_i = [i for i, f in enumerate(learner_flags) if f]
            fx_i = [i for i in range(B) if not learner_flags[i]]
            if fx_i:                       # adversaires : SL figé (inchangé)
                lgf = model(x[fx_i]) + (m[fx_i] - 1.0) * 1e9
                a_f = lgf.argmax(-1).cpu().numpy().astype(np.int64)
                for j, i in enumerate(fx_i):
                    acts[i] = a_f[j]
            x_r, m_r = x[rl_i], m[rl_i][:, :n_out]
            lg = masked_logits(pc[key]['net'](x_r), m_r,
                               self.policy.temperature)
            lp = torch.log_softmax(lg, -1)
            if sample:
                a_r = torch.multinomial(lp.exp(), 1).squeeze(1)
            else:
                a_r = lg.argmax(-1)
            a_r = a_r.cpu().numpy().astype(np.int64)
            lp_np = lp.cpu().numpy().astype(np.float32)
            for j, i in enumerate(rl_i):
                acts[i] = a_r[j]
                extras[i] = lp_np[j]
            return acts, extras, None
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
            return a.cpu().numpy().astype(np.int64), None, None
        # learner
        net = self.policy.net if learner_net == 'policy' else self.policy.ref
        lg = masked_logits(net(x), m, self.policy.temperature)
        lg = self._apply_dealin_mask(lg, reqs, m, learner_net)
        logp = torch.log_softmax(lg, -1)
        if sample:
            a = torch.multinomial(logp.exp(), 1).squeeze(1)
        else:
            a = lg.argmax(-1)
        dangers = None
        if want_danger:
            p = self._danger_probs(x, m)
            pm = p * m                                  # hors tuiles illégales
            dmax = pm.max(-1).values
            dmean = pm.sum(-1) / m.sum(-1).clamp(min=1.0)
            dangers = [[float(dmax[i]), float(dmean[i])]
                       for i in range(B)]
        return (a.cpu().numpy().astype(np.int64),
                list(logp.cpu().numpy().astype(np.float32)), dangers)

    def _apply_dealin_mask(self, lg, reqs, m, learner_net):
        """[v5 EVAL-MASK] Soustrait les tuiles de deal-in EXACTES des logits
        de la candidate quand une tuile sûre légale existe (sinon on ne
        touche à rien : il faut toujours pouvoir défausser quelque chose).
        No-op si les requêtes ne portent pas '_dealin' (entraînement, éval
        sans flag, ou replay du SL de référence)."""
        if learner_net != 'policy':
            return lg
        have = [('_dealin' in r) for r in reqs]
        if not any(have):
            return lg
        dm = np.zeros((len(reqs), 34), dtype=bool)
        for i, r in enumerate(reqs):
            d = r.get('_dealin')
            if d is not None:
                dm[i] = d
        risk = torch.as_tensor(dm, device=lg.device) & (m > 0.5)
        apply = (risk.any(-1) & ((m > 0.5) & ~risk).any(-1)
                 & torch.as_tensor(have, device=lg.device))
        self._mask_stats['decisions'] += int(sum(have))
        self._mask_stats['applied'] += int(apply.sum())
        if bool(apply.any()):
            lg = lg.masked_fill(risk & apply[:, None], -1e9)
        return lg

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
        if slot.is_train:                           # [T3] stats PFSP (train
            self._record_game_outcome(slot)         # seulement : les replays
        last = slot.round_idx - 1                   # de contrôle ne comptent
        for s in slot.learners:                     # pas)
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
                'round_ctx': dict(slot.round_ctx),
                'grp_ctx': dict(slot.grp_ctx),          # [T2] Phi(x_{k-1})
                'opps': dict(slot.opp_idx)}             # [T3] siège -> pool


# ---------------------------------------------------------------------- #
def load_danger_head(path, policy, device='cpu', allow_raw=False):
    """[T2] Charge une tête de danger (checkpoint de train_danger_head) pour
    enrichir la baseline. La tête est appliquée sur le TRONC SL figé
    (policy.ref), exactement comme à son entraînement. Un checkpoint non
    calibré (clé 'calib' absente) est refusé sauf allow_raw=True : sigma
    (sortie brute) est alors le score BCE pos_weighté, PAS une probabilité
    (le bug du sweep v1)."""
    import os
    from mahjong_ai.rl.train_danger_head import DangerHead
    ck = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ck, dict) or 'head' not in ck:
        raise SystemExit(
            f"[danger] {path} n'est pas un checkpoint danger_head "
            f"(clé 'head' absente)")
    cfg = ck.get('config', {})
    for k, mine in (('channels', policy.arch['channels']),
                    ('n_blocks', policy.arch['n_blocks'])):
        if cfg.get(k) not in (None, mine):
            raise SystemExit(
                f"[danger] config danger_head {k}={cfg.get(k)} != SL "
                f"({mine}) : couple incohérent")
    if ck.get('calib') is None and not allow_raw:
        raise SystemExit(
            f"[danger] {path} sans clé 'calib' : sigma(sortie) est le score "
            f"BCE pos_weighté, pas une probabilité (bug du sweep v1). "
            f"Produire la copie calibrée (audit_danger_head.py --fix-out) "
            f"ou passer --allow-raw-danger (déconseillé).")
    head = DangerHead(policy.arch['channels'],
                      cfg.get('hidden', 128)).to(device)
    head.load_state_dict(ck['head'])
    head.eval()
    for p in head.parameters():
        p.requires_grad = False
    met = ck.get('metrics', {})
    print(f"[rl2] tête danger chargée pour la baseline ({os.path.basename(path)}"
          f", AUC val {met.get('auc', '?')})", flush=True)
    return head


def payoff_summary(episodes, opp_names=None):
    """[T3 instrumentation] Matrice de payoff candidat vs adversaires du
    pool, agrégée depuis les épisodes d'entraînement (fonctionne aussi en
    distribué : les épisodes reviennent avec 'opps'). Retourne une ligne
    par adversaire : n paires, taux de victoire (learner finit mieux),
    rang moyen du learner et de l'adversaire sur ces paires."""
    agg = {}
    for e in episodes:
        opps = e.get('opps') or {}
        if not opps:
            continue
        fr = e['final_rank']
        for o_seat, o_idx in opps.items():
            a = agg.setdefault(int(o_idx), [0, 0, 0.0, 0.0])
            for s in e['learners']:
                a[0] += 1
                a[1] += 1 if fr[s] < fr[o_seat] else 0
                a[2] += fr[s]
                a[3] += fr[o_seat]
    lines = []
    for idx in sorted(agg):
        pairs, wins, rs, os_ = agg[idx]
        name = (opp_names[idx]
                if opp_names and idx < len(opp_names) else f'pool{idx}')
        lines.append(
            f"{name}: n={pairs} win={wins / max(pairs, 1):.2f} "
            f"mrL={rs / max(pairs, 1):.2f} mrO={os_ / max(pairs, 1):.2f}")
    return lines
