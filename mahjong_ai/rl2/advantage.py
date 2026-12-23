"""Transitions -> batch d'entraînement : retours par manche, baseline, avantages.

Pourquoi pas de critic réseau (cf. RL2.md) : les diagnostics du dépôt montrent
que 99 % de la variance du reward est de la chance de tirage inter-manches et
qu'un critic profond mémorise sa fenêtre (EV out-of-sample ~ 0, parfois < 0).
Ici la baseline est une RÉGRESSION RIDGE en forme close sur ~35 features
compactes (contexte de manche + état de la main : shanten, riichi, mur, dora),
avec termes quadratiques. Peu de paramètres -> impossible de mémoriser ; ajustée
sur les batches PRÉCÉDENTS puis appliquée au batch frais -> l'EV mesurée est
honnête (out-of-sample). La baseline ne dépend que de l'état (jamais de
l'action) -> le gradient reste non biaisé.

Deux réducteurs de variance ajoutés (cf. RECOMMANDATIONS.md, T1/T2) :

[T2] GRP et features enrichies. La prédiction GRP au DÉBUT de la manche
     Phi(x_{k-1}) (collector.grp_ctx) entre dans la baseline comme feature :
     fonction de l'état (indépendante des actions de la manche) -> sans
     biais, et entraînée sur bien plus de données que la fenêtre ridge.
     NB : la version littérale « A = G - (Phi(x_k) - Phi(x_{k-1})) » du
     rapport N'EST PAS implémentée : Phi(x_k) dépend des actions de la
     manche k (donc de l'action évaluée) -> baseline biaisée. La forme
     sûre est en feature de régression (celle-ci), le shaping GRP étant
     déjà dans le reward lui-même. decision_features gagne 2 variables
     gratuites (copies visibles de la tuile indicatrice, potentiel de
     paires) et la tête de danger optionnelle en ajoute 2 (p de deal-in
     max/moyenne sur les tuiles légales — fonctions de l'état).

[T1] Control variate « duplicate ». Pour les parties d'entraînement
     rejouées par le SL de départ sur les MÊMES donnes (train.py, ctrl_frac),
     l'avantage est corrigé par A' = G - beta * (G_sl - E[G_sl]) sur les
     manches contrôlées. G_sl ne dépend d'aucune action du candidat ->
     estimateur non biaisé ; beta = Cov(G, G_sl)/Var(G_sl) et E[G_sl]
     sont estimés sur les batches PRÉCÉDENTS (EWMA) et appliqués au batch
     frais, même philosophie out-of-sample que la ridge. La variance de la
     chance des donnes absorbée par ce terme ne passe plus par n.

Normalisation des avantages : on divise par un écart-type en moyenne mobile
(constante sur plusieurs batches), PAS par l'écart-type du batch : normaliser
chaque batch donne un gradient d'amplitude fixe même quand il n'y a que du
bruit, ce qui (avec Adam) fait marcher la policy au hasard à vitesse constante.
"""
from collections import deque

import numpy as np

from mahjong_ai.envs.suphx_features import _OFFSET
from mahjong_ai.envs.tiles import shanten_of
from mahjong_ai.rl2.collector import ROUND_FEAT_DIM
from mahjong_ai.rl2.priv import PRIV_DIM

_O = _OFFSET
DEC_FEAT_DIM = 10          # 8 historiques + dora_ind_visible + hand_pairs
DANGER_FEAT_DIM = 2        # [p_max légal, p_moyenne légale] (0 si pas de tête)
CALL_MIN_N = 8             # [RL3-calls] nb min de décisions d'appel par tête
                           # et par update pour que PPO l'entraîne (en dessous,
                           # la tête est laissée au SL pour cet update)


def decision_features(obs):
    """obs (279, 34) -> vecteur (DEC_FEAT_DIM,) décrivant la main."""
    o = np.asarray(obs, dtype=np.float32)
    h = o[_O['own_hand']:_O['own_hand'] + 4].sum(0)       # comptes par tuile
    total = int(round(h.sum()))
    if total in (13, 14):
        try:
            sh = float(max(0, min(shanten_of([int(v) for v in h]), 6)))
        except Exception:        # main inattendue (ex. kan) : feature neutre
            sh = 4.0
        n_open = 0.0
    elif total > 14:
        sh, n_open = 4.0, 0.0
    else:
        sh = 4.0
        n_open = float((13 - total) // 3)
    riichi = float(o[_O['own_riichi'], 0] > 0.5)
    opp_r = float(sum(o[_O['opp_riichi'] + i, 0] > 0.5 for i in range(3)))
    wall = float(sum(k * o[_O['wall_remaining'] + k, 0] for k in range(10)))
    dora = float((o[_O['dora_tile']] * h).sum())
    red = float(o[_O['red_hand']].sum())
    # [T2] copies visibles de la tuile INDICATRICE (main + melds + rivières) :
    # économie de dora, absente des 8 features historiques.
    ind = o[_O['dora_ind']]
    vis = h.copy()
    vis += o[_O['own_meld_open']:_O['own_meld_open'] + 4].sum(0)
    vis += o[_O['own_meld_ankan']:_O['own_meld_ankan'] + 4].sum(0)
    vis += o[_O['discards_s0']:_O['last_discard_s0']].sum(0)
    vis += o[_O['opp0_meld']:_O['own_riichi']].sum(0)   # melds opp0..opp2 (4ch chacun)
    dora_ind_visible = float((ind * vis).sum())
    # [T2] potentiel de paires : nb de types avec >= 2 exemplaires en main
    hand_pairs = float((h >= 2).sum())
    return np.array([sh, riichi, opp_r, wall / 10.0, n_open, dora, red,
                     float(total in (13, 14)), dora_ind_visible / 4.0,
                     hand_pairs / 7.0], dtype=np.float32)


def _poly(X):
    """[1, x, x_i * x_j (i<=j)]."""
    n, d = X.shape
    iu = np.triu_indices(d)
    quad = (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([np.ones((n, 1), np.float32), X, quad], axis=1)


class RidgeBaseline:
    """V(s) ~ ridge sur features polynomiales, fenêtre glissante."""

    def __init__(self, window=60000, lam=50.0, min_samples=3000):
        self.window, self.lam, self.min_samples = window, lam, min_samples
        self.Xs, self.ys, self.n = deque(), deque(), 0
        self.w = None
        self.mu = self.sd = None

    @property
    def ready(self):
        return self.w is not None

    def predict(self, X):
        if not self.ready:
            return None
        Z = _poly((X - self.mu) / self.sd)
        return Z @ self.w

    def add(self, X, y):
        self.Xs.append(X.astype(np.float32))
        self.ys.append(y.astype(np.float32))
        self.n += len(y)
        while self.n > self.window and len(self.Xs) > 1:
            self.n -= len(self.ys[0])
            self.Xs.popleft()
            self.ys.popleft()
        if self.n >= self.min_samples:
            self._fit()

    def _fit(self):
        X = np.concatenate(list(self.Xs))
        y = np.concatenate(list(self.ys))
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Z = _poly((X - self.mu) / self.sd).astype(np.float64)
        A = Z.T @ Z + self.lam * np.eye(Z.shape[1])
        A[0, 0] -= self.lam                       # pas de pénalité sur le biais
        self.w = np.linalg.solve(A, Z.T @ y.astype(np.float64)).astype(
            np.float32)


class AdvantageEstimator:
    def __init__(self, rho=0.0, adv_clip=4.0, scale_momentum=0.9,
                 window=60000, lam=50.0, use_baseline=True,
                 ctrl_momentum=0.9, priv=False, collect_aux=False):
        # [RL3] priv=True : la baseline reçoit les features privilégiées
        # (état caché au moment de la décision, jamais l'action -> sans
        # biais) et le batch porte les labels auxiliaires.
        self.priv = bool(priv)
        # [PLAN B] collect_aux=True : le batch porte les labels auxiliaires
        # (aux['wt'] = tuiles attendues par un adversaire tenpai non-furiten
        # = deal-in exact) SANS toucher aux features de baseline. C'est le
        # transport de la supervision dense anti deal-in de rl2_oracle.
        self.collect_aux = bool(collect_aux)
        self.rho, self.adv_clip = rho, adv_clip
        self.scale_momentum = scale_momentum
        self.baseline = RidgeBaseline(window=window, lam=lam)
        self.use_baseline = use_baseline
        self.adv_scale = None
        # [T1] control variate duplicate : beta = Cov(G, G_sl)/Var(G_sl) et
        # E[G_sl], estimés sur les batches PRÉCÉDENTS (EWMA), appliqués au
        # batch frais. None = pas encore de stats -> pas de correction.
        self.ctrl_momentum = ctrl_momentum
        self.ctrl_beta = None
        self.ctrl_mean = None

    # ---------------------------------------------------------------- #
    def _apply_ctrl(self, G, C, has_ctrl, update=True):
        """[T1] Applique le control variate aux manches contrôlées.

        G (n,) retours ; C (n,) retours du SL sur les mêmes donnes (nan où
        non contrôlé). Retourne (G', ev_ctrl, n_ctrl). La correction
        A' = G - beta (G_sl - E[G_sl]) utilise l'estimation PRÉCÉDENTE de
        (beta, E[G_sl]) (honnête), puis les stats sont mises à jour avec le
        batch courant. G_sl ne dépend d'aucune action du candidat -> non
        biaisé ; beta/mean passés = constants pour le batch courant.
        update=False [RL3-calls] : applique les stats courantes SANS les
        mettre à jour (les transitions d'appels partagent le même ctrl
        variate que le discard sans le compter deux fois)."""
        G_work = G.copy()
        n_ctrl = int(has_ctrl.sum())
        ev_ctrl = float('nan')
        if n_ctrl < 50:
            return G_work, ev_ctrl, n_ctrl        # trop peu de manches contrôlées
        Gc, Cc = G[has_ctrl], C[has_ctrl]
        varC = float(Cc.var())
        if varC > 1e-6:
            beta_b = float(np.cov(Gc.astype(np.float64),
                                  Cc.astype(np.float64))[0, 1] / varC)
            mean_b = float(Cc.mean())
            if self.ctrl_beta is not None:
                corr = self.ctrl_beta * (Cc - self.ctrl_mean)
                Gc_corr = Gc - corr
                ev_ctrl = 1.0 - float(Gc_corr.var()) / max(float(Gc.var()),
                                                           1e-8)
                G_work[has_ctrl] = Gc_corr
            if update:
                m = self.ctrl_momentum
                self.ctrl_beta = (beta_b if self.ctrl_beta is None
                                  else m * self.ctrl_beta + (1 - m) * beta_b)
                self.ctrl_mean = (mean_b if self.ctrl_mean is None
                                  else m * self.ctrl_mean + (1 - m) * mean_b)
        return G_work, ev_ctrl, n_ctrl

    def _round_returns(self, ep):
        """G(seat, k) = sum_j rho^(j-k) r(seat, j)."""
        G = {}
        for s in ep['learners']:
            ks = sorted(k for (ss, k) in ep['round_rewards'] if ss == s)
            run = 0.0
            for k in reversed(ks):
                run = ep['round_rewards'][(s, k)] + self.rho * run
                G[(s, k)] = run
        return G

    def _build_calls(self, c_obs, c_mask, c_act, c_lp, c_G, c_f, c_ctrl):
        """[RL3-calls] avantages des têtes d'appels : baseline ridge COMMUNE
        (prédiction + ré-ajustement avec les lignes d'appels) et échelle
        d'avantage du discard (mêmes unités de reward). Le ctrl variate est
        appliqué SANS re-mettre à jour (beta, E[G_sl]). Une tête avec moins
        de CALL_MIN_N décisions dans l'update n'est pas entraînée (retardée
        au SL pour cet update ; ses retours nourrissent quand même la
        ridge). Retourne (batch par tête, nb total retenu, ev_calls)."""
        calls_b, n_calls, ev_c_num, ev_c_den = {}, 0, 0.0, 0.0
        for h in sorted(c_obs):
            Xh = np.stack(c_f[h]).astype(np.float32)
            Gh = np.asarray(c_G[h], np.float32)
            Ch = np.asarray(c_ctrl[h], np.float32)
            Gw, _, _ = self._apply_ctrl(Gh, Ch, np.isfinite(Ch),
                                        update=False)
            predh = self.baseline.predict(Xh) if self.use_baseline else None
            Ah = Gw - predh if predh is not None else Gw - Gw.mean()
            if self.use_baseline:
                self.baseline.add(Xh, Gw)
            ev_c_num += float(Ah.var()) * len(Ah)
            ev_c_den += float(Gh.var()) * len(Gh)
            n_h = len(Gh)
            if n_h >= CALL_MIN_N:
                calls_b[h] = {
                    'obs': np.stack(c_obs[h]),
                    'mask': np.stack(c_mask[h]),
                    'action': np.asarray(c_act[h], np.int64),
                    'logp_old_all': np.stack(c_lp[h]).astype(np.float32),
                    'adv': np.clip(Ah / max(self.adv_scale, 1e-6),
                                   -self.adv_clip,
                                   self.adv_clip).astype(np.float32),
                    'G': Gh, 'n': n_h}
                n_calls += n_h
        ev_calls = (1.0 - ev_c_num / max(ev_c_den, 1e-8)) if ev_c_den else \
            float('nan')
        return calls_b, n_calls, ev_calls

    def build(self, episodes):
        obs, mask, act, lp_old, G, feats, ctrl = [], [], [], [], [], [], []
        aux_l = {'oh': [], 'wt': [], 'tp': [], 'rk': [], 'valid': []}
        rank_sum, n_games = 0.0, 0
        # [RL3-calls] transitions d'appels, par tête (masques 2 ou 4 options)
        c_obs, c_mask, c_act, c_lp = {}, {}, {}, {}
        c_G, c_f, c_ctrl = {}, {}, {}
        for ep in episodes:
            Gr = self._round_returns(ep)
            ctrl_r = ep.get('ctrl_rewards') or {}       # [T1] (s, k) -> G_sl
            grp_ctx = ep.get('grp_ctx') or {}           # [T2] (s, k) -> Phi(x_{k-1})
            for t in ep['transitions']:
                key = (t['seat'], t['round'])
                if key not in Gr:
                    continue
                h = t.get('head')
                if h is not None:
                    # [RL3-calls] décision d'appel : mêmes features de
                    # baseline que le discard (contexte de manche + main +
                    # danger/priv à zéros) -> même largeur pour la ridge
                    # commune ; échelle d'avantage partagée.
                    f = [ep['round_ctx'][key],
                         np.array([grp_ctx.get(key, 0.0)], np.float32),
                         decision_features(t['obs']),
                         np.zeros(DANGER_FEAT_DIM, np.float32)]
                    if self.priv:
                        pv = t.get('priv')
                        f.append(np.zeros(PRIV_DIM, np.float32) if pv is None
                                 else np.asarray(pv, np.float32))
                    c_obs.setdefault(h, []).append(t['obs'])
                    c_mask.setdefault(h, []).append(t['mask'])
                    c_act.setdefault(h, []).append(t['action'])
                    c_lp.setdefault(h, []).append(t['logp_all'])
                    c_G.setdefault(h, []).append(Gr[key])
                    c_f.setdefault(h, []).append(np.concatenate(f))
                    c = ctrl_r.get(key)
                    c_ctrl.setdefault(h, []).append(
                        np.nan if c is None else float(c))
                    continue
                obs.append(t['obs'])
                mask.append(t['mask'])
                act.append(t['action'])
                lp_old.append(t['logp_all'])
                G.append(Gr[key])
                f = [ep['round_ctx'][key],
                     np.array([grp_ctx.get(key, 0.0)], np.float32),
                     decision_features(t['obs']),
                     np.asarray(t.get('danger') or (0.0, 0.0), np.float32)]
                if self.priv:                                    # [RL3]
                    pv = t.get('priv')
                    f.append(np.zeros(PRIV_DIM, np.float32) if pv is None
                             else np.asarray(pv, np.float32))
                if self.priv or self.collect_aux:   # labels aux [RL3/PLAN B]
                    ax = t.get('aux')
                    aux_l['valid'].append(ax is not None)
                    aux_l['oh'].append(ax['oh'] if ax is not None
                                       else np.zeros((3, 34), np.uint8))
                    aux_l['wt'].append(ax['wt'] if ax is not None
                                       else np.zeros(34, np.uint8))
                    aux_l['tp'].append(ax['tp'] if ax is not None
                                       else np.zeros(3, np.uint8))
                    aux_l['rk'].append(int(ep['final_rank'][t['seat']]) - 1)
                feats.append(np.concatenate(f))
                c = ctrl_r.get(key)
                ctrl.append(np.nan if c is None else float(c))
        if not obs:
            return None
        G = np.asarray(G, np.float32)
        X = np.stack(feats).astype(np.float32)
        C = np.asarray(ctrl, np.float32)
        has_ctrl = np.isfinite(C)

        # --- [T1] control variate duplicate (manches contrôlées) ---
        G_work, ev_ctrl, n_ctrl = self._apply_ctrl(G, C, has_ctrl)

        # --- baseline (ajustée sur le PASSÉ, appliquée au batch frais) ---
        ev = 0.0
        pred = self.baseline.predict(X) if self.use_baseline else None
        if pred is not None:
            A = G_work - pred
            ev = 1.0 - float(A.var()) / max(float(G_work.var()), 1e-8)
            used = 'ridge'
        else:
            A = G_work - G_work.mean()
            used = 'mean'
        if self.use_baseline:
            self.baseline.add(X, G_work)

        sd = float(A.std())
        if self.adv_scale is None:
            self.adv_scale = max(sd, 1e-3)
        else:
            m = self.scale_momentum
            self.adv_scale = m * self.adv_scale + (1 - m) * max(sd, 1e-3)
        A_n = np.clip(A / self.adv_scale, -self.adv_clip, self.adv_clip)
        # EV totale (headline) : variance restante vs G BRUT (avant contrôle)
        ev_tot = 1.0 - float(A.var()) / max(float(G.var()), 1e-8)

        # --- [RL3-calls] avantages des têtes d'appels ---
        calls_b, n_calls, ev_calls = self._build_calls(
            c_obs, c_mask, c_act, c_lp, c_G, c_f, c_ctrl)

        aux_b = None
        if (self.priv or self.collect_aux) and any(aux_l['valid']):
            aux_b = {'oh': np.stack(aux_l['oh']), 'wt': np.stack(aux_l['wt']),
                     'tp': np.stack(aux_l['tp']),
                     'rk': np.asarray(aux_l['rk'], np.int64),
                     'valid': np.asarray(aux_l['valid'], bool)}
        return {
            'aux': aux_b,
            'obs': np.stack(obs), 'mask': np.stack(mask),
            'action': np.asarray(act, np.int64),
            'logp_old_all': np.stack(lp_old).astype(np.float32),
            'adv': A_n.astype(np.float32), 'G': G,
            'calls': calls_b or None,
            'info': {'baseline': used, 'ev': ev_tot, 'ev_ridge': ev,
                     'ev_ctrl': ev_ctrl,
                     'ctrl_beta': self.ctrl_beta,
                     'n_ctrl': n_ctrl,
                     'g_std': float(G.std()),
                     'adv_std_raw': sd, 'adv_scale': self.adv_scale,
                     'n': len(G),
                     'n_calls': n_calls,
                     'ev_calls': ev_calls,
                     'n_call': {h: int(calls_b[h]['n'])
                                for h in calls_b}}}
