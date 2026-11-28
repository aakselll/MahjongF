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

_O = _OFFSET
DEC_FEAT_DIM = 8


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
    return np.array([sh, riichi, opp_r, wall / 10.0, n_open, dora, red,
                     float(total in (13, 14))], dtype=np.float32)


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
                 window=60000, lam=50.0, use_baseline=True):
        self.rho, self.adv_clip = rho, adv_clip
        self.scale_momentum = scale_momentum
        self.baseline = RidgeBaseline(window=window, lam=lam)
        self.use_baseline = use_baseline
        self.adv_scale = None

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

    def build(self, episodes):
        obs, mask, act, lp_old, G, feats = [], [], [], [], [], []
        rank_sum, n_games = 0.0, 0
        for ep in episodes:
            Gr = self._round_returns(ep)
            for t in ep['transitions']:
                key = (t['seat'], t['round'])
                if key not in Gr:
                    continue
                obs.append(t['obs'])
                mask.append(t['mask'])
                act.append(t['action'])
                lp_old.append(t['logp_all'])
                G.append(Gr[key])
                feats.append(np.concatenate([
                    ep['round_ctx'][key], decision_features(t['obs'])]))
        if not obs:
            return None
        G = np.asarray(G, np.float32)
        X = np.stack(feats).astype(np.float32)

        # --- baseline (ajustée sur le PASSÉ, appliquée au batch frais) ---
        ev = 0.0
        pred = self.baseline.predict(X) if self.use_baseline else None
        if pred is not None:
            A = G - pred
            ev = 1.0 - float(A.var()) / max(float(G.var()), 1e-8)
            used = 'ridge'
        else:
            A = G - G.mean()
            used = 'mean'
        if self.use_baseline:
            self.baseline.add(X, G)

        sd = float(A.std())
        if self.adv_scale is None:
            self.adv_scale = max(sd, 1e-3)
        else:
            m = self.scale_momentum
            self.adv_scale = m * self.adv_scale + (1 - m) * max(sd, 1e-3)
        A_n = np.clip(A / self.adv_scale, -self.adv_clip, self.adv_clip)
        return {
            'obs': np.stack(obs), 'mask': np.stack(mask),
            'action': np.asarray(act, np.int64),
            'logp_old_all': np.stack(lp_old).astype(np.float32),
            'adv': A_n.astype(np.float32), 'G': G,
            'info': {'baseline': used, 'ev': ev, 'g_std': float(G.std()),
                     'adv_std_raw': sd, 'adv_scale': self.adv_scale,
                     'n': len(G)}}
