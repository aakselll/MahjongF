"""RL2 collector adapter that masks simulator oracle input during training.

[plan C v6] quand la policy porte le canal danger (danger_channel=True),
l'observation learner passe a 284 canaux : les 4 plans oracle + 1 canal
danger par tuile
    gamma=1   : labels EXACTS aux['wt'] (rl2.priv, calculés AVANT décision)
    gamma<1   : prédiction de la tête danger supervisée (deployable)
    0<gamma<1 : mélange Bernoulli par tuile (exact ou prédit), comme les
                plans ; gamma suit le MEME calendrier Suphx que les plans.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from mahjong_ai.agents.suphx_cnn import ORACLE_DIM, N_CHANNELS
from mahjong_ai.rl2.collector import Collector
from mahjong_ai.rl2_oracle.policy import DANGER_DIM


class _DangerHead(nn.Module):
    """Miroir exact de rl.train_danger_head.DangerHead (mêmes noms de
    paramètres conv1/relu/conv2) pour charger danger_head.pt sans importer
    le paquet rl (qui tire l'ancien pipeline PPO)."""

    def __init__(self, in_channels, hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, x):                        # (B, C, 34, 1)
        return self.conv2(self.relu(self.conv1(x)))\
                 .squeeze(-1).squeeze(1)         # (B, 34)


class DangerPredictor:
    """p(deal-in | obs PUBLIC 279 canaux) = sigmoid(tête danger sur le
    tronc SL figé EXACT (policy.sl_net)) — la fonction même sur laquelle
    la tête a été entraînée par rl.train_danger_head."""

    def __init__(self, head_path, sl_net, device='cpu', expected_arch=None):
        if not os.path.isfile(head_path):
            raise SystemExit(f'checkpoint danger_head introuvable : '
                             f'{head_path}')
        ck = torch.load(head_path, map_location=device, weights_only=False)
        if not isinstance(ck, dict) or 'head' not in ck:
            raise SystemExit(
                f"{head_path} n'a pas de clé 'head' : ce n'est pas un "
                f"checkpoint rl.train_danger_head (danger_head.pt)")
        cfg = ck.get('config', {}) or {}
        hidden = int(cfg.get('hidden', 128))
        channels = int(cfg.get('channels', 256))
        self.head = _DangerHead(channels, hidden).to(device)
        self.head.load_state_dict(ck['head'])
        self.head.eval()
        for parameter in self.head.parameters():
            parameter.requires_grad = False
        self.sl_net = sl_net
        self.device = device
        self.source = ck.get('trunk_source', '?')
        if expected_arch is not None:
            for key in ('channels', 'n_blocks'):
                want, got = (expected_arch.get(key),
                             cfg.get(key, expected_arch.get(key)))
                if want is not None and got is not None \
                        and int(want) != int(got):
                    print(f"[danger] ATTENTION : la tête a été entraînée "
                          f"sur un tronc {key}={got} != policy "
                          f"{key}={want} -> prédictions hors domaine, "
                          f"ré-entraîner avec le BON --sl-discard",
                          flush=True)
        print(f"[danger] tête chargée : {head_path} "
              f"(tronc source {self.source}, caché={hidden})", flush=True)

    @torch.no_grad()
    def probs(self, obs):
        """(B, 279, 34) ou (279, 34) -> (B, 34) probabilités de deal-in."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32),
                            device=self.device)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        features = self.sl_net.trunk(x)
        return torch.sigmoid(self.head(features))


def compose_oracle_observation(obs, oracle, gamma, rng, wt=None, pred=None,
                               danger_channel=False):
    """Concatenate public and Bernoulli-masked oracle features.

    danger_channel=False : comportement historique (283 canaux).
    danger_channel=True  : ajoute 1 canal (34,) :
        wt ET pred fournis   -> gamma=1 : wt ; gamma=0 : pred ; sinon mix
                                Bernoulli par tuile (exact si tirage<gamma).
        wt seul (gamma=1)    -> labels exacts ; pred seul (gamma=0) -> tête.
        ni l'un ni l'autre   -> canal muet (zéros).
    """
    public = np.asarray(obs, dtype=np.float32)
    hidden = np.asarray(oracle, dtype=np.float32)
    if public.shape != (N_CHANNELS, 34):
        raise ValueError(
            f'public observation shape {public.shape}, expected '
            f'({N_CHANNELS}, 34)')
    if hidden.shape != (ORACLE_DIM, 34):
        raise ValueError(
            f'oracle observation shape {hidden.shape}, expected '
            f'({ORACLE_DIM}, 34)')
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f'gamma must be in [0, 1], got {gamma}')

    if gamma == 0.0:
        masked = np.zeros_like(hidden)
    elif gamma == 1.0:
        masked = hidden
    else:
        mask = (rng.random_sample(hidden.shape) < gamma)
        masked = hidden * mask
    parts = [public, masked]
    if danger_channel:
        if wt is None and pred is None:
            row = np.zeros((DANGER_DIM, 34), dtype=np.float32)
        else:
            w = (np.zeros(34, dtype=np.float32) if wt is None
                 else np.asarray(wt, dtype=np.float32).reshape(34))
            p = (np.zeros(34, dtype=np.float32) if pred is None
                 else np.asarray(pred, dtype=np.float32).reshape(34))
            if gamma == 1.0:
                row = w.reshape(DANGER_DIM, 34).copy()
            elif gamma == 0.0:
                row = p.reshape(DANGER_DIM, 34).copy()
            else:
                pick = (rng.random_sample(34) < gamma)
                row = np.where(pick, w, p).reshape(DANGER_DIM,
                                                   34).astype(np.float32)
        parts.append(row)
    return np.concatenate(parts, axis=0)


class OracleCollector(Collector):
    """The learner sees oracle features only when collecting training data."""

    def __init__(self, policy, heads, grp=None, n_envs=8, seed=0,
                 reward_mode='grp', device='cpu', danger_predictor=None):
        super().__init__(policy, heads, grp=grp, n_envs=n_envs, seed=seed,
                         reward_mode=reward_mode, device=device)
        self.oracle_gamma = 1.0
        self.eval_oracle_gamma = 0.0
        self.oracle_rng = np.random.RandomState(seed + 81031)
        self.opp_net = policy.sl_net
        # [plan C] tête danger (DangerPredictor) : canal d'entrée danger.
        self.danger_predictor = danger_predictor

    def set_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.oracle_gamma = gamma

    def set_eval_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.eval_oracle_gamma = gamma

    # ------------------------------------------------------------------ #
    def _danger_arch(self):
        return bool(getattr(self.policy, 'danger_channel', False))

    def _need_danger_labels(self, collect, learner_net):
        """[plan C] les labels wt exacts sont nécessaires quand le canal
        danger est actif (gamma > 0) — train comme éval."""
        if not self._danger_arch() or learner_net != 'policy':
            return False
        gamma = self.oracle_gamma if collect else self.eval_oracle_gamma
        return gamma > 0.0

    def _decide(self, key, reqs, sample, learner_net, sample_opp,
                collect=False, learner_flags=None):
        if key == 'learner':
            gamma = self.oracle_gamma if collect else self.eval_oracle_gamma
            danger = self._danger_arch()
            preds = None
            if danger and self.danger_predictor is not None \
                    and gamma < 1.0:
                preds = self.danger_predictor.probs(
                    np.stack([np.asarray(r['obs'], dtype=np.float32)
                              for r in reqs])).cpu().numpy()
            for i, request in enumerate(reqs):
                if 'oracle' not in request:
                    raise RuntimeError(
                        'simulator request missing oracle observation')
                request['obs'] = compose_oracle_observation(
                    request['obs'], request['oracle'], gamma,
                    self.oracle_rng,
                    wt=request.get('_wt') if gamma > 0.0 else None,
                    pred=(preds[i] if preds is not None else None),
                    danger_channel=danger)
        return super()._decide(
            key, reqs, sample, learner_net, sample_opp, collect=collect,
            learner_flags=learner_flags)
