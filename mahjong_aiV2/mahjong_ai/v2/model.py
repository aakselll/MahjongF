"""Modèle V2 : convolution 397 canaux = SL 279 + 118 canaux V2 à zéros.

Principe (philosophie adapt_in_channels du dépôt, appliquée à l'AJOUT) :
le checkpoint 279 charge tel quel ; la seule différence est la première
convolution du tronc, étendue de 279 à 397 canaux d'entrée avec des poids
NULS pour les 118 nouveaux canaux. Au pas 0, la policy V2 est donc
EXACTEMENT la policy SL : nouveaux canaux nuls, tout le reste identique.

V2RLPolicy réplique l'interface de rl2.policy.RLPolicy (même signature
d'act, mêmes têtes d'appels CALL_HEADS, ref figée pour l'ancre KL,
train_blocks) en construisant les réseaux via build_model du dépôt avec
in_channels=397 — hors dépôt (tests locaux), un petit tronc autonome de
recette identique (conv 3×1 → 256, 16 blocs résiduels, tête 1×1) est utilisé.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch

from mahjong_ai.v2.features import N_BASE, V2_IN_CHANNELS

try:                                     # dans le dépôt MahjongF
    from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS as _NC
    assert _NC == N_BASE
    _IN_REPO = True
except Exception:                        # hors dépôt : tronc de recette égale
    _IN_REPO = False

try:
    from mahjong_ai.rl2.policy import CALL_HEADS, masked_logits  # noqa: F401
except Exception:
    CALL_HEADS = ('riichi', 'chow', 'pong', 'kong')
    NEG = -1e4

    def masked_logits(logits, mask, temperature=1.0):
        return logits / temperature + (mask - 1.0) * (-NEG)


def expand_conv1_weight(w: torch.Tensor, n_new: int) -> torch.Tensor:
    """(out, 279, kh, kw) -> (out, 279+n_new, kh, kw), zéros pour les nouveaux
    canaux (l'ordre du registre V2_GROUPS est celui de features.py)."""
    out, n_in, kh, kw = w.shape
    assert n_in == N_BASE, f"conv1 attendu {N_BASE} canaux, reçu {n_in}"
    new = torch.zeros(out, n_in + n_new, kh, kw, dtype=w.dtype)
    new[:, :n_in] = w
    return new


def adapt_weights_279_to_v2(sd: dict) -> dict:
    """state_dict 279 -> state_dict 397. Toutes les entrées sont copiées ;
    seul 'trunk.input_conv.weight' est étendu (zéros sur les canaux V2)."""
    out = {}
    for k, v in sd.items():
        if k.endswith('input_conv.weight') and v.ndim == 4 and v.shape[1] == N_BASE:
            out[k] = expand_conv1_weight(v, V2_IN_CHANNELS - N_BASE)
        else:
            out[k] = v
    return out


def load_state_any_v2(path, device='cpu'):
    """Charge un checkpoint 279 (SL 'model_state_dict' ou RL 'policy') et
    renvoie le state_dict adapté 397 (+ config + checkpoint brut)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck.get('config', {})) if isinstance(ck, dict) else {}
    if 'model_state_dict' in ck:
        sd = dict(ck['model_state_dict'])
    elif 'policy' in ck:
        sd = dict(ck['policy'])
    else:
        raise SystemExit(f"checkpoint inconnu {path}: clés {list(ck)}")
    return adapt_weights_279_to_v2(sd), cfg, ck


# -------------------------------------------------------------- tronc autonome -- #
def _build_fallback_model(kind: str, channels: int = 256, n_blocks: int = 16,
                          binary_hidden: int = 256, in_channels: int = V2_IN_CHANNELS):
    """Tronc autonome de recette identique au dépôt (PDF §2.2) : conv 3×1 →
    channels, n_blocks résiduels (2 conv 3×1 + skip, sans pooling), tête
    défausse conv 1×1 → 34 logits par tuile + moyenne sur les lignes ;
    têtes binaires conv 3×1 → 32 puis FC binary_hidden → 1."""
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0))
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0))
            self.bn2 = nn.BatchNorm2d(channels)

        def forward(self, x):
            y = torch.relu(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            return torch.relu(x + y)

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            # l'obs (B, R, 34) est vue comme image 1 canal (R lignes de
            # caractéristiques, 34 colonnes de tuiles) ; conv 3×1 le long
            # des lignes. Le dépôt, lui, utilise son propre layout via
            # build_model(in_channels=V2_IN_CHANNELS) — l'adaptation de
            # poids (adapt_weights_279_to_v2) est indépendante du layout.
            self.input_conv = nn.Conv2d(1, channels, (3, 1), padding=(1, 0))
            self.bn_in = nn.BatchNorm2d(channels)
            self.blocks = nn.ModuleList(Block() for _ in range(n_blocks))

        def forward(self, x):
            x = torch.relu(self.bn_in(self.input_conv(x)))
            for b in self.blocks:
                x = b(x)
            return x

    class DiscardNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = Trunk()
            self.head = nn.Conv2d(channels, 1, 1)   # 1×1 : réduit 256 -> 1

        def forward(self, obs):                     # (B, R, 34)
            x = obs.unsqueeze(1)                    # (B, 1, R, 34)
            h = self.trunk(x)                       # (B, 256, R, 34)
            return self.head(h).squeeze(1).mean(dim=1)   # (B, 34) logits/tuile

    class BinaryNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = Trunk()
            self.head_conv = nn.Conv2d(channels, 32, (3, 1), padding=(1, 0))
            self.head_fc = nn.Linear(32, 1)

        def forward(self, obs):
            x = obs.unsqueeze(1)
            h = self.trunk(x)                       # (B, 256, R, 34)
            h = torch.relu(self.head_conv(h))       # (B, 32, R, 34)
            h = h.mean(dim=2).mean(dim=2)           # (B, 32)
            return self.head_fc(h).squeeze(-1)

    return DiscardNet() if kind == 'discard' else BinaryNet()


def build_v2_model(kind: str, channels=256, n_blocks=16, binary_hidden=256,
                   in_channels: int = V2_IN_CHANNELS):
    """Réseau V2 ; dans le dépôt, delegue à build_model (mêmes têtes que le
    SL, chargement exact du checkpoint), sinon tronc autonome."""
    if _IN_REPO:
        return build_model(kind, channels=channels, n_blocks=n_blocks,
                           binary_hidden=binary_hidden, in_channels=in_channels)
    return _build_fallback_model(kind, channels, n_blocks, binary_hidden,
                                 in_channels)


# ------------------------------------------------------------------- policy -- #
class V2RLPolicy:
    """Interface-compatible avec rl2.policy.RLPolicy, en 397 canaux.

    * net  : réseau discard V2 (poids = SL 279 adapté, exact au pas 0)
    * ref  : copie figée (ancre KL)
    * calls: {head: {net, ref}} même recette que rl2 (si sl_frozen fourni)
    Obs attendues : (B, 397, 34) — see integrate.augment_req pour produire
    l'obs à partir de l'obs 279 du moteur."""
    def __init__(self, sl_path=None, device='cpu', train_blocks=3,
                 temperature=1.0, init_from=None, sl_frozen=None,
                 call_train_blocks=None, channels=256, n_blocks=16):
        self.device = device
        self.temperature = float(temperature)
        self.arch = {'channels': channels, 'n_blocks': n_blocks}
        self.net = build_v2_model('discard', **self.arch).to(device)
        if sl_path is not None:
            sd, _cfg, _ck = load_state_any_v2(sl_path, device)
            self.net.load_state_dict(sd, strict=False)
        self.ref = copy.deepcopy(self.net)
        for p in self.ref.parameters():
            p.requires_grad = False
        self.ref.eval()
        self.calls = None
        self.train_blocks = int(train_blocks)
        if init_from is not None:
            sd2, _c2, ck2 = load_state_any_v2(init_from, device)
            self.net.load_state_dict(sd2, strict=False)
            cn = ck2.get('call_nets') if isinstance(ck2, dict) else None
            if cn and self.calls:
                for h, csd in cn.items():
                    if h in self.calls:
                        self.calls[h]['net'].load_state_dict(csd)
        self._set_trainable()
        self.net.eval()

    def _set_trainable(self):
        n = len(self.net.trunk.blocks) if hasattr(self.net, 'trunk') else 0
        for p in self.net.parameters():
            p.requires_grad = False
        k = self.train_blocks
        if k < 0:
            for p in self.net.parameters():
                p.requires_grad = True
        else:
            first = max(0, n - k)
            for b in self.net.trunk.blocks[first:]:
                for p in b.parameters():
                    p.requires_grad = True
            for p in self.net.head.parameters():
                p.requires_grad = True
            if n - k <= 0:
                for p in self.net.trunk.input_conv.parameters():
                    p.requires_grad = True
                for p in self.net.trunk.bn_in.parameters():
                    p.requires_grad = True

    def parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def act(self, obs397: np.ndarray, mask, temperature=None):
        """obs397 : (B, 397, 34) numpy ; mask : (B, 34) 0/1. Renvoie
        (actions, log_probs) numpy — même contrat que le collecteur rl2."""
        x = torch.as_tensor(np.asarray(obs397), dtype=torch.float32,
                            device=self.device)
        m = torch.as_tensor(np.asarray(mask), dtype=torch.float32,
                            device=self.device)
        with torch.no_grad():
            logits = masked_logits(self.net(x), m,
                                   temperature or self.temperature)
            probs = torch.softmax(logits, dim=-1)
            logp = torch.log_softmax(logits, dim=-1)
            a = torch.multinomial(probs, 1).squeeze(-1)
        return a.cpu().numpy(), logp.gather(1, a.unsqueeze(-1)).squeeze(1).cpu().numpy()

    def call_logits(self, head: str, obs397: np.ndarray):
        """Logit binaire d'une tête d'appel sur l'obs 397 (tête SL figée si
        non entraînable : même convention que le collector rl2)."""
        net = None if self.calls is None else self.calls.get(head)
        net = net['net'] if net else None
        if net is None:
            net = self._sl_call_net.get(head)
        x = torch.as_tensor(np.asarray(obs397), dtype=torch.float32,
                            device=self.device)
        with torch.no_grad():
            return net(x).cpu().numpy()

    _sl_call_net: dict = {}
