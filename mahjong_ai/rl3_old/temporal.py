"""Fenêtre temporelle d'événements façon Mikiri + tête de valeur par bins.

Ce que le CNN Suphx perd (et que mikiri garde) : l'ORDRE. L'encodage en 279
canaux résume les rivières en compteurs « n copies » par tuile — la
succession des défausses (qui a défaussé quoi APRÈS quel riichi, quel ordre
de tuiles avant un kan...) est perdue (README, « deviations » #4). Mikiri,
elle, lit la partie comme une fenêtre d'événements avec cache KV temporel.

Ici, l'analogo à échelle du dépôt : un encodeur de séquences léger
(embedding + conv1D causale sur les ~24 dernières défausses de chaque
siège), entraîné UNIQUEMENT sur des cibles denses et sans bruit de chance —

    * `vr` : distribution du PAIEMENT BRUT de la manche par bins
      (l'analogue de la tête `outcome_value_probs` de mikiri : une valeur
      par bins, pas un scalaire), cible = paiements bruts de la manche,
      disponibles pour chaque décision sans bruit de chance futur ;
    * la valeur espérée E[paiement] prédite par cette tête devient FEATURE
      de baseline ridge : fonction de l'état (fenêtre d'événements publics
      avant la décision), jamais de l'action -> sans biais (même argument
      que les features danger [T2] et GRP [T2]).

Rôle des gradients : le SeqEncoder est un réseau PARALLÈLE (side network).
Il ne reçoit jamais le gradient PPO ni le gradient auxiliaire des blocs rep,
et n'INJECTE RIEN dans la policy : la policy reste EXACTEMENT le SL au pas 0
et son export rl2 est inchangé. Son savoir atteint l'apprentissage par la
baseline (estimation d'état plus riche) et par la métrique vr (ce que la
séquence prédit du paiement).

Unité : capture AVANT l'action, depuis l'état réel du simulateur
(round_env._discard_hist : rivières ordonnées, cinqs rouges ramenés à leur
type de base).
"""
import numpy as np
import torch
import torch.nn as nn

from mahjong_ai.envs.suphx_features import RED_TYPES

SEQ_L = 24                # dernières défausses par siège
SEQ_PAD = 34              # 0-33 tuiles, 34 = pas de tuile
SEQ_VOCAB = 35
_VR_BINS = 33             # support [-32, +32] pas de 2 (unité moteur)
_VR_LO, _VR_HI = -32.0, 32.0
VR_BIN_CENTERS = np.linspace(_VR_LO, _VR_HI, _VR_BINS)
MIN_VR = 50               # échantillons min pour un gain vr défini
_EMA = 0.9

_RED_BASE = {34 + k: base for k, base in enumerate(RED_TYPES)}
_N_TILES = 34


def capture_seq(renv):
    """(4, SEQ_L) uint8 : dernières défausses de chaque siège, de la plus
    ancienne à la plus récente (PAD à gauche). Les entrées de
    round_env._discard_hist sont des (tuile, tsumogiri) ; cinqs rouges
    (34/35/36) ramenés au type de base (5m/5p/5s)."""
    out = np.full((4, SEQ_L), SEQ_PAD, np.uint8)
    for s in range(4):
        vals = []
        for e in renv._discard_hist[s][-SEQ_L:]:
            t = int(e[0]) if isinstance(e, (tuple, list)) else int(e)
            if t >= _N_TILES:
                t = _RED_BASE.get(t, t - _N_TILES)
            vals.append(min(max(t, 0), 33))
        if vals:
            out[s, SEQ_L - len(vals):] = vals
    return out


def vr_target(G):
    """Retour de manche -> index de bin + poids pour le label doux (two-hot
    par interpolation linéaire entre bins adjacents)."""
    x = float(np.clip(float(G), _VR_LO, _VR_HI))
    pos = (x - _VR_LO) / ((_VR_HI - _VR_LO) / (_VR_BINS - 1))
    i0 = int(np.floor(pos))
    i0 = max(0, min(_VR_BINS - 2, i0))
    w = pos - i0
    return i0, min(max(w, 0.0), 1.0)


class SeqEncoder(nn.Module):
    """Embedding + conv1D par siège, pooling masqué -> vecteur (B, dim)."""

    def __init__(self, dim=64, channels=64, kernel=5):
        super().__init__()
        self.emb = nn.Embedding(SEQ_VOCAB, 32, padding_idx=SEQ_PAD)
        self.conv = nn.Conv1d(32, channels, kernel, padding=kernel // 2)
        self.act = nn.ReLU()
        self.fc = nn.Linear(2 * channels * 4, dim)   # 4 sièges concaténés

    def _one_seat(self, seq):
        """seq (B, L) long -> (B, 2*channels)."""
        m = (seq != SEQ_PAD).float()
        h = self.act(self.conv(self.emb(seq).transpose(1, 2)))   # (B,C,L)
        total = m.sum(-1, keepdim=True).clamp_min(1.0)
        mean = (h * m.unsqueeze(1)).sum(-1) / total
        hneg = h.masked_fill(m.unsqueeze(1) < 0.5, -1e9)
        mx = hneg.max(-1).values
        has = (m.sum(-1, keepdim=True) > 0)
        mx = torch.where(has, mx, torch.zeros_like(mx))   # siège sans défausse
        return torch.cat([mean, mx], dim=-1)

    def forward(self, seq):
        """seq (B, 4, L) uint8/long -> (B, dim)."""
        parts = [self._one_seat(seq[:, s, :].long()) for s in range(4)]
        return self.fc(torch.cat(parts, dim=-1))


class ValueBinsHead(nn.Module):
    """Distribution du paiement de manche par bins (façon outcome mikiri)."""

    def __init__(self, dim=64, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, _VR_BINS))
        self.register_buffer('prior', torch.full((_VR_BINS,), float('nan')))

    def forward(self, e):
        return self.net(e)

    @torch.no_grad()
    def expected_value(self, logits):
        p = torch.softmax(logits, -1)
        c = torch.as_tensor(VR_BIN_CENTERS, dtype=p.dtype, device=p.device)
        return (p * c).sum(-1)


class SideHeads(nn.Module):
    """SeqEncoder + tête vr : le réseau parallèle « fenêtre temporelle »."""

    def __init__(self, dim=64, channels=64):
        super().__init__()
        self.encoder = SeqEncoder(dim=dim, channels=channels)
        self.vr = ValueBinsHead(dim=dim)
        self.dim = dim

    def forward(self, seq):
        e = self.encoder(seq)
        logits = self.vr(e)
        return {'logits': logits,
                'value': self.vr.expected_value(logits)}

    def config(self):
        return {'dim': self.dim, 'seq_l': SEQ_L, 'vr_bins': _VR_BINS}


# ------------------------------------------------------------------ #
def _soft_target(G):
    """(B, _VR_BINS) label doux two-hot depuis les retours G (n,)."""
    y = torch.zeros(len(G), _VR_BINS)
    for i, g in enumerate(G):
        i0, w = vr_target(g)
        y[i, i0] += 1.0 - w
        y[i, i0 + 1] += w
    return y


def prior_vr_loss(y):
    """Perte du prédicteur constant : histogramme EMA des batchs PRÉCÉDENTS
    (hors-échantillon, comme les priors des têtes auxiliaires rl2)."""
    hist = y.sum(0)
    tot = hist.sum()
    if tot <= 0:
        return float('nan')
    q = (hist / tot).clamp(1e-4, 1.0)
    return float(-(y * torch.log(q)).sum(-1).mean())


def measure_side_gain(side, batch, device, max_n=2048):
    """Gain vr hors-échantillon sur le batch FRAIS (avant entraînement) :
    1 - CE/prior_CE ; NaN si trop peu d'échantillons (pas de seq capturée)."""
    seq = batch.get('seq')
    if seq is None:
        return float('nan')
    valid = np.nonzero(batch.get('seq_valid', np.ones(len(seq), bool)))[0]
    if len(valid) < MIN_VR:
        return float('nan')
    if len(valid) > max_n:
        valid = np.random.RandomState(0).choice(valid, max_n, replace=False)
    x = torch.as_tensor(seq[valid]).long().to(device)
    G = torch.as_tensor(np.asarray(batch['G'][valid], np.float32))
    y = _soft_target(G)
    with torch.no_grad():
        logits = side.vr(side.encoder(x))
        ce = float(-(y.to(device) * torch.log_softmax(logits, -1))
                   .sum(-1).mean())
    prior = prior_vr_loss(y)
    hist = y.sum(0)
    buf = side.vr.prior
    q = (hist / hist.sum()).to(buf.device)
    buf.copy_(q if torch.isnan(buf).any()
              else _EMA * buf + (1 - _EMA) * q)
    if prior != prior:
        return float('nan')
    return 1.0 - ce / max(prior, 1e-8)


def side_update(side, opt, batch, device, weight=1.0, minibatch=1024,
                epochs=1, grad_clip=1.0):
    """Une étape supervisée du réseau parallèle (encoder + tête vr).

    Jamais de gradient vers la policy : seuls side.parameters() sont
    optimisés, et la perte ne lit que batch['seq'] / batch['G'].
    """
    seq = batch.get('seq')
    if seq is None:
        return None
    valid = np.nonzero(batch.get('seq_valid', np.ones(len(seq), bool)))[0]
    if len(valid) < MIN_VR:
        return {'gain': float('nan'), 'steps': 0, 'loss': 0.0}
    gain = measure_side_gain(side, batch, device)
    n = len(valid)
    hist = []
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for s in range(0, n, minibatch):
            ii = valid[perm[s:s + minibatch]]
            x = torch.as_tensor(seq[ii]).long().to(device)
            G = torch.as_tensor(np.asarray(batch['G'][ii], np.float32))
            y = _soft_target(G).to(device)
            logits = side.vr(side.encoder(x))
            loss = weight * (-(y * torch.log_softmax(logits, -1))
                             .sum(-1).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(side.parameters(), grad_clip)
            opt.step()
            hist.append(float(loss.detach()))
    return {'gain': gain, 'steps': len(hist),
            'loss': float(np.mean(hist)) if hist else 0.0}
