"""
SuphxUnified : UN tronc partage + des BLOCS DEDIES par tete.

    x (C,34) -> input_conv + bn  ->  [ n_shared blocs partages ]      <- tronc commun
                                         |
          +----------+----------+---------+----------+
          |          |          |         |          |
       tower_d    tower_r    tower_c   tower_p    tower_k   <- blocs dedies (D_h blocs)
          |          |          |         |          |
        head_d     head_r     head_c    head_p     head_k    <- memes tetes que SuphxModel

Pourquoi :
  * Le tronc partage apprend des representations communes (lecture de main,
    surete, vitesse...) a partir de TOUTES les decisions : les tetes rares
    (kong, chow) en profitent.
  * Les blocs dedies laissent a chaque decision son propre "sommet" : c'est
    la que le RL de discard peut deriver sans toucher aux autres tetes.

COMPATIBILITE TOTALE avec le reste du depot :
  Pour une tete h, le chemin  tronc partage -> blocs dedies de h -> tete h
  est EXACTEMENT un SuphxModel(h, n_blocks = n_shared + D_h).
  `export_head(h)` renvoie donc un state_dict chargeable tel quel par
  build_model(h, channels, n_blocks=n_shared+D_h, binary_hidden) :
  oracle_agent, rl2 (--train-blocks D_h), sniffer, eval... marchent sans
  aucune modification.
"""
import torch
import torch.nn as nn

from mahjong_ai.agents.suphx_cnn import (
    ResidualBlock, SuphxTrunk, DiscardHead, BinaryHead, N_CHANNELS,
)

HEADS = ['discard', 'riichi', 'chow', 'pong', 'kong']
HEAD_N_OUT = {'discard': 34, 'riichi': 2, 'chow': 4, 'pong': 2, 'kong': 2}

DEFAULT_DEDICATED = {'discard': 4, 'riichi': 2, 'chow': 2, 'pong': 2,
                     'kong': 2}


class SuphxUnified(nn.Module):
    def __init__(self, in_channels=N_CHANNELS, channels=256, n_shared=12,
                 dedicated=None, binary_hidden=256):
        super().__init__()
        ded = dict(DEFAULT_DEDICATED)
        if dedicated:
            ded.update(dedicated)
        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.n_shared = int(n_shared)
        self.dedicated = {h: int(ded[h]) for h in HEADS}
        self.binary_hidden = int(binary_hidden)

        self.trunk = SuphxTrunk(in_channels, channels, n_shared)
        self.towers = nn.ModuleDict({
            h: nn.ModuleList([ResidualBlock(channels)
                              for _ in range(self.dedicated[h])])
            for h in HEADS})
        self.heads = nn.ModuleDict({
            h: (DiscardHead(channels) if h == 'discard' else
                BinaryHead(channels, n_out=HEAD_N_OUT[h], mid_channels=32,
                           hidden=binary_hidden, n_fc=2))
            for h in HEADS})

    # ------------------------------------------------------------------ #
    def config(self):
        return {'in_channels': self.in_channels, 'channels': self.channels,
                'n_shared': self.n_shared, 'dedicated': dict(self.dedicated),
                'binary_hidden': self.binary_hidden}

    @classmethod
    def from_config(cls, cfg):
        return cls(in_channels=cfg['in_channels'], channels=cfg['channels'],
                   n_shared=cfg['n_shared'], dedicated=cfg['dedicated'],
                   binary_hidden=cfg['binary_hidden'])

    def path_blocks(self, head):
        """Nombre de blocs residuels du chemin de `head` (= n_blocks exporte)."""
        return self.n_shared + self.dedicated[head]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _bchw(x):
        return x.unsqueeze(-1) if x.dim() == 3 else x

    def forward_head(self, x, head):
        """x : (B, C, 34) -> logits de `head`."""
        h = self.trunk(self._bchw(x))
        for b in self.towers[head]:
            h = b(h)
        return self.heads[head](h)

    def forward_mixed(self, x, head_ids):
        """Batch MIXTE : un seul passage dans le tronc partage, puis chaque
        sous-batch passe dans sa tour dediee.

        head_ids : LongTensor (B,), indice dans HEADS.
        Retourne {head: (idx, logits)} pour les tetes presentes.
        """
        h = self.trunk(self._bchw(x))
        out = {}
        for k, name in enumerate(HEADS):
            idx = (head_ids == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            z = h[idx]
            for b in self.towers[name]:
                z = b(z)
            out[name] = (idx, self.heads[name](z))
        return out

    # ------------------------------------------------------------------ #
    def export_head(self, head):
        """(state_dict, config) d'un SuphxModel(head) equivalent."""
        sd = {}
        for k, v in self.trunk.state_dict().items():
            sd['trunk.' + k] = v.detach().cpu().clone()
        s = self.n_shared
        for j, blk in enumerate(self.towers[head]):
            for k, v in blk.state_dict().items():
                sd[f'trunk.blocks.{s + j}.{k}'] = v.detach().cpu().clone()
        for k, v in self.heads[head].state_dict().items():
            sd['head.' + k] = v.detach().cpu().clone()
        cfg = {'channels': self.channels,
               'n_blocks': self.path_blocks(head),
               'binary_hidden': self.binary_hidden,
               'in_channels': self.in_channels,
               'unified': {'n_shared': self.n_shared,
                           'n_dedicated': self.dedicated[head]}}
        return sd, cfg

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
