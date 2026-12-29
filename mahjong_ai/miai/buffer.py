"""Buffer de trajectoires MIAI — adaptation de marvel/buffer.py
(TrajectoryBuffer : accumulateur de rollout + replay cyclique).

Une TRAJECTOIRE = les décisions d'UN siège pendant UNE manche (fragment
papier FTT : frontière d'épisode exacte à chaque nouvelle donne). Champs
paddés à (B, T, ...) avec num_steps réels par trajectoire (pad à gauche,
indices < num_steps valides) :

  tokens        (B,T,K,S)  int16   — grille FieldRecorder (vocab 1628)
  slot_mask     (B,T,K,S)  float16
  head_ids      (B,T)      int8    — 0 discard, 1 riichi, 2 chow, 3 pong, 4 kong
  avail_weights (B,T,34)   float16 — légalité paddée A=34
  avail_probs   (B,T,34)   float16 — probs de collecte (référence du ratio)
  action_taken  (B,T)      int16   — index dans le vecteur paddé
  rewards       (B,T,4)    float32 — paiements par joueur (terminal)
  player_ids    (B,T)      int8    — siège décideur (constant par trajectoire)
  num_steps     (B,)       int32
"""
from __future__ import annotations

import numpy as np
import torch

from mahjong_ai.v2.ftt import K_FIELDS
from mahjong_ai.miai.model import A_MAX, N_PLAYERS

SLOTS = 32                      # S max de la grille (cf. fields.py)

# nom -> (forme_after_(B,T), dtype, valeur_de_remplissage)
FIELD_SPECS = {
    'tokens': ((K_FIELDS, SLOTS), torch.int16, 0),
    'slot_mask': ((K_FIELDS, SLOTS), torch.float16, 0.0),
    'head_ids': ((), torch.int8, 0),
    'avail_weights': ((A_MAX,), torch.float32, 0.0),
    'avail_probs': ((A_MAX,), torch.float32, 0.0),
    'action_taken': ((), torch.int16, 0),
    'rewards': ((N_PLAYERS,), torch.float32, 0.0),
    'player_ids': ((), torch.int8, -1),
}


class TrajectoryBuffer:
    """Replay cyclique de trajectoires (chemin critiqueur de VRPO) et
    accumulateur de rollout (sampler). Stockage sur le device donné
    (marvel VRPOConfig.replay_buffer_device = 'cuda')."""

    def __init__(self, capacity: int, device: str | torch.device,
                 horizon: int):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.T = int(horizon)
        self._allocate(self.capacity)
        self._ptr = 0
        self._size = 0

    def _allocate(self, batch: int) -> None:
        self._storage: dict[str, torch.Tensor] = {
            'num_steps': torch.zeros(batch, dtype=torch.int32,
                                     device=self.device)}
        for name, (tail, dtype, fill) in FIELD_SPECS.items():
            shape = (batch, self.T) + tuple(tail)
            self._storage[name] = torch.full(shape, fill, dtype=dtype,
                                             device=self.device)

    def reset(self) -> None:
        self._allocate(self.capacity)
        self._ptr, self._size = 0, 0

    def add(self, rollout: dict[str, torch.Tensor]) -> None:
        """Insère un batch de trajectoires (dict de tensors (B,T,...)),
        en écrasant les plus anciennes (marvel TrajectoryBuffer.add)."""
        B = int(rollout['num_steps'].shape[0])
        if B > self.capacity:
            raise ValueError(f"batch ({B}) > capacité ({self.capacity})")
        idx = (torch.arange(self._ptr, self._ptr + B,
                            device=self.device) % self.capacity).long()
        for key, value in rollout.items():
            if key not in self._storage:
                raise KeyError(f"champ '{key}' inconnu du buffer")
            self._storage[key][idx] = value.to(self.device)
        self._ptr = int((self._ptr + B) % self.capacity)
        self._size = min(self.capacity, self._size + B)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Tire `batch_size` trajectoires uniformément sans remise."""
        if self._size == 0:
            raise ValueError("buffer vide")
        if batch_size > self._size:
            raise ValueError(f"demande {batch_size} > stocké {self._size}")
        idx = torch.randperm(self._size, device=self.device)[:batch_size]
        return {k: v[idx] for k, v in self._storage.items()}

    def __len__(self) -> int:
        return self._size


def pad_trajectories(trajs: list[dict], horizon: int,
                     device='cpu') -> dict[str, torch.Tensor]:
    """Liste de trajectoires numpy (collector.rollout_games) -> batch paddé.

    Chaque trajectoire expose des tableaux (t_i, ...) par pas réel et
    num_steps = t_i ; le pad aligne à gauche (marvel : indices < num_steps
    valides)."""
    B = len(trajs)
    T = int(horizon)
    out: dict[str, torch.Tensor] = {
        'num_steps': torch.zeros(B, dtype=torch.int32, device=device)}
    for name, (tail, dtype, fill) in FIELD_SPECS.items():
        out[name] = torch.full((B, T) + tuple(tail), fill, dtype=dtype,
                               device=device)
    for b, tr in enumerate(trajs):
        n = int(tr['num_steps'])
        if n > T:
            raise ValueError(f"trajectoire {b} : {n} pas > horizon {T} "
                             "(augmenter --horizon)")
        out['num_steps'][b] = n
        for name, (tail, _dtype, _fill) in FIELD_SPECS.items():
            src = np.asarray(tr[name])
            if src.shape[0] != n:
                raise ValueError(f"trajectoire {b} champ '{name}' : "
                                 f"{src.shape[0]} lignes != num_steps {n}")
            out[name][b, :n] = torch.as_tensor(src).to(out[name].dtype)
    return out


__all__ = ["TrajectoryBuffer", "FIELD_SPECS", "SLOTS", "pad_trajectories"]
