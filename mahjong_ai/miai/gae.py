"""GAE sur Q-values (critiqueur central) — port fidèle de
marvel/training/gae.py::compute_gae_from_qvalue, adapté au vecteur paddé
A=34 de MIAI (les candidats d'appel occupent les slots 0..3).

  V_pi(s)      = E_a[ Q(s,a,p) ]          (probs de la policy courante)
  Q_td1(s,a,p) = somme des paiements futurs de p (bootstrappé par V)
  Q_lbd(s,a,p) = TD(lambda) via les erreurs accumulées
  A(s,a,p)     = Q_lbd - V_pi             (advantage du joueur décideur)

gamma=1.0 (récompense terminale non escomptée, papier FTT), lambda=0.95.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GAEFromQOutput:
    player_advantage: torch.Tensor   # (B, T)
    qvalue_lbd_true: torch.Tensor    # (B, T, P)
    qvalue_td1_true: torch.Tensor    # (B, T, P)


def compute_gae_from_qvalue(rollout: dict, state_qvalues: torch.Tensor, *,
                            avail_probs_new: torch.Tensor | None = None,
                            discount_gamma: float = 1.0,
                            gae_lambda: float = 0.95) -> GAEFromQOutput:
    """rollout : dict avec num_steps (B,), player_ids (B,T), rewards (B,T,P),
    action_taken (B,T). state_qvalues : (B,T,34,P) paddé (appels dans les
    slots 0..3, -1e4 hors candidats). avail_probs_new : (B,T,34) — probs de
    la policy COURANTE (recalculées pendant l'époque PG) ; par défaut les
    probs de collecte."""
    num_steps = rollout['num_steps']
    player_ids = rollout['player_ids']
    rewards = rollout['rewards'].to(dtype=state_qvalues.dtype)
    action_taken = rollout['action_taken'].to(dtype=torch.long)
    if avail_probs_new is None:
        avail_probs_new = rollout['avail_probs']
    avail_probs_new = avail_probs_new.to(dtype=state_qvalues.dtype)

    B, T = player_ids.shape
    if state_qvalues.shape[:2] != (B, T):
        raise ValueError(f"qvalues doit débuter par (B,T)=({B},{T}) ; "
                         f"{tuple(state_qvalues.shape)}")
    if avail_probs_new.shape[:2] != (B, T):
        raise ValueError("probs nouvelles doivent débuter par (B,T)")
    if action_taken.shape != (B, T):
        raise ValueError("action_taken doit être (B,T)")

    A = avail_probs_new.shape[-1]
    if state_qvalues.shape[2] != A:
        raise ValueError(f"dim action des qvalues ({state_qvalues.shape[2]}) "
                         f"!= A des probs ({A})")
    P = rewards.shape[-1]
    if state_qvalues.shape[-1] != P:
        raise ValueError(f"dim joueur des qvalues ({state_qvalues.shape[-1]}) "
                         f"!= P des rewards ({P})")

    device = player_ids.device
    time_range = torch.arange(T, device=device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    history_mask_f = history_mask.to(state_qvalues.dtype).unsqueeze(-1)

    # V_pi(s_t, p) = somme sur les candidats légaux (probs nulles ailleurs)
    value = (state_qvalues * avail_probs_new.unsqueeze(-1)).sum(dim=2)
    value = value * history_mask_f

    # Q(s_t, a_t, p) — action_taken indexe le vecteur paddé A=34
    action_index = action_taken.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, P)
    qvalue_pred = state_qvalues.gather(dim=2, index=action_index).squeeze(2)
    qvalue_pred = qvalue_pred * history_mask_f

    rewards = rewards * history_mask_f
    next_qvalue = torch.zeros(B, P, device=device, dtype=state_qvalues.dtype)
    next_qerror = torch.zeros(B, P, device=device, dtype=state_qvalues.dtype)
    qvalue_lbd_true = torch.zeros(B, T, P, device=device,
                                  dtype=state_qvalues.dtype)
    qvalue_td1_true = torch.zeros(B, T, P, device=device,
                                  dtype=state_qvalues.dtype)

    for t in range(T - 1, -1, -1):
        next_qvalue = next_qvalue * discount_gamma + rewards[:, t]
        next_qerror = next_qerror * discount_gamma

        qvalue_td1_true[:, t] = next_qvalue

        delta = next_qvalue - qvalue_pred[:, t]
        next_qerror = delta + next_qerror * gae_lambda
        qvalue_lbd_true[:, t] = qvalue_pred[:, t] + next_qerror

        next_qvalue = value[:, t]

    advantages = qvalue_lbd_true - value
    player_mask = history_mask & (player_ids >= 0)
    acting_players = player_ids.clamp(min=0).long()
    player_advantage = advantages.gather(
        dim=2, index=acting_players.unsqueeze(-1)).squeeze(-1)
    player_advantage = player_advantage * player_mask.to(
        player_advantage.dtype)

    return GAEFromQOutput(player_advantage=player_advantage,
                          qvalue_lbd_true=qvalue_lbd_true,
                          qvalue_td1_true=qvalue_td1_true)


__all__ = ["GAEFromQOutput", "compute_gae_from_qvalue"]
