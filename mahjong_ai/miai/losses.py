"""Pertes VRPO — port fidèle de marvel/training/losses.py.

  * compute_clipped_pg_loss : surrogate PPO clippé (ratio vs probs de
    collecte), normalisation z-score de l'avantage par mini-batch,
    régulariseur KL(pi_new || uniforme_sur_les_actions_légales) — la
    « pénalité KL inverse » du papier FTT (zero-forcing : maintient le
    support sur toutes les actions légales, crucial en régime de petit
    échantillon) ;
  * compute_qvalue_loss : Huber(delta=10) du Q prédit vs cibles Q_lambda
    (optimisée) et Q_td1 (journalisée).

Adaptation unique : vecteur d'actions paddé A=34 (candidats d'appel dans
les slots 0..3, probs exactement nulles ailleurs — les masques rendent
toutes les formules verbatim).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ClippedPGLossOutput:
    pg_loss_mean: torch.Tensor
    clip_frac: torch.Tensor
    kl_unif_mean: torch.Tensor
    kl_ref_mean: torch.Tensor
    adv_mean: torch.Tensor
    adv_std: torch.Tensor


@dataclass(frozen=True)
class QValueLossOutput:
    qv_lbd_loss_mean: torch.Tensor
    qv_td1_loss_mean: torch.Tensor


def compute_clipped_pg_loss(rollout: dict, *, clip_coef: float,
                            avail_probs_new: torch.Tensor,
                            player_advantage: torch.Tensor
                            ) -> ClippedPGLossOutput:
    """Surrogate PPO clippé + KL inverse, lignes valides du siège décideur.

    rollout['avail_probs'] : probs de COLLECTE (référence du ratio) ;
    avail_probs_new        : probs ACTUELLES de l'agent (B,T,34) ;
    player_advantage       : (B,T) avantage GAE du décideur."""
    player_ids = rollout['player_ids']
    num_steps = rollout['num_steps']
    action_taken = rollout['action_taken'].to(dtype=torch.long)
    avail_weights = rollout['avail_weights']
    avail_probs_ref = rollout['avail_probs'].to(dtype=avail_probs_new.dtype)

    B, T = player_ids.shape
    if avail_probs_new.shape[:2] != (B, T):
        raise ValueError("avail_probs_new doit débuter par (B,T)")
    if avail_probs_ref.shape != avail_probs_new.shape:
        raise ValueError("avail_probs_ref et avail_probs_new doivent avoir "
                         "la même forme")
    if player_advantage.shape != (B, T):
        raise ValueError(f"player_advantage doit être ({B},{T})")
    if action_taken.shape != (B, T):
        raise ValueError("action_taken doit être (B,T)")

    A = avail_probs_new.shape[-1]
    if avail_weights.shape != (B, T, A):
        raise ValueError(f"avail_weights doit être ({B},{T},{A})")

    device = player_ids.device
    time_range = torch.arange(T, device=device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    player_mask = history_mask & (player_ids >= 0)

    batch_idx = torch.arange(B, device=device).unsqueeze(1)
    time_idx = torch.arange(T, device=device).unsqueeze(0)
    action_prob_new = avail_probs_new[batch_idx, time_idx, action_taken]
    action_prob_ref = avail_probs_ref[batch_idx, time_idx, action_taken]

    avail_probs_unif = (avail_weights /
                        avail_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8))

    flat_mask = player_mask.reshape(-1)
    mask_probs_new = avail_probs_new.reshape(-1, A)[flat_mask]
    mask_probs_ref = avail_probs_ref.reshape(-1, A)[flat_mask]
    mask_probs_unif = avail_probs_unif.reshape(-1, A)[flat_mask]
    mask_prob_ref_a = action_prob_ref.reshape(-1)[flat_mask]
    mask_prob_new_a = action_prob_new.reshape(-1)[flat_mask]

    # clamp 1e-12 : une prob légale stockée en faible précision pourrait
    # s'arrondir à 0 (log(0) = -inf -> ratio NaN) ; marvel stocke float32,
    # le clamp reste un garde-fou sans effet numérique normal.
    mask_logprob_ref = mask_prob_ref_a.clamp_min(1e-12).log()
    mask_logprob_new = mask_prob_new_a.clamp_min(1e-12).log()
    mask_logratio = mask_logprob_new - mask_logprob_ref
    mask_ratio = mask_logratio.exp()

    eps = 1e-9
    mask_probs_new_safe = mask_probs_new + eps
    mask_kl_unif = (
        mask_probs_new_safe
        * (mask_probs_new_safe.log() - (mask_probs_unif + eps).log())
    ).sum(dim=-1)

    mask_kl_ref = (
        mask_probs_new_safe
        * (mask_probs_new_safe.log() - (mask_probs_ref + eps).log())
    ).sum(dim=-1)

    kl_unif_mean = mask_kl_unif.mean()
    kl_ref_mean = mask_kl_ref.mean()

    mask_clipped = (mask_ratio - 1.0).abs() > clip_coef
    clip_frac = mask_clipped.float().mean()

    mask_adv = player_advantage.reshape(-1)[flat_mask]
    adv_mean = mask_adv.mean()
    adv_std = mask_adv.std()
    mask_adv = (mask_adv - adv_mean) / (adv_std + 1e-8)

    pg_loss1 = -mask_adv * mask_ratio
    pg_loss2 = -mask_adv * torch.clamp(mask_ratio, 1.0 - clip_coef,
                                       1.0 + clip_coef)
    pg_loss_mean = torch.max(pg_loss1, pg_loss2).mean()

    return ClippedPGLossOutput(pg_loss_mean=pg_loss_mean,
                               clip_frac=clip_frac,
                               kl_unif_mean=kl_unif_mean,
                               kl_ref_mean=kl_ref_mean,
                               adv_mean=adv_mean, adv_std=adv_std)


def compute_qvalue_loss(rollout: dict, state_qvalues: torch.Tensor, *,
                        qvalue_lbd_true: torch.Tensor,
                        qvalue_td1_true: torch.Tensor,
                        huber_delta: float = 10.0) -> QValueLossOutput:
    """Huber(delta=10) Q prédit (à l'action prise) vs cibles Q_lambda /
    Q_td1, sur toutes les lignes valides (décideur >= 0)."""
    num_steps = rollout['num_steps']
    player_ids = rollout['player_ids']
    action_taken = rollout['action_taken'].to(dtype=torch.long)

    B, T = player_ids.shape
    if state_qvalues.shape[:2] != (B, T):
        raise ValueError("qvalues doit débuter par (B,T)")
    if action_taken.shape != (B, T):
        raise ValueError("action_taken doit être (B,T)")

    P = state_qvalues.shape[-1]
    if qvalue_lbd_true.shape != (B, T, P):
        raise ValueError(f"qvalue_lbd_true doit être ({B},{T},{P})")
    if qvalue_td1_true.shape != (B, T, P):
        raise ValueError(f"qvalue_td1_true doit être ({B},{T},{P})")

    action_index = action_taken.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, P)
    qvalue_pred = state_qvalues.gather(dim=2, index=action_index).squeeze(2)

    device = player_ids.device
    time_range = torch.arange(T, device=device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    # décideurs (>= 0) uniquement
    train_mask = history_mask & (player_ids >= 0)

    flat_mask = train_mask.reshape(-1)
    mask_q_pred = qvalue_pred.reshape(-1, P)[flat_mask]
    mask_q_lbd = qvalue_lbd_true.reshape(-1, P)[flat_mask]
    mask_q_td1 = qvalue_td1_true.reshape(-1, P)[flat_mask]
    qv_lbd = F.huber_loss(mask_q_pred, mask_q_lbd, reduction='mean',
                          delta=huber_delta)
    qv_td1 = F.huber_loss(mask_q_pred, mask_q_td1, reduction='mean',
                          delta=huber_delta)
    return QValueLossOutput(qv_lbd_loss_mean=qv_lbd,
                            qv_td1_loss_mean=qv_td1)


__all__ = ["ClippedPGLossOutput", "QValueLossOutput",
           "compute_clipped_pg_loss", "compute_qvalue_loss"]
