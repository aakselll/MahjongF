"""Optimiseurs MIAI : port fidèle de marvel/optim (AtaraxosAI/doudizhu,
référence d'entraînement du papier FTT arXiv 2611.35759, dont MIAI/mikiri
reprend la recette).

  * Muon  : momentum orthogonalisé Newton-Schulz pour les matrices (poids
    >= 2D hors embeddings/normes), weight decay découplé, orthogonalisation
    groupée par forme ;
  * AdamW : pour embeddings, têtes, biais et normes ;
  * MultiOptimizer : façade muon+adamw ;
  * ExponentialMovingAverageUpdater : modèle fusionné EMA pour
    évaluation/export (papier FTT : beta 0.999) ;
  * apply_learning_rate : schedules par itération.

Porté depuis marvel/optim/muon.py et marvel/optim/common.py (licence MIT).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Optional, Tuple

import torch
from torch.optim import Optimizer


# ------------------------------------------------------------- Newton-Schulz -- #
def _newton_schulz_5(G: torch.Tensor, *, steps: int = 5, eps: float = 1e-7,
                     coeffs: Tuple[float, float, float] = (3.4445, -4.7750,
                                                           2.0315),
                     cast_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Itération quintique Newton-Schulz : G -> U V^T (polar approx). 2D."""
    if G.ndim != 2:
        raise ValueError(f"newton-schulz attend un tenseur 2D, {tuple(G.shape)}")
    a, b, c = coeffs
    X = G.to(dtype=cast_dtype)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.t()
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + (B @ X)
    if transposed:
        X = X.t()
    return X


def _newton_schulz_5_batched(G: torch.Tensor, *, steps: int = 5,
                             eps: float = 1e-7,
                             coeffs: Tuple[float, float, float] =
                             (3.4445, -4.7750, 2.0315),
                             cast_dtype: torch.dtype = torch.float32
                             ) -> torch.Tensor:
    """Variante batchée [N, M, K] (gain de kernels pour petites matrices)."""
    if G.ndim != 3:
        raise ValueError(f"newton-schulz batché attend [N,M,K], {tuple(G.shape)}")
    a, b, c = coeffs
    X = G.to(dtype=cast_dtype)
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-1, -2)
        transposed = True
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-1, -2)
        B = b * A + c * (A @ A)
        X = a * X + (B @ X)
    if transposed:
        X = X.transpose(-1, -2)
    return X


def _as_2d(p: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor,
                                                      Callable[[torch.Tensor],
                                                               torch.Tensor]]:
    """Poids -> matrice 2D compatible Muon (conv (out,in,kh,kw) -> aplati)."""
    if p.ndim < 2:
        raise ValueError(f"Muon exige ndim>=2 (reçu ndim={p.ndim})")
    if p.ndim == 2:
        return t, lambda x: x
    out_dim = p.size(0)
    return t.reshape(out_dim, -1), lambda x: x.reshape_as(p)


def _muon_scale_factor(out_dim: int, in_dim: int, *, adjust_lr_fn: str,
                       adamw_beta1: float = 0.9) -> float:
    """Échelle de mise à jour : 'match_rms_adamw' (recette marvel) aligne le
    RMS de Muon sur AdamW -> partage des lr."""
    if adjust_lr_fn == "original":
        return math.sqrt(float(out_dim) / float(in_dim))
    if adjust_lr_fn == "match_rms_adamw":
        return (math.sqrt(float(max(out_dim, in_dim)))
                * math.sqrt((1.0 - adamw_beta1) / (1.0 + adamw_beta1)))
    raise ValueError(f"adjust_lr_fn inconnu: {adjust_lr_fn!r}")


class Muon(Optimizer):
    """Muon (MomentUm Orthogonalized by Newton-Schulz) pour les matrices.

    Réservé aux poids cachés (ndim>=2) ; embeddings / têtes / biais / normes
    -> AdamW. Weight decay découplé p *= (1 - lr*wd). Momentum EMA
    m <- beta*m + (1-beta)*g, Nesterov par défaut.
    """

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float = 0.02,
                 momentum: float = 0.95, weight_decay: float = 0.0,
                 nesterov: bool = True, ns_steps: int = 5,
                 ns_coefficients: Tuple[float, float, float] =
                 (3.4445, -4.7750, 2.0315),
                 eps: float = 1e-7, adjust_lr_fn: str = "match_rms_adamw",
                 adamw_beta1_for_rms_match: float = 0.9,
                 grad_none_as_zero: bool = False,
                 cast_dtype: torch.dtype = torch.float32,
                 batch_by_shape: bool = True) -> None:
        if lr < 0:
            raise ValueError(f"lr invalide: {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum invalide: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay invalide: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps invalide: {ns_steps}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        nesterov=nesterov, ns_steps=ns_steps,
                        ns_coefficients=ns_coefficients, eps=eps,
                        adjust_lr_fn=adjust_lr_fn,
                        adamw_beta1_for_rms_match=adamw_beta1_for_rms_match,
                        grad_none_as_zero=grad_none_as_zero,
                        cast_dtype=cast_dtype, batch_by_shape=batch_by_shape)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Optional[Any]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta: float = group["momentum"]
            wd: float = group["weight_decay"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            ns_coeffs: Tuple[float, float, float] = group["ns_coefficients"]
            eps: float = group["eps"]
            adjust_lr_fn: str = group["adjust_lr_fn"]
            b1: float = group["adamw_beta1_for_rms_match"]
            grad_none_as_zero: bool = group["grad_none_as_zero"]
            cast_dtype: torch.dtype = group["cast_dtype"]
            batch_by_shape: bool = group["batch_by_shape"]

            if not batch_by_shape:
                for p in group["params"]:
                    grad = (torch.zeros_like(p) if p.grad is None
                            and grad_none_as_zero else p.grad)
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError("Muon ne supporte pas les grads "
                                           "creux.")
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    m = state["momentum_buffer"]
                    m.lerp_(grad, 1.0 - beta)
                    update = torch.lerp(grad, m, beta) if nesterov else m
                    upd2d, unflatten = _as_2d(p, update)
                    out_dim, in_dim = int(upd2d.size(0)), int(upd2d.size(1))
                    orth2d = _newton_schulz_5(
                        upd2d, steps=ns_steps, eps=eps, coeffs=ns_coeffs,
                        cast_dtype=cast_dtype).to(dtype=p.dtype)
                    scale = _muon_scale_factor(out_dim, in_dim,
                                               adjust_lr_fn=adjust_lr_fn,
                                               adamw_beta1=b1)
                    p.add_(unflatten(orth2d * scale),
                           alpha=-(lr * float(getattr(p, "lr_mul", 1.0))))
                continue

            # Chemin batché : matrices groupées par forme canonique 2D.
            batches: dict[tuple[int, int], dict[str, Any]] = {}
            for p in group["params"]:
                grad = (torch.zeros_like(p) if p.grad is None
                        and grad_none_as_zero else p.grad)
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon ne supporte pas les grads creux.")
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                m = state["momentum_buffer"]
                m.lerp_(grad, 1.0 - beta)
                update = torch.lerp(grad, m, beta) if nesterov else m
                upd2d, unflatten = _as_2d(p, update)
                out_dim, in_dim = int(upd2d.size(0)), int(upd2d.size(1))
                canonical, transposed = upd2d, False
                if out_dim > in_dim:
                    canonical, transposed = upd2d.t(), True
                key = (int(canonical.size(0)), int(canonical.size(1)))
                entry = batches.setdefault(key, {"tensors": [], "metas": []})
                entry["tensors"].append(canonical)
                entry["metas"].append((p, unflatten, transposed, out_dim,
                                       in_dim,
                                       float(getattr(p, "lr_mul", 1.0)),
                                       p.dtype))

            for entry in batches.values():
                tensors, metas = entry["tensors"], entry["metas"]
                if not tensors:
                    continue
                if len(tensors) == 1:
                    p, unflatten, transposed, out_dim, in_dim, lr_mul, \
                        param_dtype = metas[0]
                    orth2d = _newton_schulz_5(
                        tensors[0], steps=ns_steps, eps=eps, coeffs=ns_coeffs,
                        cast_dtype=cast_dtype).to(dtype=param_dtype)
                    if transposed:
                        orth2d = orth2d.t()
                    scale = _muon_scale_factor(out_dim, in_dim,
                                               adjust_lr_fn=adjust_lr_fn,
                                               adamw_beta1=b1)
                    p.add_(unflatten(orth2d * scale), alpha=-(lr * lr_mul))
                    continue
                batch = torch.stack([t.to(dtype=cast_dtype)
                                     for t in tensors], dim=0)
                orth_batch = _newton_schulz_5_batched(
                    batch, steps=ns_steps, eps=eps, coeffs=ns_coeffs,
                    cast_dtype=cast_dtype)
                first_dtype = metas[0][6]
                orth_cast = (orth_batch.to(dtype=first_dtype)
                             if all(pd == first_dtype
                                    for *_r, pd in metas) else orth_batch)
                for idx, (p, unflatten, transposed, out_dim, in_dim, lr_mul,
                          param_dtype) in enumerate(metas):
                    orth2d = orth_cast[idx]
                    if orth2d.dtype != param_dtype:
                        orth2d = orth2d.to(dtype=param_dtype)
                    if transposed:
                        orth2d = orth2d.transpose(-1, -2)
                    scale = _muon_scale_factor(out_dim, in_dim,
                                               adjust_lr_fn=adjust_lr_fn,
                                               adamw_beta1=b1)
                    p.add_(unflatten(orth2d * scale), alpha=-(lr * lr_mul))
        return loss


# ----------------------------------------------------------------- MultiOpt -- #
class MultiOptimizer:
    """Façade sur plusieurs optimiseurs (muon + adamw)."""

    def __init__(self, optimizers: Mapping[str, Optimizer]) -> None:
        if not optimizers:
            raise ValueError("MultiOptimizer exige au moins un optimiseur.")
        self.optimizers = dict(optimizers)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for optimizer in self.optimizers.values():
            groups.extend(optimizer.param_groups)
        return groups

    def zero_grad(self, *args: Any, **kwargs: Any) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(*args, **kwargs)

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers.values():
            optimizer.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {"optimizers": {name: opt.state_dict()
                               for name, opt in self.optimizers.items()}}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        optim_states = state_dict.get("optimizers", state_dict)
        for name, optimizer in self.optimizers.items():
            if name not in optim_states:
                raise KeyError(f"Etat d'optimiseur absent pour '{name}'.")
            optimizer.load_state_dict(optim_states[name])


# ---------------------------------------------------------------------- EMA -- #
class ExponentialMovingAverageUpdater:
    """Modèle fusionné EMA (évaluation / export), recette marvel exacte.

    Pondération: total_weight <- beta * total_weight + 1 puis
    merged <- (beta*W / (beta*W + 1)) * merged + (1/(beta*W+1)) * source.
    beta=0 => merged = source (EMA désactivée, défaut du dépôt doudizhu) ;
    le papier FTT et mikiri utilisent beta=0.999.
    """

    def __init__(self, *, model: torch.nn.Module,
                 merged_model: torch.nn.Module, beta: float) -> None:
        self.model = model
        self.merged_model = merged_model
        self.beta = float(beta)
        if not (0.0 <= self.beta < 1.0):
            raise ValueError(f"beta doit vérifier 0 <= beta < 1 ; {beta}")
        self.last_iteration = 0
        self.update_count = 0
        self.total_weight = 0.0
        self.sync()

    def _weight_sum_through(self, iteration: int) -> float:
        if iteration <= 0:
            return 0.0
        if self.beta == 0.0:
            return 1.0
        return float((1.0 - self.beta ** iteration) / (1.0 - self.beta))

    def set_reference_iteration(self, iteration: int) -> None:
        value = int(iteration)
        if value < 0:
            raise ValueError(f"iteration de référence >= 0 requise ; {value}")
        self.last_iteration = value
        self.update_count = value
        self.total_weight = self._weight_sum_through(value)

    def sync(self) -> None:
        self.merged_model.load_state_dict(self.model.state_dict(), strict=True)

    def step(self, *, iteration: int) -> None:
        value = int(iteration)
        if value <= self.last_iteration:
            raise ValueError(f"iteration doit croître ; {value} après "
                             f"{self.last_iteration}")
        source_state = self.model.state_dict()
        target_state = self.merged_model.state_dict()
        if set(source_state) != set(target_state):
            missing = sorted(set(source_state) - set(target_state))
            extra = sorted(set(target_state) - set(source_state))
            raise ValueError(f"clés merged/model divergent : "
                             f"absentes {missing} ; en trop {extra}")
        previous_weight = float(self.total_weight)
        total_weight = self.beta * previous_weight + 1.0
        prev_scale = (0.0 if previous_weight <= 0.0
                      else (self.beta * previous_weight) / total_weight)
        current_scale = 1.0 / total_weight
        with torch.no_grad():
            for key, source_value in source_state.items():
                current = source_value.detach()
                merged_value = target_state[key]
                if merged_value.dtype.is_floating_point:
                    merged_value.mul_(prev_scale).add_(current,
                                                       alpha=current_scale)
                else:
                    merged_value.copy_(current)
        self.last_iteration = value
        self.update_count += 1
        self.total_weight = total_weight


def apply_learning_rate(optimizer: Optimizer | MultiOptimizer,
                        lr: float) -> None:
    """Fixe lr dans tous les groupes (schedules par itération)."""
    for group in optimizer.param_groups:
        group["lr"] = lr


__all__ = ["Muon", "MultiOptimizer", "ExponentialMovingAverageUpdater",
           "apply_learning_rate"]
