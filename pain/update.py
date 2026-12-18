"""PAIN-corrected policy update (Section 3.3, Eq. (4)).

With ``g_A`` the PPO gradient of the current rollout and ``g_P = grad L_P`` the
gradient of the constraint loss on the memory,

    g_corr  = alpha_P g_P min{1, rho_P ||g_A|| / ||alpha_P g_P||},   (g_corr = 0 if g_P = 0)
    g_final = g_A + g_corr.

The PPO gradient itself is not modified, and ``||g_corr|| <= rho_P ||g_A||``. The
ratio ``||g_corr|| / ||g_A||`` is the teaching share; it equals ``rho_P`` whenever
the cap binds. Equivalently, ``g_final = grad(L_PPO + beta L_P)`` with
``beta = alpha_P min{1, rho_P ||g_A|| / ||alpha_P g_P||}`` (Proposition on adaptive
one-sided regularization; Appendix H, Eq. (68)).

The composed gradient goes to the optimizer. A global gradient-norm clip after
the composition is optional (``max_grad_norm``); it is off by default.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

__all__ = ["UpdateInfo", "capped_correction", "compose", "pain_backward"]


@dataclass(frozen=True)
class UpdateInfo:
    """Telemetry of one composed update.

    Attributes:
        ppo_norm: ``||g_A||`` over the composed parameters.
        pain_norm: ``||g_P||`` over the composed parameters.
        scale: ``min{1, rho_P ||g_A|| / ||alpha_P g_P||}`` (0 when ``g_P = 0``).
        cap_binding: whether the cap was active (``scale < 1``).
        correction_norm: ``||g_corr||``.
        teaching_share: ``||g_corr|| / ||g_A||`` (0 when ``g_A = 0``).
        cosine: cosine between ``g_A`` and ``g_P`` (0 if either is zero).
        total_norm: global gradient norm before clipping, when clipping was requested.
    """

    ppo_norm: float
    pain_norm: float
    scale: float
    cap_binding: bool
    correction_norm: float
    teaching_share: float
    cosine: float
    total_norm: float | None = None


def capped_correction(g_A: torch.Tensor, g_P: torch.Tensor, alpha: float, rho: float
                      ) -> tuple[torch.Tensor, UpdateInfo]:
    """``g_corr`` of Eq. (4) on flat gradient vectors.

    Args:
        g_A: flat PPO gradient.
        g_P: flat gradient of ``L_P`` (same shape).
        alpha: nominal correction strength ``alpha_P > 0``.
        rho: relative-norm cap ``rho_P > 0``.

    Returns:
        ``(g_corr, info)``. ``g_corr`` is exactly zero when ``g_P = 0``.
    """
    if alpha <= 0 or rho <= 0:
        raise ValueError("alpha and rho must be positive")
    n_a = float(g_A.norm())
    n_p = float(g_P.norm())
    raw = alpha * n_p
    if raw > 0.0:
        cap = rho * n_a
        scale = min(1.0, cap / raw)
        g_corr = (alpha * scale) * g_P
    else:
        scale = 0.0
        g_corr = torch.zeros_like(g_P)
    n_c = float(g_corr.norm())
    cos = float(torch.dot(g_A, g_P)) / (n_a * n_p) if (n_a > 0.0 and n_p > 0.0) else 0.0
    info = UpdateInfo(ppo_norm=n_a, pain_norm=n_p, scale=scale, cap_binding=bool(raw > 0.0 and scale < 1.0),
                      correction_norm=n_c, teaching_share=(n_c / n_a if n_a > 0.0 else 0.0), cosine=cos)
    return g_corr, info


def compose(g_A: torch.Tensor, g_P: torch.Tensor, alpha: float, rho: float) -> tuple[torch.Tensor, UpdateInfo]:
    """``g_final = g_A + g_corr`` (Eq. (4)) on flat vectors.

    When ``g_P = 0`` the returned tensor is a copy of ``g_A`` with identical bits.
    """
    g_corr, info = capped_correction(g_A, g_P, alpha, rho)
    if info.scale == 0.0:
        return g_A.clone(), info
    return g_A + g_corr, info


def _flat(grads: Sequence[torch.Tensor | None], params: Sequence[torch.Tensor]) -> torch.Tensor:
    if not params:
        return torch.zeros(0)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


def pain_backward(ppo_loss: torch.Tensor, pain_loss: torch.Tensor | None, params: Iterable[torch.Tensor], *,
                  alpha: float = 1000.0, rho: float, other_params: Iterable[torch.Tensor] = (),
                  max_grad_norm: float | None = None) -> UpdateInfo:
    """Compute ``g_A`` and ``g_P`` with autograd, compose them by Eq. (4) and write ``.grad``.

    This replaces ``optimizer.zero_grad(); ppo_loss.backward()`` in a PPO step.
    Existing ``.grad`` values are overwritten, not accumulated.

    Args:
        ppo_loss: the unchanged PPO loss ``L_PPO`` (any form: clipped surrogate,
            value and entropy terms, risk-sensitive advantages, ...).
        pain_loss: ``L_P`` from :mod:`pain.constraint`, or ``None`` when the memory
            has nothing to teach. With ``None`` (or a loss that does not depend on
            the parameters) the written gradients equal those of
            ``ppo_loss.backward()`` bit for bit.
        params: parameters that receive the composed gradient. The norms
            ``||g_A||`` and ``||g_P||`` of the cap are taken over these parameters.
            Usually the policy parameters, or all parameters of a shared actor-critic.
        alpha: ``alpha_P`` (1000 in all reported runs).
        rho: ``rho_P``, the per-task cap.
        other_params: parameters that receive only ``g_A`` and are excluded from
            the cap norms (for example a separate critic network).
        max_grad_norm: if given, clip the global norm of all written gradients
            (``params`` and ``other_params``) after the composition.

    Returns:
        :class:`UpdateInfo`.
    """
    params = list(params)
    other = list(other_params)
    all_params = params + other
    use_pain = pain_loss is not None and pain_loss.requires_grad
    g_all = torch.autograd.grad(ppo_loss, all_params, retain_graph=use_pain, allow_unused=True)
    g_a_list, g_o_list = g_all[:len(params)], g_all[len(params):]
    if use_pain:
        g_p_list = torch.autograd.grad(pain_loss, params, allow_unused=True)
    else:
        g_p_list = (None,) * len(params)
    g_a = _flat(g_a_list, params)
    g_p = _flat(g_p_list, params)
    g_corr, info = capped_correction(g_a, g_p, alpha, rho)
    if info.scale == 0.0:
        for p, g in zip(params, g_a_list):
            p.grad = None if g is None else g.clone()
    else:
        i0 = 0
        for p, ga in zip(params, g_a_list):
            n = p.numel()
            gc = g_corr[i0:i0 + n].view_as(p)
            p.grad = (gc.clone() if ga is None else ga + gc)
            i0 += n
    for p, g in zip(other, g_o_list):
        p.grad = None if g is None else g.clone()
    total = None
    if max_grad_norm is not None:
        total = float(torch.nn.utils.clip_grad_norm_([p for p in all_params if p.grad is not None], max_grad_norm))
    if total is not None:
        info = dataclasses.replace(info, total_norm=total)
    return info
