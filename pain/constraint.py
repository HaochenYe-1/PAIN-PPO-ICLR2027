"""Persistent one-sided constraints (Section 3.2, Eq. (3)).

For a stored entry ``j`` with state ``s_j``:

* continuous actions, with ``d_j = z_j^target - z_j^bad != 0`` and ``d_hat_j = d_j / ||d_j||``::

      psi_j(theta) = eta ||d_j|| - < z_theta(s_j) - z_j^bad, d_hat_j >

* discrete actions, with verified alternative ``a_j*`` (a single action or a set of actions)::

      psi_j(theta) = eta - pi_theta(a_j* | s_j),   pi_theta(S | s) = sum_{a in S} pi_theta(a | s)

and the loss is

      L_P(theta) = sum_j w_j [psi_j(theta)]_+^2 / (sum_j w_j + eps_num).

The constraint is one-sided: once at least an ``eta`` fraction of the verified
displacement is retained (or probability ``eta`` on the verified action), the
entry costs nothing and further progress along it is not penalized.
"""
from __future__ import annotations

import torch

__all__ = [
    "continuous_psi",
    "discrete_psi",
    "constraint_loss",
    "continuous_constraint_loss",
    "discrete_constraint_loss",
]

EPS_NUM = 1e-8


def continuous_psi(z: torch.Tensor, z_bad: torch.Tensor, z_target: torch.Tensor, eta: float) -> torch.Tensor:
    """``psi_j = eta ||d_j|| - <z - z_bad, d_hat_j>`` (Eq. (3), continuous actions).

    Args:
        z: deterministic policy output ``z_theta(s_j)``, shape ``(N, dim)``.
        z_bad: factual action in the same coordinates, shape ``(N, dim)``.
        z_target: corrective target in the same coordinates, shape ``(N, dim)``.
        eta: retention fraction in ``(0, 1]``.

    Every row must have ``z_target != z_bad``.

    Returns:
        ``psi`` of shape ``(N,)``.
    """
    d = z_target - z_bad
    norm = torch.linalg.vector_norm(d, dim=-1)
    if bool((norm == 0).any()):
        raise ValueError("every constraint row needs a non-zero displacement d_j")
    d_hat = d / norm.unsqueeze(-1)
    return eta * norm - ((z - z_bad) * d_hat).sum(-1)


def discrete_psi(probs: torch.Tensor, target: torch.Tensor, eta: float) -> torch.Tensor:
    """``psi_j = eta - pi_theta(a_j* | s_j)`` (Eq. (3), discrete actions).

    Args:
        probs: action probabilities ``pi_theta(. | s_j)``, shape ``(N, n_actions)``.
        target: either an integer tensor of shape ``(N,)`` with the verified
            action, or a boolean mask of shape ``(N, n_actions)`` with the
            verified action set ``S_j`` (Appendix H); for a set the probability
            is ``sum_{a in S_j} pi_theta(a | s_j)``.
        eta: retention level in ``(0, 1]``.

    Returns:
        ``psi`` of shape ``(N,)``.
    """
    if target.dtype == torch.bool:
        p = (probs * target).sum(-1)
    else:
        p = probs.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
    return eta - p


def constraint_loss(psi: torch.Tensor, weights: torch.Tensor | None = None,
                    eps_num: float = EPS_NUM) -> torch.Tensor:
    """``L_P = sum_j w_j [psi_j]_+^2 / (sum_j w_j + eps_num)`` (Eq. (3)).

    Args:
        psi: constraint values, shape ``(N,)``.
        weights: non-negative entry weights ``w_j`` (Appendix H); all ones if ``None``.
        eps_num: numerical constant in the denominator.
    """
    hinge = torch.clamp(psi, min=0.0)
    if weights is None:
        weights = torch.ones_like(psi)
    weights = weights.to(dtype=psi.dtype, device=psi.device)
    return (weights * hinge ** 2).sum() / (weights.sum() + eps_num)


def continuous_constraint_loss(z: torch.Tensor, z_bad: torch.Tensor, z_target: torch.Tensor, eta: float,
                               weights: torch.Tensor | None = None, eps_num: float = EPS_NUM) -> torch.Tensor:
    """``L_P`` for continuous actions: :func:`continuous_psi` followed by :func:`constraint_loss`."""
    return constraint_loss(continuous_psi(z, z_bad, z_target, eta), weights, eps_num)


def discrete_constraint_loss(probs: torch.Tensor, target: torch.Tensor, eta: float,
                             weights: torch.Tensor | None = None, eps_num: float = EPS_NUM) -> torch.Tensor:
    """``L_P`` for discrete actions: :func:`discrete_psi` followed by :func:`constraint_loss`."""
    return constraint_loss(discrete_psi(probs, target, eta), weights, eps_num)
