"""Glue for one iteration of PAIN-PPO (Appendix H, Algorithm 1).

Algorithm 1 has two parts:

1. *Update.* Form the PPO loss on the on-policy batch, evaluate ``L_P`` on the
   memory ``M_{u-1}`` (Eq. (3)), compose the gradients by
   Eq. (4), and take an optimizer step.
2. *Memory refresh* (strictly after the step, on the snapshot ``theta_u`` that
   collected the batch). Gate 1 selects tail episodes and decisions, Gate 2
   replays probes on the recorded realization, Gate 3 pools the records into
   entries and authorizes them.

:func:`pain_ppo_step` is part 1 for any PPO loss; :class:`PainPPO` bundles the
memory, the constraint and the update settings and also runs Gates 2 and 3 of
part 2 on decisions the caller has selected with Gate 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Sequence

import torch

from .memory import ConstraintSet, CorrectionMemory
from .replay import ReplayInterface
from .update import UpdateInfo, pain_backward
from .verify import verify_decision

__all__ = ["pain_ppo_step", "Decision", "PainPPO"]


def pain_ppo_step(optimizer: torch.optim.Optimizer, ppo_loss: torch.Tensor, params: Iterable[torch.Tensor], *,
                  pain_loss: torch.Tensor | None, rho: float, alpha: float = 1000.0,
                  other_params: Iterable[torch.Tensor] = (), max_grad_norm: float | None = None) -> UpdateInfo:
    """One optimizer step with the capped correction (Algorithm 1, lines 2 to 5).

    Equivalent to ``optimizer.zero_grad(); ppo_loss.backward(); optimizer.step()``
    when ``pain_loss`` is ``None``. See :func:`pain.update.pain_backward` for the arguments.
    """
    optimizer.zero_grad(set_to_none=True)
    info = pain_backward(ppo_loss, pain_loss, params, alpha=alpha, rho=rho,
                         other_params=other_params, max_grad_norm=max_grad_norm)
    optimizer.step()
    return info


@dataclass
class Decision:
    """A decision selected by Gate 1 for paired verification.

    Attributes:
        state: the state at the decision (keyed by the memory and stored for the constraint).
        realization: identifier of the recorded realization (tape).
        tape: the recorded realization itself, passed to the replay interface.
        t: decision time.
        factual: factual action ``a_0``.
        probes: candidate actions (per-axis probes, or the other discrete actions).
    """

    state: Any
    realization: Hashable
    tape: Any
    t: int
    factual: Any
    probes: Sequence[Any]


class PainPPO:
    """The PAIN layer of PAIN-PPO: memory, constraint and capped update.

    Args:
        memory: a :class:`pain.memory.CorrectionMemory`.
        rho: ``rho_P``, the per-task cap of Eq. (4).
        eta: retention level of Eq. (3).
        alpha: ``alpha_P``.
        eps_num: numerical constant of ``L_P``.
        max_grad_norm: optional global clip after the composition.
        verify_kwargs: keyword arguments for the Gate-2 verifier
            (``eps_noise``, ``strength_scale``, ``min_strength``).
        to_latent: optional ``(state, action) -> z`` map for continuous actions.
        state_mode: ``"first"`` or ``"all"``, see :meth:`CorrectionMemory.constraint_set`.

    Typical loop::

        layer = PainPPO(memory, rho=0.25)
        for u in range(n_updates):
            batch = collect(policy)                                # on-policy rollout
            for epoch in range(epochs):
                loss = ppo_loss(policy, batch)
                layer.step(optimizer, loss, policy.parameters(), policy_output, u)
            decisions = select_decisions(batch)                    # Gate 1 (task-specific)
            layer.refresh(decisions, replay_with_snapshot, u)      # Gates 2 and 3
    """

    def __init__(self, memory: CorrectionMemory, *, rho: float, eta: float = 0.5, alpha: float = 1000.0,
                 eps_num: float = 1e-8, max_grad_norm: float | None = None,
                 verify_kwargs: dict | None = None, to_latent: Callable[[Any, Any], Any] | None = None,
                 state_mode: str = "first"):
        self.memory = memory
        self.rho = float(rho)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.eps_num = float(eps_num)
        self.max_grad_norm = max_grad_norm
        self.verify_kwargs = dict(verify_kwargs or {})
        self.to_latent = to_latent
        self.state_mode = state_mode

    def constraint_set(self, u: int) -> ConstraintSet | None:
        """Rows of Eq. (3) from the entries authorized before update ``u``."""
        return self.memory.constraint_set(u, to_latent=self.to_latent, state_mode=self.state_mode)

    def pain_loss(self, policy_output: Callable[[torch.Tensor], torch.Tensor], u: int,
                  constraint_set: ConstraintSet | None = None) -> torch.Tensor | None:
        """``L_P`` on the current policy, or ``None`` if nothing teaches.

        Args:
            policy_output: maps the stacked stored states to ``z_theta(s)`` (continuous)
                or to action probabilities (discrete).
            u: current update index.
            constraint_set: a precomputed set (to reuse it across epochs).
        """
        cs = constraint_set if constraint_set is not None else self.constraint_set(u)
        if cs is None:
            return None
        return cs.loss(policy_output(cs.state_tensor()), self.eta, self.eps_num)

    def step(self, optimizer: torch.optim.Optimizer, ppo_loss: torch.Tensor, params: Iterable[torch.Tensor],
             policy_output: Callable[[torch.Tensor], torch.Tensor], u: int, *,
             other_params: Iterable[torch.Tensor] = (), constraint_set: ConstraintSet | None = None
             ) -> UpdateInfo:
        """One PAIN-PPO optimizer step on ``ppo_loss`` (Algorithm 1, lines 2 to 5)."""
        lp = self.pain_loss(policy_output, u, constraint_set)
        return pain_ppo_step(optimizer, ppo_loss, params, pain_loss=lp, rho=self.rho, alpha=self.alpha,
                             other_params=other_params, max_grad_norm=self.max_grad_norm)

    def refresh(self, decisions: Iterable[Decision], replay: ReplayInterface, u: int) -> dict:
        """Gates 2 and 3 on decisions selected by Gate 1 (Algorithm 1, memory refresh).

        ``replay`` must use the policy snapshot that collected the batch as its
        continuation rule. Returns counts of verified decisions and of the
        memory rules applied.
        """
        counts = dict(decisions=0, verified=0)
        for d in decisions:
            counts["decisions"] += 1
            corr = verify_decision(replay, d.tape, d.t, d.factual, d.probes,
                                   discrete=self.memory.discrete, **self.verify_kwargs)
            if corr is None:
                continue
            counts["verified"] += 1
            rule = self.memory.observe_correction(d.state, d.realization, corr, u)
            counts[rule] = counts.get(rule, 0) + 1
        return counts
