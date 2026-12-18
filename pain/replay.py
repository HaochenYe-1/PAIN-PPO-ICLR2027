"""Counterfactual replay interface and the paired gain (Section 2.2, Eq. (1)).

PAIN needs one thing from the task during training: the ability to replay a
recorded episode with one action changed. Write the dynamics as
``s_{t+1} = F(s_t, a_t, zeta_t)`` with exogenous randomness ``zeta_t``. A *tape*
``omega`` stores that randomness for one episode (including the base sampling
variables of a stochastic continuation policy), together with the continuation
rule of the inspected episode. Replaying the factual action ``a_0`` and a
candidate ``a`` under the same tape gives the same-realization gain

    Delta_t(a; a_0, omega) = J(a; omega, t) - J(a_0; omega, t),

where ``J(a; omega, t)`` is the return obtained by replacing ``a_0`` with ``a`` at
time ``t`` and regenerating the rest of the episode under the fixed continuation
rule. Every term of the return that the action does not control cancels in the
difference (Appendix H, Gate 2).
"""
from __future__ import annotations

import abc
from typing import Any, Callable, Sequence

import numpy as np

__all__ = ["ReplayInterface", "FunctionReplay", "paired_gains", "check_replay_consistency"]


class ReplayInterface(abc.ABC):
    """Abstract counterfactual replay interface (Section 2.2).

    Subclasses implement :meth:`replay_return`. An implementation must be
    deterministic given ``(tape, t, action)``: the tape fixes every source of
    randomness, including the sampling variables of the continuation policy, so
    two calls with the same arguments return the same number. Replayable
    simulators, structural causal models and historical replay environments
    can all implement it. It is used only during training.
    """

    @abc.abstractmethod
    def replay_return(self, tape: Any, t: int, action: Any) -> float:
        """Return ``J(action; tape, t)``.

        Args:
            tape: the recorded realization ``omega`` of one episode, in whatever
                form the task uses (random seeds, noise arrays, a saved state).
            t: the decision time at which the action is replaced.
            action: the action applied at time ``t`` instead of the factual one.

        Returns:
            The return of the regenerated episode under the fixed continuation
            rule of the inspected episode.
        """


class FunctionReplay(ReplayInterface):
    """Adapter that turns a plain function ``fn(tape, t, action) -> float`` into a
    :class:`ReplayInterface`."""

    def __init__(self, fn: Callable[[Any, int, Any], float]):
        self._fn = fn

    def replay_return(self, tape: Any, t: int, action: Any) -> float:
        return float(self._fn(tape, t, action))


def paired_gains(replay: ReplayInterface, tape: Any, t: int, factual: Any,
                 candidates: Sequence[Any]) -> np.ndarray:
    """Paired counterfactual gains of Eq. (1).

    Computes ``G_i = Delta_t(a_i; a_0, omega) = J(a_i; omega, t) - J(a_0; omega, t)``
    for every candidate ``a_i``. The factual action is replayed once and the same
    value is subtracted from every candidate, so all gains share one baseline.

    Args:
        replay: the replay interface.
        tape: the recorded realization ``omega``.
        t: decision time.
        factual: the factual action ``a_0``.
        candidates: the ``K`` local candidate actions ``a_1, ..., a_K``.

    Returns:
        A float64 array of shape ``(K,)``.
    """
    j0 = float(replay.replay_return(tape, t, factual))
    return np.array([float(replay.replay_return(tape, t, a)) - j0 for a in candidates],
                    dtype=np.float64)


def check_replay_consistency(replay: ReplayInterface, tape: Any, t: int, factual: Any,
                             logged_return: float | None = None, atol: float = 0.0) -> bool:
    """Positive control for a replay implementation.

    Replays the factual action twice and checks that both replays agree (same
    tape and same action must give the same return). If ``logged_return`` is
    given, also checks that the replay reproduces it; this holds when the
    continuation rule reproduces the logged episode, for example a frozen
    snapshot of the behaviour policy that reuses the tape's sampling variables.

    Returns:
        ``True`` if all checks pass within ``atol``.
    """
    j1 = float(replay.replay_return(tape, t, factual))
    j2 = float(replay.replay_return(tape, t, factual))
    ok = abs(j1 - j2) <= atol
    if logged_return is not None:
        ok = ok and abs(j1 - float(logged_return)) <= atol
    return ok
