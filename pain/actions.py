"""Bounded residual action parameterization and its canonical inverse (Appendix H).

A policy that outputs a latent ``z`` and acts through a bounded residual around a
reference action ``a_ref(s)``,

    D_s(z) = clip(a_ref(s) + scale * tanh(z), low, high),

cannot express every physical action, and the clip makes ``D_s`` non-injective.
The constraint of Eq. (3) is defined on ``z`` (whose gradient
survives at the physical bounds), so factual actions and corrective targets are
mapped back to latents by the numerical inverse

    I_s(a) = artanh(clip((a - a_ref(s)) / scale, -1 + delta_z, 1 - delta_z)),

canonicalized by the round trip ``C_s(a) = D_s(I_s(a))``, and stored as
``I_s(C_s(a))``. ``C_s`` is idempotent, which this module checks. Unreachable
targets are clipped to the boundary, and corrective displacements are computed
after canonicalization.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = ["BoundedResidualMap"]


class BoundedResidualMap:
    """``D_s``, ``I_s`` and ``C_s`` for a bounded residual policy (Appendix H).

    Args:
        scale: per-axis residual scale ``s_act`` (positive), broadcast to the action shape.
        low, high: physical action bounds (``None`` for unbounded axes).
        delta_z: margin ``0 < delta_z < 1`` that keeps ``artanh`` finite.
        reference: optional function ``s -> a_ref(s)``; if omitted, ``a_ref`` is
            passed explicitly to every method, or taken as 0.
        check_tol: tolerance of the idempotence check of ``C_s``.

    Example (a two-axis action around a zero reference)::

        m = BoundedResidualMap(scale=[0.5, 0.5], low=[-1, -1], high=[1, 1])
        z_bad = m.to_latent(a_factual)       # stored latent of the factual action
        z_tgt = m.to_latent(a_target)        # stored latent of the corrective target
    """

    def __init__(self, scale: Sequence[float] | float, low: Sequence[float] | float | None = None,
                 high: Sequence[float] | float | None = None, delta_z: float = 1e-3,
                 reference: Callable[[object], np.ndarray] | None = None, check_tol: float = 1e-9):
        self.scale = np.asarray(scale, dtype=np.float64)
        if np.any(self.scale <= 0):
            raise ValueError("scale must be positive")
        if not 0.0 < delta_z < 1.0:
            raise ValueError("delta_z must lie in (0, 1)")
        self.low = None if low is None else np.asarray(low, dtype=np.float64)
        self.high = None if high is None else np.asarray(high, dtype=np.float64)
        self.delta_z = float(delta_z)
        self.reference = reference
        self.check_tol = float(check_tol)

    def _ref(self, state, a_ref):
        if a_ref is not None:
            return np.asarray(a_ref, dtype=np.float64)
        if self.reference is not None:
            return np.asarray(self.reference(state), dtype=np.float64)
        return np.zeros_like(self.scale)

    def _clip_phys(self, a: np.ndarray) -> np.ndarray:
        if self.low is None and self.high is None:
            return a
        lo = -np.inf if self.low is None else self.low
        hi = np.inf if self.high is None else self.high
        return np.clip(a, lo, hi)

    def decode(self, z, state=None, a_ref=None) -> np.ndarray:
        """``D_s(z) = clip(a_ref(s) + scale * tanh(z))``."""
        z = np.asarray(z, dtype=np.float64)
        return self._clip_phys(self._ref(state, a_ref) + self.scale * np.tanh(z))

    def encode(self, a, state=None, a_ref=None) -> np.ndarray:
        """``I_s(a) = artanh(clip((a - a_ref(s)) / scale, -1 + delta_z, 1 - delta_z))``."""
        a = np.asarray(a, dtype=np.float64)
        r = (a - self._ref(state, a_ref)) / self.scale
        return np.arctanh(np.clip(r, -1.0 + self.delta_z, 1.0 - self.delta_z))

    def canonicalize(self, a, state=None, a_ref=None) -> np.ndarray:
        """``C_s(a) = D_s(I_s(a))``, the reachable representative of ``a``.

        Raises:
            AssertionError: if ``C_s`` is not idempotent within ``check_tol``
                (``encode`` and ``decode`` no longer invert each other).
        """
        c = self.decode(self.encode(a, state, a_ref), state, a_ref)
        cc = self.decode(self.encode(c, state, a_ref), state, a_ref)
        if not np.all(np.abs(cc - c) <= self.check_tol):
            raise AssertionError(f"round trip is not idempotent: max |C(C(a)) - C(a)| = {np.abs(cc - c).max()}")
        return c

    def to_latent(self, a, state=None, a_ref=None) -> np.ndarray:
        """The stored latent ``I_s(C_s(a))``.

        Its signature ``(action, state)`` swapped is what
        :meth:`pain.memory.CorrectionMemory.constraint_set` expects as ``to_latent``;
        use ``lambda s, a: m.to_latent(a, s)``.
        """
        return self.encode(self.canonicalize(a, state, a_ref), state, a_ref)
