"""Gates 1 and 2: tail screening and paired verification (Section 3.1, Appendix H).

Gate 1 selects the episodes to inspect (the failure tail of the batch). Gate 2
replays local probes of the factual action under the recorded realization and
keeps only the improvement that is specific to a probe:

    h_i = [G_i - G_com - eps_noise]_+,      G_com = max(0, median_l G_l),
    a*  = a_0 + sum_i h_i (a_i - a_0) / sum_i h_i          (Eq. (2))

For discrete actions ``a*`` is the verified alternative itself (the probe with
the largest excess gain); action labels are never averaged.

Each accepted record carries three numbers (Appendix H, Gate 2):

    h_max = max_i h_i,
    C_dir = || sum_i h_i v_i / (sum_i h_i + eps_num) ||,
    P     = (1 - exp(-h_max / s_P)) C_dir,

where ``v_i`` is the unit direction of probe ``i``. ``P`` is an ordinal strength
score, not a calibrated probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .replay import ReplayInterface, paired_gains

__all__ = [
    "select_tail",
    "excess_gains",
    "axis_probes",
    "VerifiedCorrection",
    "verify_continuous",
    "verify_discrete",
    "verify_decision",
]

EPS_NUM = 1e-8


def select_tail(returns: Sequence[float], quantile: float | None = None,
                floor: float | None = None) -> np.ndarray:
    """Gate 1: indices of the episodes in the failure tail of a batch (Appendix H).

    Severity decides which episodes are inspected, never how strongly a lesson
    acts. Give exactly one of the two rules:

    * ``quantile=q``: episodes whose return is at most the batch ``q``-quantile
      (``numpy.quantile`` with linear interpolation);
    * ``floor=c``: episodes whose return is strictly below a fixed loss floor ``c``.

    Returns:
        Sorted integer indices into ``returns``.
    """
    r = np.asarray(returns, dtype=np.float64)
    if (quantile is None) == (floor is None):
        raise ValueError("give exactly one of quantile or floor")
    if quantile is not None:
        if not 0.0 <= quantile <= 1.0:
            raise ValueError("quantile must lie in [0, 1]")
        thr = np.quantile(r, quantile)
        return np.flatnonzero(r <= thr)
    return np.flatnonzero(r < floor)


def excess_gains(gains: Sequence[float], eps_noise: float = 0.0) -> tuple[np.ndarray, float]:
    """Excess gains of Eq. (2).

    ``h_i = [G_i - G_com - eps_noise]_+`` with ``G_com = max(0, median_l G_l)``.
    ``G_com`` is the improvement shared by the whole probe set; it points to no
    particular action and is removed. With exactly two probes the median is
    their mean, so when both gains are positive only the better probe keeps a
    positive excess gain.

    Args:
        gains: the paired gains ``G_1, ..., G_K`` of Eq. (1).
        eps_noise: verifier tolerance ``eps_noise >= 0``.

    Returns:
        ``(h, G_com)`` with ``h`` a float64 array of shape ``(K,)``.
    """
    g = np.asarray(gains, dtype=np.float64).reshape(-1)
    if g.size == 0:
        raise ValueError("at least one probe is required")
    if eps_noise < 0:
        raise ValueError("eps_noise must be non-negative")
    g_com = max(0.0, float(np.median(g)))
    h = np.maximum(g - g_com - float(eps_noise), 0.0)
    return h, g_com


def axis_probes(factual: Sequence[float], delta: float, low: Sequence[float] | float | None = None,
                high: Sequence[float] | float | None = None) -> np.ndarray:
    """Per-axis probes ``a_0 +/- delta e_k`` for continuous actions (Appendix H, Gate 2).

    Probes are clipped to ``[low, high]`` when bounds are given; a probe that
    the clip maps back onto ``a_0`` (the action sits on that bound) is dropped,
    so only feasible sides are tested.

    Returns:
        Array of shape ``(K, dim)`` with ``K <= 2 dim``.
    """
    a0 = np.asarray(factual, dtype=np.float64).reshape(-1)
    out = []
    for k in range(a0.size):
        for sgn in (1.0, -1.0):
            a = a0.copy()
            a[k] = a[k] + sgn * float(delta)
            if low is not None or high is not None:
                a = np.clip(a, -np.inf if low is None else low, np.inf if high is None else high)
            if np.any(a != a0):
                out.append(a)
    return np.array(out, dtype=np.float64).reshape(len(out), a0.size)


@dataclass(frozen=True)
class VerifiedCorrection:
    """One accepted Gate-2 record.

    Attributes:
        factual: the factual action ``a_0`` (array for continuous actions, int for discrete).
        target: the corrective target ``a*`` (array, or the verified alternative's index).
        excess: the excess gains ``h_i``.
        common_gain: ``G_com``.
        h_max: ``max_i h_i``, the gain of the best verified change.
        clarity: ``C_dir`` in ``[0, 1]``.
        strength: ``P`` in ``[0, 1)`` (equal to 1 when strength scoring is off).
    """

    factual: Any
    target: Any
    excess: np.ndarray
    common_gain: float
    h_max: float
    clarity: float
    strength: float


def _strength(h_max: float, clarity: float, strength_scale: float | None) -> float:
    if strength_scale is None:
        return 1.0
    if strength_scale <= 0:
        raise ValueError("strength_scale must be positive")
    return float((1.0 - np.exp(-h_max / strength_scale)) * clarity)


def verify_continuous(factual: Sequence[float], probes: Sequence[Sequence[float]],
                      gains: Sequence[float], *, eps_noise: float = 0.0,
                      strength_scale: float | None = None, eps_num: float = EPS_NUM,
                      min_strength: float = 1e-6, min_displacement: float = 1e-12
                      ) -> VerifiedCorrection | None:
    """Gate 2 for continuous actions: Eq. (2) and the record strength.

    Args:
        factual: factual action ``a_0``, shape ``(dim,)``.
        probes: local probe actions ``a_i``, shape ``(K, dim)``.
        gains: their paired gains ``G_i`` (Eq. (1)).
        eps_noise: verifier tolerance.
        strength_scale: ``s_P``. ``None`` turns strength scoring off (``P = 1``),
            the setting of a task that does not score evidence strength.
        eps_num: numerical constant in ``C_dir``.
        min_strength: records with ``P <= min_strength`` are discarded.
        min_displacement: records whose target is within this distance of
            ``a_0`` are discarded (opposing probes cancelled).

    Returns:
        A :class:`VerifiedCorrection`, or ``None`` when the decision provides no
        correction (all ``h_i = 0``, zero net displacement, or negligible strength).
    """
    a0 = np.asarray(factual, dtype=np.float64).reshape(-1)
    A = np.asarray(probes, dtype=np.float64).reshape(-1, a0.size)
    h, g_com = excess_gains(gains, eps_noise)
    if h.shape[0] != A.shape[0]:
        raise ValueError("one gain per probe is required")
    hs = float(h.sum())
    if hs <= 0.0:
        return None
    disp = A - a0[None, :]
    target = a0 + (h[:, None] * disp).sum(0) / hs
    if float(np.linalg.norm(target - a0)) <= min_displacement:
        return None
    norms = np.linalg.norm(disp, axis=1)
    unit = np.zeros_like(disp)
    nz = norms > 0
    unit[nz] = disp[nz] / norms[nz, None]
    clarity = float(np.linalg.norm((h[:, None] * unit).sum(0) / (hs + eps_num)))
    h_max = float(h.max())
    p = _strength(h_max, clarity, strength_scale)
    if p <= min_strength:
        return None
    return VerifiedCorrection(factual=a0, target=target, excess=h, common_gain=g_com,
                              h_max=h_max, clarity=clarity, strength=p)


def verify_discrete(factual: int, alternatives: Sequence[int], gains: Sequence[float], *,
                    eps_noise: float = 0.0, strength_scale: float | None = None,
                    eps_num: float = EPS_NUM, min_strength: float = 1e-6
                    ) -> VerifiedCorrection | None:
    """Gate 2 for discrete actions.

    The excess gains are those of Eq. (2); ``a*`` is the
    alternative with the largest excess gain (the first one on ties). For the
    clarity ``C_dir`` each alternative is its own unit direction, orthogonal to
    the others, so ``C_dir = ||h||_2 / (sum_i h_i + eps_num)``: it is one when a
    single alternative helps and ``1/sqrt(m)`` when ``m`` alternatives help equally.

    Args:
        factual: factual action index ``a_0``.
        alternatives: the probed alternative indices (the other actions).
        gains: their paired gains ``G_i``.
        eps_noise, strength_scale, eps_num, min_strength: as in :func:`verify_continuous`.

    Returns:
        A :class:`VerifiedCorrection` whose ``target`` is an int, or ``None``.
    """
    alts = [int(a) for a in alternatives]
    if int(factual) in alts:
        raise ValueError("the factual action must not be among the alternatives")
    h, g_com = excess_gains(gains, eps_noise)
    if h.shape[0] != len(alts):
        raise ValueError("one gain per alternative is required")
    hs = float(h.sum())
    if hs <= 0.0:
        return None
    i_best = int(np.argmax(h))
    clarity = float(np.sqrt(float((h * h).sum())) / (hs + eps_num))
    h_max = float(h[i_best])
    p = _strength(h_max, clarity, strength_scale)
    if p <= min_strength:
        return None
    return VerifiedCorrection(factual=int(factual), target=alts[i_best], excess=h,
                              common_gain=g_com, h_max=h_max, clarity=clarity, strength=p)


def verify_decision(replay: ReplayInterface, tape: Any, t: int, factual: Any,
                    probes: Sequence[Any], *, discrete: bool, **kwargs) -> VerifiedCorrection | None:
    """Gate 2 end to end: replay every probe on the tape (Eq. (1)) and verify.

    Args:
        replay: the replay interface.
        tape: recorded realization of the inspected episode.
        t: decision time.
        factual: factual action ``a_0``.
        probes: candidate actions (continuous arrays or discrete indices).
        discrete: selects :func:`verify_discrete` or :func:`verify_continuous`.
        **kwargs: forwarded to the verifier (``eps_noise``, ``strength_scale``, ...).
    """
    gains = paired_gains(replay, tape, t, factual, probes)
    if discrete:
        return verify_discrete(int(factual), [int(a) for a in probes], gains, **kwargs)
    return verify_continuous(factual, probes, gains, **kwargs)
