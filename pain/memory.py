"""Gate 3 and the correction memory (Section 3.1, Appendix H).

A record from one realization is provisional. Records whose states share a key
and whose directions agree are pooled into an entry ``j`` that counts the number
``n_j`` of distinct realizations supporting it. A new record is handled by one
of four rules (Appendix H, Gate 3):

====================================================  ===========================================
New record                                            Rule
====================================================  ===========================================
same state and direction, same realization            keep the stronger record, ``n_j`` unchanged
same state and direction, new realization             average the factual action and the target
                                                      with weights ``n_j : 1``, then ``n_j += 1``
same state, opposite direction                        count it against the entry and multiply the
                                                      strength of its records by ``1 - P/2``
no matching state                                     open a pending entry with ``n_j = 1``
====================================================  ===========================================

An entry is authorized when ``n_j >= n_min`` and the agreement
``A_j = (s_j - 1/K) / (1 - 1/K) >= A_min``, where ``s_j`` is the share of the
entry's evidence that supports its direction and ``K`` is the number of
alternative directions. A statistical variant replaces the constant threshold
by a one-sided 95% test on paired re-test differences (:func:`statistical_agreement`).

Authorized entries teach with weight ``w_j(u) = P_j gamma_j^(u - u_j)`` where
``P_j = Pbar_j (1 - exp(-n_j / n_scale))`` and
``gamma_j = min(gamma_max, gamma_min + (1 - gamma_min) P_j)``; pending entries
have ``w_j = 0``.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterator, Sequence

import numpy as np
import torch

from .constraint import continuous_constraint_loss, discrete_constraint_loss
from .verify import VerifiedCorrection

__all__ = [
    "Record",
    "Entry",
    "MemoryConfig",
    "CorrectionMemory",
    "ConstraintSet",
    "StatisticalAgreement",
    "statistical_agreement",
    "agreement_score",
    "entry_strength",
    "forgetting_rate",
    "RULE_SAME_REALIZATION",
    "RULE_NEW_REALIZATION",
    "RULE_OPPOSITE",
    "RULE_NEW_ENTRY",
]

RULE_SAME_REALIZATION = "same_realization"
RULE_NEW_REALIZATION = "new_realization"
RULE_OPPOSITE = "opposite"
RULE_NEW_ENTRY = "new_entry"
_OPPOSITE_LABEL = "opposite"


# ----------------------------------------------------------------------------
# Closed-form pieces of Appendix H
# ----------------------------------------------------------------------------
def agreement_score(share: float, n_directions: int) -> float:
    """``A_j = (s_j - 1/K) / (1 - 1/K)`` (Appendix H, Gate 3).

    ``A_j = 0`` at chance and ``A_j = 1`` when all evidence agrees. With ``K = 2``
    it equals ``2 s_j - 1``, the absolute mean sign of the evidence.
    """
    if n_directions < 2:
        raise ValueError("n_directions (K) must be at least 2")
    k = float(n_directions)
    return (float(share) - 1.0 / k) / (1.0 - 1.0 / k)


def entry_strength(mean_strength: float, n_support: float, n_scale: float) -> float:
    """``P_j = Pbar_j (1 - exp(-n_j / n_scale))`` (Appendix H, Gate 3).

    With ``n_scale = 2`` an entry seen on one realization keeps 39% of its mean
    strength and one seen on three keeps 78%.
    """
    if n_scale <= 0:
        raise ValueError("n_scale must be positive")
    return float(mean_strength) * (1.0 - math.exp(-float(n_support) / float(n_scale)))


def forgetting_rate(strength: float, gamma_min: float | None, gamma_max: float | None) -> float:
    """``gamma_j = min(gamma_max, gamma_min + (1 - gamma_min) P_j)`` (Appendix H, memory weights).

    Returns 1 (no forgetting) when ``gamma_min`` is ``None``.
    """
    if gamma_min is None:
        return 1.0
    g = float(gamma_min) + (1.0 - float(gamma_min)) * float(strength)
    return min(float(gamma_max) if gamma_max is not None else 1.0, g)


@dataclass(frozen=True)
class StatisticalAgreement:
    """Result of :func:`statistical_agreement`."""

    n: int
    agreement: float      # A_j = sum d / sum |d|
    m_eff: float          # (sum |d|)^2 / sum d^2
    c_n: float            # sqrt(n / (n - 1 + z^2))
    statistic: float      # A_j sqrt(m_eff)
    threshold: float      # z c_n
    passed: bool


def statistical_agreement(differences: Sequence[float], z: float = 1.645) -> StatisticalAgreement:
    """Statistical authorization of Appendix H, Gate 3.

    With ``d_i`` the paired return difference of a candidate correction on fresh
    realization ``i``,

        A_j = sum_i d_i / sum_i |d_i|,   m_eff = (sum_i |d_i|)^2 / sum_i d_i^2,
        pass  iff  A_j sqrt(m_eff) > z c_n,   c_n = sqrt(n / (n - 1 + z^2)).

    This is algebraically the requirement that the one-sided lower confidence
    bound ``mean(d) - z std(d, ddof=1) / sqrt(n)`` be positive. ``m_eff`` is the
    effective number of realizations on which the correction changes the outcome.
    The caller applies the support floor ``n >= n_min`` separately.
    """
    d = np.asarray(differences, dtype=np.float64).reshape(-1)
    n = int(d.size)
    zf = float(z)
    if n < 2:
        return StatisticalAgreement(n, 0.0, 0.0, float("nan"), 0.0, float("nan"), False)
    c_n = math.sqrt(n / (n - 1.0 + zf * zf))
    s_abs = float(np.abs(d).sum())
    s_sq = float((d * d).sum())
    if s_abs == 0.0:
        return StatisticalAgreement(n, 0.0, 0.0, c_n, 0.0, zf * c_n, False)
    a = float(d.sum()) / s_abs
    m_eff = s_abs * s_abs / s_sq
    stat = a * math.sqrt(m_eff)
    thr = zf * c_n
    return StatisticalAgreement(n, a, m_eff, c_n, stat, thr, bool(stat > thr))


# ----------------------------------------------------------------------------
# Records, entries, configuration
# ----------------------------------------------------------------------------
@dataclass
class Record:
    """One verified record (the output of Gate 2 on one decision).

    Attributes:
        state: the state at the decision; passed to the key function and stored
            for the constraint of Eq. (3).
        realization: identifier of the recorded realization (tape) it came from.
        factual: the factual action ``a_0`` (array or int).
        target: the corrective target ``a*`` (array, or an int / set of ints for
            discrete actions; a set means "any action in the set").
        strength: the record strength ``P``.
        gain: the verified gain ``h_max``, used when the agreement share is gain-weighted.
    """

    state: Any
    realization: Hashable
    factual: Any
    target: Any
    strength: float
    gain: float = 1.0


@dataclass
class Entry:
    """One memory entry (a lesson). Created and updated by :class:`CorrectionMemory`."""

    key: Hashable
    label: Any                       # direction label: target index / set (discrete) or None (continuous)
    factual: Any                     # consolidated factual action
    target: Any                      # consolidated corrective target
    first_state: Any                 # the stored state s_j (state of the opening record)
    support: dict = dataclasses.field(default_factory=dict)   # realization -> Record (kept record)
    against: dict = dataclasses.field(default_factory=dict)   # label -> {realization -> gain}
    n_opposing_records: int = 0
    last_verified: int = 0           # u_j: last update at which the entry was re-verified
    retest: np.ndarray | None = None  # paired re-test differences (statistical gate)

    @property
    def n(self) -> int:
        """``n_j``: the number of distinct realizations that support the entry."""
        return len(self.support)

    @property
    def mean_strength(self) -> float:
        """``Pbar_j``: mean strength of the kept records (one per supporting realization)."""
        if not self.support:
            return 0.0
        return float(np.mean([r.strength for r in self.support.values()]))


@dataclass
class MemoryConfig:
    """Settings of Gate 3 and of the memory weights (Appendix H; see the settings table there).

    Attributes:
        n_min: support floor ``n_min`` (distinct realizations, or re-test size for the statistical gate).
        a_min: agreement threshold ``A_min`` of the constant-threshold gate.
        n_directions: ``K``, the number of alternative directions in ``A_j``
            (2 for a signed one-axis correction; the number of actions for a discrete task).
        share: ``"realization"`` counts the agreement share per realization;
            ``"gain"`` weights it by verified gain.
        n_scale: saturation count in ``P_j``.
        gamma_min, gamma_max: forgetting range; ``gamma_min=None`` means no forgetting (``gamma_j = 1``).
        equal_weights: authorized entries enter ``L_P`` with weight 1 instead of ``P_j``
            (forgetting, if configured, still applies).
        gate: ``"threshold"`` (``n_j >= n_min`` and ``A_j >= A_min``) or ``"statistical"``
            (:func:`statistical_agreement` on the re-test differences set with
            :meth:`CorrectionMemory.set_retest`).
        z: one-sided normal quantile of the statistical gate.
        direction_threshold: continuous records agree in direction when the cosine
            of their displacements exceeds this value.
        tol: absolute tolerance of the ``A_j >= A_min`` comparison (guards exact boundaries).
    """

    n_min: int = 2
    a_min: float = 0.4
    n_directions: int = 2
    share: str = "realization"
    n_scale: float = 2.0
    gamma_min: float | None = None
    gamma_max: float | None = None
    equal_weights: bool = False
    gate: str = "threshold"
    z: float = 1.645
    direction_threshold: float = 0.0
    tol: float = 1e-12

    def __post_init__(self):
        if self.share not in ("realization", "gain"):
            raise ValueError("share must be 'realization' or 'gain'")
        if self.gate not in ("threshold", "statistical"):
            raise ValueError("gate must be 'threshold' or 'statistical'")
        if self.n_directions < 2:
            raise ValueError("n_directions must be at least 2")
        if self.n_scale <= 0:
            raise ValueError("n_scale must be positive")
        if (self.gamma_min is None) != (self.gamma_max is None):
            raise ValueError("set both gamma_min and gamma_max, or neither")


# ----------------------------------------------------------------------------
# Constraint set handed to the update
# ----------------------------------------------------------------------------
@dataclass
class ConstraintSet:
    """Rows of Eq. (3) built from the authorized entries.

    One row per stored state. The weights of the rows of one entry sum to its
    weight ``w_j``, so ``L_P`` keeps the normalization of Eq. (3)
    when an entry is enforced at several states.

    Attributes:
        keys: entry keys, indexed by ``entry_index``.
        entry_index: entry of each row, shape ``(N,)``.
        states: stored states, one per row.
        weights: row weights, float64, shape ``(N,)``.
        discrete: whether the rows are discrete-action constraints.
        factual: ``z_bad`` per row, shape ``(N, dim)`` (continuous only).
        target: ``z_target`` per row, shape ``(N, dim)`` (continuous), or a list of
            action indices / sets of indices (discrete).
    """

    keys: list
    entry_index: np.ndarray
    states: list
    weights: np.ndarray
    discrete: bool
    factual: np.ndarray | None
    target: Any

    def __len__(self) -> int:
        return len(self.states)

    def state_tensor(self, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
        """Stack the stored states into one tensor (for array-like states)."""
        return torch.as_tensor(np.stack([np.asarray(s) for s in self.states]), dtype=dtype, device=device)

    def target_mask(self, n_actions: int) -> torch.Tensor:
        """Boolean ``(N, n_actions)`` mask of the verified action set of each row (discrete)."""
        if not self.discrete:
            raise ValueError("target_mask is defined for discrete constraints only")
        m = torch.zeros(len(self), n_actions, dtype=torch.bool)
        for i, t in enumerate(self.target):
            for a in (t if isinstance(t, frozenset) else (t,)):
                m[i, int(a)] = True
        return m

    def loss(self, output: torch.Tensor, eta: float, eps_num: float = 1e-8) -> torch.Tensor:
        """``L_P`` of Eq. (3) on the current policy output.

        Args:
            output: for continuous actions the deterministic output ``z_theta(s_j)``
                of shape ``(N, dim)``; for discrete actions the action
                probabilities ``pi_theta(. | s_j)`` of shape ``(N, n_actions)``.
            eta: retention fraction ``eta`` in ``(0, 1]``.
            eps_num: numerical constant in the denominator.
        """
        w = torch.as_tensor(self.weights, dtype=output.dtype, device=output.device)
        if self.discrete:
            if any(isinstance(t, frozenset) for t in self.target):
                tgt = self.target_mask(output.shape[-1]).to(output.device)
            else:
                tgt = torch.as_tensor([int(t) for t in self.target], dtype=torch.long, device=output.device)
            return discrete_constraint_loss(output, tgt, eta, w, eps_num)
        zb = torch.as_tensor(self.factual, dtype=output.dtype, device=output.device)
        zt = torch.as_tensor(self.target, dtype=output.dtype, device=output.device)
        return continuous_constraint_loss(output, zb, zt, eta, w, eps_num)


# ----------------------------------------------------------------------------
# The memory
# ----------------------------------------------------------------------------
def _discrete_label(target: Any) -> Any:
    if isinstance(target, (set, frozenset, list, tuple)):
        s = frozenset(int(a) for a in target)
        if len(s) == 0:
            raise ValueError("empty discrete target set")
        return next(iter(s)) if len(s) == 1 else s
    return int(target)


class CorrectionMemory:
    """The persistent correction memory ``M_u`` (Gate 3 and the memory weights of Appendix H).

    Args:
        config: a :class:`MemoryConfig`.
        key_fn: maps a state to a hashable key; records with equal keys are
            "the same state". The key function is supplied by the task.
        discrete: whether actions are discrete (targets are action indices or
            sets of indices) or continuous (targets are arrays).

    Usage::

        mem = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.4), key_fn=my_key, discrete=False)
        for (state, tape_id, corr) in verified_records:      # output of Gate 2
            mem.observe_correction(state, tape_id, corr, u)
        cs = mem.constraint_set(u)                            # authorized entries only
        loss_pain = cs.loss(policy_mean(cs.state_tensor()), eta=0.5) if cs else None
    """

    def __init__(self, config: MemoryConfig, key_fn: Callable[[Any], Hashable], discrete: bool):
        self.config = config
        self.key_fn = key_fn
        self.discrete = bool(discrete)
        self.entries: dict = {}
        self.rule_counts = {RULE_SAME_REALIZATION: 0, RULE_NEW_REALIZATION: 0,
                            RULE_OPPOSITE: 0, RULE_NEW_ENTRY: 0}

    # -- container protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.entries.values())

    def __contains__(self, key: Hashable) -> bool:
        return key in self.entries

    def __getitem__(self, key: Hashable) -> Entry:
        return self.entries[key]

    def clear(self) -> None:
        """Remove every entry (for a memory that is re-formed from each batch)."""
        self.entries.clear()

    # -- Gate 3: the four record rules ---------------------------------------
    def _same_direction(self, e: Entry, rec: Record) -> bool:
        if self.discrete:
            return _discrete_label(rec.target) == e.label
        d_new = np.asarray(rec.target, np.float64) - np.asarray(rec.factual, np.float64)
        d_old = np.asarray(e.target, np.float64) - np.asarray(e.factual, np.float64)
        den = float(np.linalg.norm(d_new) * np.linalg.norm(d_old))
        if den == 0.0:
            return False
        return float(np.dot(d_new.reshape(-1), d_old.reshape(-1))) / den > self.config.direction_threshold

    def observe(self, record: Record, u: int) -> str:
        """Add one verified record at update ``u`` and return the rule that handled it.

        Returns one of ``"same_realization"``, ``"new_realization"``, ``"opposite"``,
        ``"new_entry"`` (the four rules of Appendix H, Gate 3).
        """
        rec = dataclasses.replace(record, strength=float(record.strength), gain=float(record.gain))
        if self.discrete:
            if _discrete_label(rec.target) == _discrete_label(rec.factual):
                raise ValueError("a discrete record must point to a different action")
        else:
            rec = dataclasses.replace(rec, factual=np.asarray(rec.factual, np.float64).copy(),
                                      target=np.asarray(rec.target, np.float64).copy())
            if not np.any(rec.target != rec.factual):
                raise ValueError("a continuous record must have a non-zero displacement")
        key = self.key_fn(rec.state)
        e = self.entries.get(key)
        if e is None:                                    # rule 4: no matching state
            label = _discrete_label(rec.target) if self.discrete else None
            fac = rec.factual if self.discrete else rec.factual.copy()
            tgt = label if self.discrete else rec.target.copy()
            self.entries[key] = Entry(key=key, label=label, factual=fac, target=tgt,
                                      first_state=rec.state, support={rec.realization: rec},
                                      last_verified=int(u))
            self.rule_counts[RULE_NEW_ENTRY] += 1
            return RULE_NEW_ENTRY
        if self._same_direction(e, rec):
            if rec.realization in e.support:             # rule 1: same realization
                if rec.strength > e.support[rec.realization].strength:
                    e.support[rec.realization] = rec
                self.rule_counts[RULE_SAME_REALIZATION] += 1
                return RULE_SAME_REALIZATION
            n = float(e.n)                               # rule 2: new realization
            if not self.discrete:
                e.factual = (n * e.factual + rec.factual) / (n + 1.0)
                e.target = (n * e.target + rec.target) / (n + 1.0)
            e.support[rec.realization] = rec
            e.last_verified = int(u)
            self.rule_counts[RULE_NEW_REALIZATION] += 1
            return RULE_NEW_REALIZATION
        factor = 1.0 - rec.strength / 2.0               # rule 3: opposite direction
        for rid, r in list(e.support.items()):
            e.support[rid] = dataclasses.replace(r, strength=r.strength * factor)
        label = _discrete_label(rec.target) if self.discrete else _OPPOSITE_LABEL
        tally = e.against.setdefault(label, {})
        tally[rec.realization] = max(tally.get(rec.realization, 0.0), rec.gain)
        e.n_opposing_records += 1
        self.rule_counts[RULE_OPPOSITE] += 1
        return RULE_OPPOSITE

    def observe_correction(self, state: Any, realization: Hashable, correction: VerifiedCorrection,
                           u: int) -> str:
        """Convenience wrapper: :meth:`observe` on the output of Gate 2."""
        return self.observe(Record(state=state, realization=realization, factual=correction.factual,
                                   target=correction.target, strength=correction.strength,
                                   gain=correction.h_max), u)

    def set_retest(self, key: Hashable, differences: Sequence[float]) -> None:
        """Store the paired re-test differences ``d_i`` of an entry (statistical gate)."""
        self.entries[key].retest = np.asarray(differences, dtype=np.float64).reshape(-1).copy()

    # -- authorization and weights --------------------------------------------
    def share(self, e: Entry) -> tuple[float, bool]:
        """``(s_j, leads)``: the share of the entry's evidence that supports its
        direction, and whether that direction is the leading one."""
        if self.config.share == "realization":
            sup = float(e.n)
            against = [float(len(v)) for v in e.against.values()]
        else:
            sup = float(sum(r.gain for r in e.support.values()))
            against = [float(sum(v.values())) for v in e.against.values()]
        tot = sup + sum(against)
        s = sup / tot if tot > 0 else 0.0
        leads = all(sup >= a for a in against)
        return s, leads

    def agreement(self, e: Entry) -> float:
        """``A_j`` of the constant-threshold gate."""
        return agreement_score(self.share(e)[0], self.config.n_directions)

    def support_count(self, e: Entry) -> int:
        """The count used by the support floor and by ``P_j``: ``n_j`` for the
        threshold gate, the re-test size for the statistical gate."""
        if self.config.gate == "statistical":
            return 0 if e.retest is None else int(e.retest.size)
        return e.n

    def is_authorized(self, e: Entry) -> bool:
        """Gate 3: whether entry ``e`` may teach."""
        cfg = self.config
        if cfg.gate == "statistical":
            if e.retest is None or e.retest.size < cfg.n_min:
                return False
            return statistical_agreement(e.retest, cfg.z).passed
        if e.n < cfg.n_min:
            return False
        s, leads = self.share(e)
        return leads and agreement_score(s, cfg.n_directions) >= cfg.a_min - cfg.tol

    def strength(self, e: Entry) -> float:
        """``P_j = Pbar_j (1 - exp(-n_j / n_scale))``."""
        return entry_strength(e.mean_strength, self.support_count(e), self.config.n_scale)

    def weight(self, e: Entry, u: int) -> float:
        """``w_j(u) = P_j gamma_j^(u - u_j)`` for authorized entries, 0 for pending ones."""
        if not self.is_authorized(e):
            return 0.0
        p = self.strength(e)
        base = 1.0 if self.config.equal_weights else p
        g = forgetting_rate(p, self.config.gamma_min, self.config.gamma_max)
        return base * g ** max(0, int(u) - int(e.last_verified))

    def authorized(self) -> list:
        """The authorized entries."""
        return [e for e in self.entries.values() if self.is_authorized(e)]

    def summary(self, u: int) -> list:
        """One dictionary per entry with its key, direction, counts, agreement and weight."""
        out = []
        for e in self.entries.values():
            s, leads = self.share(e)
            out.append(dict(key=e.key, target=e.target, factual=e.factual, n=e.n,
                            n_against=sum(len(v) for v in e.against.values()),
                            share=s, leads=leads, agreement=agreement_score(s, self.config.n_directions),
                            authorized=self.is_authorized(e), strength=self.strength(e),
                            weight=self.weight(e, u)))
        return out

    # -- constraint rows ------------------------------------------------------
    def constraint_set(self, u: int, to_latent: Callable[[Any, Any], Any] | None = None,
                       state_mode: str = "first", min_displacement: float = 1e-12
                       ) -> ConstraintSet | None:
        """Build the rows of Eq. (3) from the entries with ``w_j(u) > 0``.

        Args:
            u: current update index (for forgetting).
            to_latent: optional map ``(state, action) -> z`` that expresses a
                continuous action in the coordinates of the policy output
                ``z_theta`` (for example :meth:`pain.actions.BoundedResidualMap.to_latent`).
                The identity is used when ``None``.
            state_mode: ``"first"`` enforces each entry at its stored state
                ``s_j`` (the state of the record that opened it); ``"all"`` enforces
                it at the state of every supporting record, splitting ``w_j``
                equally over them.
            min_displacement: continuous rows with ``||d_j|| <= min_displacement``
                are dropped (Eq. (3) requires ``d_j != 0``).

        Returns:
            A :class:`ConstraintSet`, or ``None`` if no entry teaches.
        """
        if state_mode not in ("first", "all"):
            raise ValueError("state_mode must be 'first' or 'all'")
        keys, idx, states, weights, fac_rows, tgt_rows = [], [], [], [], [], []
        for e in self.entries.values():
            w = self.weight(e, u)
            if w <= 0.0:
                continue
            sts = [e.first_state] if state_mode == "first" else [r.state for r in e.support.values()]
            rows = []
            for s in sts:
                if self.discrete:
                    rows.append((s, None, e.label))
                    continue
                zb = np.asarray(to_latent(s, e.factual) if to_latent else e.factual, np.float64).reshape(-1)
                zt = np.asarray(to_latent(s, e.target) if to_latent else e.target, np.float64).reshape(-1)
                if float(np.linalg.norm(zt - zb)) <= min_displacement:
                    continue
                rows.append((s, zb, zt))
            if not rows:
                continue
            j = len(keys)
            keys.append(e.key)
            for s, zb, zt in rows:
                idx.append(j)
                states.append(s)
                weights.append(w / len(rows))
                fac_rows.append(zb)
                tgt_rows.append(zt)
        if not states:
            return None
        if self.discrete:
            return ConstraintSet(keys=keys, entry_index=np.asarray(idx, np.int64), states=states,
                                 weights=np.asarray(weights, np.float64), discrete=True,
                                 factual=None, target=list(tgt_rows))
        return ConstraintSet(keys=keys, entry_index=np.asarray(idx, np.int64), states=states,
                             weights=np.asarray(weights, np.float64), discrete=False,
                             factual=np.stack(fac_rows), target=np.stack(tgt_rows))
