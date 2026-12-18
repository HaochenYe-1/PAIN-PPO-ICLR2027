"""Known-answer tests for the replay interface, Gate 1 and Gate 2 (Eq. (1), Eq. (2))."""
import math

import numpy as np
import pytest

from pain.replay import FunctionReplay, check_replay_consistency, paired_gains
from pain.verify import (axis_probes, excess_gains, select_tail, verify_continuous, verify_decision,
                         verify_discrete)


# ---------------------------------------------------------------- Eq. (1)
def _additive_replay(f):
    """J(a; omega, t) = X(omega) + f(a): an exogenous term the action does not control."""
    return FunctionReplay(lambda tape, t, a: tape["X"] + f(a))


def test_paired_gain_cancels_exogenous_term():
    f = lambda a: -abs(float(a) - 0.3)
    replay = _additive_replay(f)
    cands = [0.0, 0.2, 0.5]
    g1 = paired_gains(replay, {"X": 100.0}, 0, 0.9, cands)
    g2 = paired_gains(replay, {"X": -57.25}, 0, 0.9, cands)
    expected = np.array([f(a) - f(0.9) for a in cands])
    np.testing.assert_allclose(g1, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(g2, expected, rtol=0, atol=1e-12)


def test_replay_consistency_positive_and_negative_control():
    replay = _additive_replay(lambda a: 2.0 * a)
    assert check_replay_consistency(replay, {"X": 1.5}, 0, 0.25, logged_return=2.0)
    assert not check_replay_consistency(replay, {"X": 1.5}, 0, 0.25, logged_return=2.1)
    counter = {"n": 0}

    def unpaired(tape, t, a):            # fresh noise on every call: not a valid replay
        counter["n"] += 1
        return a + counter["n"]

    assert not check_replay_consistency(FunctionReplay(unpaired), None, 0, 0.0)


# ---------------------------------------------------------------- Gate 1
def test_select_tail_quantile_and_floor():
    r = np.array([5.0, -3.0, 0.0, -10.0, 2.0, -1.0, 7.0, 3.0, -4.0, 1.0])
    np.testing.assert_array_equal(select_tail(r, quantile=0.2), [3, 8])     # 0.2-quantile is -3.2
    assert np.all(r[select_tail(r, quantile=0.2)] <= np.quantile(r, 0.2))
    np.testing.assert_array_equal(select_tail(r, floor=-2.0), [1, 3, 8])
    with pytest.raises(ValueError):
        select_tail(r)
    with pytest.raises(ValueError):
        select_tail(r, quantile=0.1, floor=0.0)


# ---------------------------------------------------------------- Eq. (2)
def test_two_positive_probes_only_better_keeps_positive_excess():
    h, g_com = excess_gains([3.0, 1.0])
    assert g_com == 2.0                       # median of two = their mean
    np.testing.assert_array_equal(h, [1.0, 0.0])


def test_common_gain_is_zero_when_median_negative():
    h, g_com = excess_gains([2.0, -1.0, -3.0])
    assert g_com == 0.0
    np.testing.assert_array_equal(h, [2.0, 0.0, 0.0])


def test_noise_tolerance_is_subtracted():
    h, g_com = excess_gains([2.0, -1.0, -3.0], eps_noise=0.5)
    np.testing.assert_array_equal(h, [1.5, 0.0, 0.0])
    h, _ = excess_gains([0.4, -1.0, -3.0], eps_noise=0.5)
    np.testing.assert_array_equal(h, [0.0, 0.0, 0.0])


def test_target_is_excess_weighted_average():
    a0 = np.array([1.0, 2.0])
    probes = a0 + np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    # gains (2, 4, -5): median 2 -> h = (0, 2, 0)
    c = verify_continuous(a0, probes, [2.0, 4.0, -5.0])
    np.testing.assert_allclose(c.target, [1.0, 3.0])
    # a fourth probe gives two positive excess gains
    probes4 = a0 + np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    c = verify_continuous(a0, probes4, [3.0, 5.0, -1.0, -1.0])     # median 1 -> h = (2, 4, 0, 0)
    np.testing.assert_allclose(c.target, a0 + np.array([2.0, 4.0]) / 6.0)
    np.testing.assert_allclose(c.excess, [2.0, 4.0, 0.0, 0.0])


def test_opposing_probes_cancel():
    a0 = np.zeros(2)
    probes = np.array([[0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]])
    # +x and -x help equally: median 2.5 -> h = (2.5, 2.5, 0, 0); displacements cancel
    assert verify_continuous(a0, probes, [5.0, 5.0, 0.0, 0.0], strength_scale=1.0) is None
    assert verify_continuous(a0, probes, [5.0, 5.0, 0.0, 0.0]) is None


def test_all_excess_zero_gives_no_correction():
    a0 = np.zeros(1)
    assert verify_continuous(a0, [[0.2], [-0.2]], [1.0, 1.0]) is None      # equal gains: h = 0
    assert verify_continuous(a0, [[0.2], [-0.2]], [-1.0, -2.0]) is None
    assert verify_discrete(0, [1, 2], [1.0, 1.0]) is None


def test_strength_headroom_and_clarity_continuous():
    a0 = np.zeros(2)
    probes = np.array([[0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]])
    c = verify_continuous(a0, probes, [3.0, -1.0, -1.0, -1.0], strength_scale=2.0, eps_num=0.0)
    # median -1 -> G_com 0 -> h = (3, 0, 0, 0)
    assert c.h_max == 3.0
    assert c.clarity == pytest.approx(1.0, abs=1e-15)
    assert c.strength == pytest.approx(1.0 - math.exp(-1.5), abs=1e-15)
    # two orthogonal helpful directions with equal excess: C_dir = 1/sqrt(2)
    c = verify_continuous(a0, probes, [3.0, -1.0, 3.0, -1.0], strength_scale=2.0, eps_num=0.0)
    # median 1 -> h = (2, 0, 2, 0)
    assert c.clarity == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-15)
    assert c.strength == pytest.approx((1.0 - math.exp(-1.0)) / math.sqrt(2.0), abs=1e-15)
    np.testing.assert_allclose(c.target, [0.05, 0.05])


def test_strength_off_gives_unit_strength():
    c = verify_continuous(np.zeros(1), [[0.2], [-0.2]], [1.0, -1.0])
    assert c.strength == 1.0


def test_negligible_strength_is_discarded():
    c = verify_continuous(np.zeros(1), [[0.2], [-0.2]], [1e-9, -1.0], strength_scale=1.0)
    assert c is None


def test_discrete_target_is_best_alternative():
    c = verify_discrete(0, [1, 2, 3], [4.0, 1.0, -2.0], strength_scale=1.0, eps_num=0.0)
    # median 1 -> h = (3, 0, 0)
    assert c.target == 1
    assert c.h_max == 3.0
    assert c.clarity == pytest.approx(1.0, abs=1e-15)
    assert c.strength == pytest.approx(1.0 - math.exp(-3.0), abs=1e-15)
    c = verify_discrete(3, [0, 1, 2], [2.0, 5.0, 5.0], eps_num=0.0)
    # median 5 -> h = (0, 0, 0): equal best alternatives share the common gain
    assert c is None
    c = verify_discrete(3, [0, 1, 2, 4], [6.0, 6.0, 0.0, 0.0], eps_num=0.0)
    # median 3 -> h = (3, 3, 0, 0): first best on ties, clarity 1/sqrt(2)
    assert c.target == 0
    assert c.clarity == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-15)


def test_axis_probes_respect_bounds():
    p = axis_probes([0.0, 0.5], 0.2, low=0.0, high=1.0)
    np.testing.assert_allclose(p, [[0.2, 0.5], [0.0, 0.7], [0.0, 0.3]])
    p = axis_probes([0.3], 0.2)
    np.testing.assert_allclose(p, [[0.5], [0.1]])


def test_verify_decision_end_to_end():
    # J = X + reward(a); action 2 is the fix at this decision.
    reward = {0: -4.0, 1: 0.0, 2: -3.0}
    replay = FunctionReplay(lambda tape, t, a: tape + reward[int(a)])
    c = verify_decision(replay, 17.0, 3, 0, [1, 2], discrete=True)
    # gains (4, 1): median 2.5 -> h = (1.5, 0)
    assert c.target == 1 and c.h_max == 1.5
