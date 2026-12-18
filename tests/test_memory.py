"""Known-answer tests for Gate 3 and the memory weights (Appendix H)."""
import math

import numpy as np
import pytest
from scipy import stats

from pain.memory import (CorrectionMemory, MemoryConfig, Record, agreement_score, entry_strength,
                         forgetting_rate, statistical_agreement)


def key_of(state):
    return state["key"]


def crec(key, rid, factual, target, strength=1.0, gain=1.0, tag=None):
    return Record(state={"key": key, "tag": tag}, realization=rid, factual=np.atleast_1d(factual),
                  target=np.atleast_1d(target), strength=strength, gain=gain)


def drec(key, rid, factual, target, strength=1.0, gain=1.0):
    return Record(state={"key": key}, realization=rid, factual=factual, target=target,
                  strength=strength, gain=gain)


# ---------------------------------------------------------------- the four record rules
def test_rule4_new_state_opens_pending_entry():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    assert m.observe(crec("s", "w1", 0.5, 0.7, strength=0.8), u=3) == "new_entry"
    e = m["s"]
    assert e.n == 1 and not m.is_authorized(e) and m.weight(e, 3) == 0.0
    assert e.last_verified == 3
    assert m.constraint_set(3) is None


def test_rule1_same_realization_keeps_stronger_and_does_not_count():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7, strength=0.4, tag="a"), u=0)
    assert m.observe(crec("s", "w1", 0.5, 0.9, strength=0.9, tag="b"), u=5) == "same_realization"
    e = m["s"]
    assert e.n == 1 and e.support["w1"].strength == 0.9 and e.support["w1"].state["tag"] == "b"
    assert e.last_verified == 0                         # not a re-verification on a new realization
    m.observe(crec("s", "w1", 0.5, 0.6, strength=0.2, tag="c"), u=6)
    assert e.n == 1 and e.support["w1"].strength == 0.9   # weaker record does not replace
    np.testing.assert_allclose(e.factual, [0.5])
    np.testing.assert_allclose(e.target, [0.7])        # averages unchanged by rule 1


def test_rule2_new_realization_weighted_average_and_count():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7), u=0)
    assert m.observe(crec("s", "w2", 0.3, 0.6), u=4) == "new_realization"
    e = m["s"]
    assert e.n == 2 and e.last_verified == 4
    np.testing.assert_allclose(e.factual, [0.4], atol=1e-15)
    np.testing.assert_allclose(e.target, [0.65], atol=1e-15)
    m.observe(crec("s", "w3", 0.1, 0.4), u=7)          # weights n_j : 1 = 2 : 1
    np.testing.assert_allclose(e.factual, [(2 * 0.4 + 0.1) / 3], atol=1e-15)
    np.testing.assert_allclose(e.target, [(2 * 0.65 + 0.4) / 3], atol=1e-15)
    assert e.n == 3


def test_rule3_opposite_direction_demotes_and_counts_against():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7, strength=0.8), u=0)
    m.observe(crec("s", "w2", 0.5, 0.8, strength=0.6), u=1)
    assert m.observe(crec("s", "w3", 0.5, 0.2, strength=0.5), u=2) == "opposite"
    e = m["s"]
    assert e.n == 2
    assert e.support["w1"].strength == pytest.approx(0.8 * 0.75, abs=1e-15)
    assert e.support["w2"].strength == pytest.approx(0.6 * 0.75, abs=1e-15)
    s, leads = m.share(e)
    assert s == pytest.approx(2 / 3) and leads
    assert e.last_verified == 1


def test_continuous_direction_uses_cosine():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    m.observe(crec("s", "w1", [0.0, 0.0], [1.0, 0.0]), u=0)
    assert m.observe(crec("s", "w2", [0.0, 0.0], [1.0, 0.9]), u=0) == "new_realization"   # cos > 0
    # the entry now points along (1, 0.45); (-1, 0.5) has a negative cosine with it
    assert m.observe(crec("s", "w3", [0.0, 0.0], [-1.0, 0.5]), u=0) == "opposite"


def test_discrete_rules_and_no_label_averaging():
    m = CorrectionMemory(MemoryConfig(n_min=2, n_directions=4, a_min=0.47), key_of, discrete=True)
    assert m.observe(drec(7, "w1", 0, 2), u=0) == "new_entry"
    assert m.observe(drec(7, "w2", 3, 2), u=0) == "new_realization"
    assert m.observe(drec(7, "w3", 0, 1), u=0) == "opposite"
    e = m[7]
    assert e.target == 2 and e.n == 2
    assert e.against == {1: {"w3": 1.0}}


# ---------------------------------------------------------------- authorization
def test_support_floor_boundary():
    m = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.4), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7), u=0)
    assert not m.is_authorized(m["s"])                  # n_j = 1 < n_min even with A_j = 1
    m.observe(crec("s", "w2", 0.5, 0.7), u=0)
    assert m.is_authorized(m["s"])                      # n_j = 2


@pytest.mark.parametrize("n_sup,n_opp,a_min,expected", [
    (3, 1, 0.5, True),     # s = 0.75 -> A = 0.5, exactly at threshold
    (2, 1, 0.5, False),    # s = 2/3  -> A = 1/3
    (7, 3, 0.4, True),     # s = 0.7  -> A = 0.4 (floating boundary, covered by tol)
    (6, 3, 0.4, False),    # s = 2/3  -> A = 1/3
])
def test_agreement_threshold_boundary(n_sup, n_opp, a_min, expected):
    m = CorrectionMemory(MemoryConfig(n_min=2, a_min=a_min, n_directions=2), key_of, discrete=False)
    for i in range(n_sup):
        m.observe(crec("s", f"p{i}", 0.5, 0.7), u=0)
    for i in range(n_opp):
        m.observe(crec("s", f"o{i}", 0.5, 0.3, strength=0.0), u=0)
    assert m.is_authorized(m["s"]) is expected


def test_agreement_counts_realizations_not_records():
    m = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.4), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7), u=0)
    m.observe(crec("s", "w2", 0.5, 0.7), u=0)
    for _ in range(5):                                  # one opposing realization seen five times
        m.observe(crec("s", "o1", 0.5, 0.3, strength=0.0), u=0)
    assert m.share(m["s"])[0] == pytest.approx(2 / 3)
    assert m["s"].n_opposing_records == 5


def test_agreement_score_formula():
    assert agreement_score(0.5, 2) == 0.0
    assert agreement_score(1.0, 2) == 1.0
    assert agreement_score(0.75, 2) == 0.5
    assert agreement_score(0.6, 4) == pytest.approx((0.6 - 0.25) / 0.75)
    assert agreement_score(0.25, 4) == 0.0


def test_gain_weighted_share():
    cfg = MemoryConfig(n_min=2, a_min=0.47, n_directions=4, share="gain")
    m = CorrectionMemory(cfg, key_of, discrete=True)
    m.observe(drec(1, "w1", 0, 2, gain=2.0), u=0)
    m.observe(drec(1, "w2", 0, 2, gain=2.0), u=0)
    m.observe(drec(1, "w3", 0, 3, gain=3.0, strength=0.0), u=0)
    s, leads = m.share(m[1])
    assert s == pytest.approx(4 / 7) and leads
    assert not m.is_authorized(m[1])                    # A = (4/7 - 1/4) / (3/4) = 0.4286 < 0.47
    m.observe(drec(1, "w4", 0, 2, gain=2.0), u=0)
    assert m.share(m[1])[0] == pytest.approx(6 / 9)
    assert m.is_authorized(m[1])                        # A = 0.5556


def test_leading_direction_required():
    m = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.0, n_directions=4), key_of, discrete=True)
    m.observe(drec(1, "w1", 0, 2), u=0)
    m.observe(drec(1, "w2", 0, 2), u=0)
    for i in range(3):
        m.observe(drec(1, f"o{i}", 0, 3, strength=0.0), u=0)
    s, leads = m.share(m[1])
    assert s == pytest.approx(0.4) and not leads
    assert agreement_score(s, 4) > 0.0
    assert not m.is_authorized(m[1])


# ---------------------------------------------------------------- strengths, weights, forgetting
def test_saturation_39_and_78_percent():
    assert entry_strength(1.0, 1, 2.0) == pytest.approx(1 - math.exp(-0.5))
    assert round(entry_strength(1.0, 1, 2.0), 2) == 0.39
    assert round(entry_strength(1.0, 3, 2.0), 2) == 0.78
    m = CorrectionMemory(MemoryConfig(n_min=2, n_scale=2.0), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7, strength=0.5), u=0)
    assert m.strength(m["s"]) == pytest.approx(0.5 * (1 - math.exp(-0.5)))
    m.observe(crec("s", "w2", 0.5, 0.7, strength=0.7), u=0)
    m.observe(crec("s", "w3", 0.5, 0.7, strength=0.9), u=0)
    assert m.strength(m["s"]) == pytest.approx(0.7 * (1 - math.exp(-1.5)))


def test_forgetting_rate_and_weight():
    assert forgetting_rate(0.5, 0.9, 0.99) == pytest.approx(0.95)
    assert forgetting_rate(1.0, 0.9, 0.99) == 0.99
    assert forgetting_rate(0.3, None, None) == 1.0
    m = CorrectionMemory(MemoryConfig(n_min=2, n_scale=2.0, gamma_min=0.9, gamma_max=0.99), key_of, discrete=False)
    m.observe(crec("s", "w1", 0.5, 0.7, strength=1.0), u=0)
    m.observe(crec("s", "w2", 0.5, 0.7, strength=1.0), u=2)
    e = m["s"]
    p = 1 - math.exp(-1.0)
    g = 0.9 + 0.1 * p
    assert m.weight(e, 2) == pytest.approx(p)
    assert m.weight(e, 7) == pytest.approx(p * g ** 5)
    m.observe(crec("s", "w3", 0.5, 0.7, strength=1.0), u=7)      # re-verification resets the age
    p3 = 1 - math.exp(-1.5)
    assert m.weight(e, 7) == pytest.approx(p3)


def test_equal_weights_option():
    m = CorrectionMemory(MemoryConfig(n_min=2, equal_weights=True), key_of, discrete=True)
    m.observe(drec(1, "w1", 0, 2, strength=0.3), u=0)
    assert m.weight(m[1], 0) == 0.0                     # pending
    m.observe(drec(1, "w2", 0, 2, strength=0.3), u=0)
    assert m.weight(m[1], 0) == 1.0


# ---------------------------------------------------------------- statistical gate
def test_statistical_agreement_hand_example():
    r = statistical_agreement([1.0, 1.0, -1.0, 1.0])
    assert r.agreement == 0.5 and r.m_eff == 4.0 and r.statistic == 1.0
    assert r.c_n == pytest.approx(math.sqrt(4 / (3 + 1.645 ** 2)))
    assert not r.passed
    r = statistical_agreement([0.0, 0.0, 0.0])
    assert not r.passed and r.agreement == 0.0


def test_statistical_agreement_equals_lower_confidence_bound():
    rng = np.random.default_rng(0)
    n_checked = 0
    for _ in range(4000):
        n = int(rng.integers(2, 200))
        d = rng.normal(rng.normal(0.0, 0.3), 1.0, size=n) * (rng.random(n) < rng.uniform(0.05, 1.0))
        if not np.any(d):
            continue
        lcb = d.mean() - 1.645 * d.std(ddof=1) / math.sqrt(n)
        if abs(lcb) < 1e-9:
            continue
        assert statistical_agreement(d).passed == bool(lcb > 0)
        n_checked += 1
    assert n_checked > 3000


def test_default_z_is_one_sided_95_percent_normal_quantile():
    assert stats.norm.ppf(0.95) == pytest.approx(1.645, abs=6e-4)


def test_c_n_range():
    for n in (40, 100, 1500):
        c = statistical_agreement(np.ones(n)).c_n
        assert 0.979 <= c < 1.0


def test_memory_statistical_gate():
    cfg = MemoryConfig(n_min=40, gate="statistical", n_scale=40.0)
    m = CorrectionMemory(cfg, key_of, discrete=True)
    m.observe(drec(5, "w1", 0, 3), u=0)
    assert not m.is_authorized(m[5])
    rng = np.random.default_rng(1)
    d = np.where(rng.random(39) < 0.3, 1.0, 0.0)
    m.set_retest(5, d)
    assert not m.is_authorized(m[5])                    # n = 39 < 40
    m.set_retest(5, np.append(d, 1.0))
    assert m.is_authorized(m[5])
    assert m.strength(m[5]) == pytest.approx(1.0 * (1 - math.exp(-1.0)))
    m.set_retest(5, np.concatenate([np.ones(20), -np.ones(20)]))
    assert not m.is_authorized(m[5])


# ---------------------------------------------------------------- constraint rows
def test_constraint_set_rows_and_weights():
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=False)
    m.observe(crec("a", "w1", 0.5, 0.7, tag=1), u=0)
    m.observe(crec("a", "w2", 0.3, 0.5, tag=2), u=0)
    m.observe(crec("b", "w1", 0.1, 0.0), u=0)           # pending, excluded
    cs = m.constraint_set(0)
    assert cs.keys == ["a"] and len(cs) == 1
    np.testing.assert_allclose(cs.factual, [[0.4]], atol=1e-15)
    np.testing.assert_allclose(cs.target, [[0.6]], atol=1e-15)
    w = m.weight(m["a"], 0)
    np.testing.assert_allclose(cs.weights, [w])
    cs = m.constraint_set(0, state_mode="all")
    assert len(cs) == 2 and [s["tag"] for s in cs.states] == [1, 2]
    np.testing.assert_allclose(cs.weights, [w / 2, w / 2])
    cs = m.constraint_set(0, to_latent=lambda s, a: 2.0 * np.asarray(a))
    np.testing.assert_allclose(cs.factual, [[0.8]], atol=1e-15)


def test_discrete_set_target_mask():
    import torch
    m = CorrectionMemory(MemoryConfig(n_min=2), key_of, discrete=True)
    m.observe(drec(1, "w1", 0, {2, 3}), u=0)
    m.observe(drec(1, "w2", 0, frozenset({3, 2})), u=0)
    cs = m.constraint_set(0)
    assert cs.target == [frozenset({2, 3})]
    mask = cs.target_mask(4)
    assert mask.tolist() == [[False, False, True, True]]
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    # psi = 0.5 - 0.7 < 0: satisfied
    assert float(cs.loss(probs, eta=0.5)) == 0.0
    assert float(cs.loss(probs, eta=0.9)) == pytest.approx(0.2 ** 2 * cs.weights[0] / (cs.weights[0] + 1e-8), rel=1e-6)


def test_invalid_records_rejected():
    m = CorrectionMemory(MemoryConfig(), key_of, discrete=False)
    with pytest.raises(ValueError):
        m.observe(crec("s", "w1", 0.5, 0.5), u=0)
    md = CorrectionMemory(MemoryConfig(), key_of, discrete=True)
    with pytest.raises(ValueError):
        md.observe(drec(1, "w1", 2, 2), u=0)
