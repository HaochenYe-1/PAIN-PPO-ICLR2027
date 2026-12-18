"""Tests for the bounded residual parameterization (Appendix H)."""
import numpy as np
import pytest

from pain.actions import BoundedResidualMap


def test_round_trip_inside_range():
    m = BoundedResidualMap(scale=[0.5, 2.0], low=[-1.0, -10.0], high=[1.0, 10.0])
    a_ref = np.array([0.1, -0.3])
    a = np.array([0.3, 0.9])
    z = m.encode(a, a_ref=a_ref)
    np.testing.assert_allclose(m.decode(z, a_ref=a_ref), a, atol=1e-12)
    np.testing.assert_allclose(m.canonicalize(a, a_ref=a_ref), a, atol=1e-12)


def test_unreachable_target_is_clipped_to_boundary():
    m = BoundedResidualMap(scale=0.5, low=0.0, high=1.0, delta_z=1e-3)
    # physical bound reached before the residual saturates
    np.testing.assert_allclose(m.canonicalize(np.array([1.4]), a_ref=np.array([0.8])), [1.0], atol=1e-12)
    # residual saturates first: the representative is a_ref + scale (1 - delta_z)
    np.testing.assert_allclose(m.canonicalize(np.array([5.0]), a_ref=np.array([0.2])), [0.2 + 0.5 * 0.999],
                               atol=1e-12)


def test_canonicalization_is_idempotent():
    rng = np.random.default_rng(0)
    m = BoundedResidualMap(scale=[0.3, 0.7], low=[0.0, -1.0], high=[1.0, 1.0], reference=lambda s: s)
    for _ in range(500):
        s = rng.uniform([0.0, -1.0], [1.0, 1.0])
        a = rng.uniform(-3, 3, size=2)
        c = m.canonicalize(a, state=s)
        np.testing.assert_allclose(m.canonicalize(c, state=s), c, atol=1e-9)
        np.testing.assert_allclose(m.decode(m.to_latent(a, state=s), state=s), c, atol=1e-9)


def test_broken_inverse_is_detected():
    m = BoundedResidualMap(scale=1.0)
    m.encode = lambda a, state=None, a_ref=None: np.arctanh(np.clip(0.5 * np.asarray(a), -0.999, 0.999))
    with pytest.raises(AssertionError):
        m.canonicalize(np.array([0.6]))
