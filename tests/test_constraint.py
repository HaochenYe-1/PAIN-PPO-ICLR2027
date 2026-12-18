"""Known-answer tests for the one-sided constraints of Eq. (3)."""
import pytest
import torch

from pain.constraint import (constraint_loss, continuous_constraint_loss, continuous_psi, discrete_constraint_loss,
                             discrete_psi)

f64 = torch.float64


def test_continuous_psi_values():
    z_bad = torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=f64)
    z_tgt = torch.tensor([[2.0, 0.0], [2.0, 0.0]], dtype=f64)
    z = torch.tensor([[0.5, 7.0], [1.5, -3.0]], dtype=f64)
    # ||d|| = 2, eta ||d|| = 1, progress along d_hat = z_x; orthogonal movement is free
    psi = continuous_psi(z, z_bad, z_tgt, 0.5)
    assert psi.tolist() == [0.5, -0.5]


def test_continuous_psi_diagonal_direction():
    z_bad = torch.tensor([[1.0, 1.0]], dtype=f64)
    z_tgt = torch.tensor([[4.0, 5.0]], dtype=f64)          # d = (3, 4), ||d|| = 5
    z = torch.tensor([[1.0 + 0.6, 1.0 + 0.8]], dtype=f64)  # progress 1 along d_hat
    psi = continuous_psi(z, z_bad, z_tgt, 0.5)
    assert float(psi) == pytest.approx(2.5 - 1.0, abs=1e-14)


def test_zero_displacement_rejected():
    with pytest.raises(ValueError):
        continuous_psi(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2), 0.5)


def test_constraint_loss_weighted_and_one_sided():
    psi = torch.tensor([0.5, -1.0, 0.2], dtype=f64)
    w = torch.tensor([1.0, 3.0, 0.0], dtype=f64)
    loss = constraint_loss(psi, w, eps_num=0.0)
    assert float(loss) == pytest.approx(0.25 / 4.0, abs=1e-15)
    loss = constraint_loss(psi, w)
    assert float(loss) == pytest.approx(0.25 / (4.0 + 1e-8), abs=1e-15)
    assert float(constraint_loss(psi, None, eps_num=0.0)) == pytest.approx((0.25 + 0.04) / 3.0, abs=1e-15)


def test_satisfied_constraint_has_zero_gradient():
    z = torch.tensor([[1.5]], dtype=f64, requires_grad=True)
    loss = continuous_constraint_loss(z, torch.tensor([[0.0]], dtype=f64), torch.tensor([[2.0]], dtype=f64), 0.5)
    loss.backward()
    assert float(loss.detach()) == 0.0 and float(z.grad) == 0.0


def test_violated_constraint_gradient_points_along_correction():
    z = torch.tensor([[0.2, 0.0]], dtype=f64, requires_grad=True)
    loss = continuous_constraint_loss(z, torch.zeros(1, 2, dtype=f64), torch.tensor([[2.0, 0.0]], dtype=f64), 0.5,
                                      eps_num=0.0)
    loss.backward()
    # L = (1 - z_x)^2 -> dL/dz = (-2 (1 - 0.2), 0)
    assert z.grad[0].tolist() == pytest.approx([-1.6, 0.0])


def test_discrete_psi_index_and_set():
    probs = torch.tensor([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3]], dtype=f64)
    psi = discrete_psi(probs, torch.tensor([1, 2]), 0.5)
    assert psi.tolist() == pytest.approx([-0.1, 0.2])
    mask = torch.tensor([[False, True, True], [False, True, True]])
    psi = discrete_psi(probs, mask, 0.5)
    assert psi.tolist() == pytest.approx([-0.4, 0.0])


def test_discrete_loss_gradient_raises_target_probability():
    logits = torch.zeros(1, 3, dtype=f64, requires_grad=True)
    loss = discrete_constraint_loss(torch.softmax(logits, -1), torch.tensor([2]), 0.5, eps_num=0.0)
    loss.backward()
    assert float(loss.detach()) == pytest.approx((0.5 - 1 / 3) ** 2)
    assert logits.grad[0, 2] < 0 and logits.grad[0, 0] > 0 and logits.grad[0, 1] > 0
