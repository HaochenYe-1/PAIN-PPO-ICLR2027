"""Known-answer tests for the capped update of Eq. (4)."""
import pytest
import torch

from pain.update import capped_correction, compose, pain_backward

f64 = torch.float64


def test_cap_binds():
    g_a = torch.tensor([3.0, 4.0], dtype=f64)
    g_p = torch.tensor([1.0, 0.0], dtype=f64)
    g, info = compose(g_a, g_p, alpha=1000.0, rho=0.25)
    # ||g_A|| = 5, cap = 1.25 < ||alpha g_P|| = 1000 -> g_corr = 1.25 g_P / ||g_P||
    assert g.tolist() == pytest.approx([4.25, 4.0], abs=1e-15)
    assert info.cap_binding and info.scale == pytest.approx(1.25 / 1000.0)
    assert info.teaching_share == pytest.approx(0.25, abs=1e-15)
    assert info.correction_norm == pytest.approx(1.25, abs=1e-15)
    assert info.cosine == pytest.approx(0.6, abs=1e-15)


def test_cap_does_not_bind():
    g_a = torch.tensor([3.0, 4.0], dtype=f64)
    g_p = torch.tensor([0.1, 0.0], dtype=f64)
    g, info = compose(g_a, g_p, alpha=1.0, rho=1.0)
    assert g.tolist() == pytest.approx([3.1, 4.0], abs=1e-15)
    assert not info.cap_binding and info.scale == 1.0
    assert info.teaching_share == pytest.approx(0.1 / 5.0, abs=1e-15)


def test_zero_pain_gradient_gives_zero_correction_bitwise():
    g_a = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    g_corr, info = capped_correction(g_a, torch.zeros(1000), 1000.0, 0.25)
    assert torch.count_nonzero(g_corr) == 0 and info.scale == 0.0
    g, _ = compose(g_a, torch.zeros(1000), 1000.0, 0.25)
    assert torch.equal(g, g_a)


def test_zero_ppo_gradient_gives_zero_correction():
    g, info = compose(torch.zeros(3), torch.ones(3), 1000.0, 0.25)
    assert torch.count_nonzero(g) == 0 and info.scale == 0.0


def test_norm_bound_random():
    gen = torch.Generator().manual_seed(1)
    for _ in range(200):
        g_a = torch.randn(50, generator=gen, dtype=f64) * torch.rand(1, generator=gen, dtype=f64) * 10
        g_p = torch.randn(50, generator=gen, dtype=f64) * torch.rand(1, generator=gen, dtype=f64)
        alpha = float(10 ** torch.empty(1).uniform_(-2, 4, generator=gen))
        rho = float(torch.empty(1).uniform_(0.01, 2.0, generator=gen))
        g_corr, info = capped_correction(g_a, g_p, alpha, rho)
        assert float(g_corr.norm()) <= rho * float(g_a.norm()) * (1 + 1e-12)
        expected = alpha * min(1.0, rho * float(g_a.norm()) / (alpha * float(g_p.norm())))
        assert torch.allclose(g_corr, expected * g_p, rtol=1e-12, atol=0)


def _model_and_losses(seed=0):
    torch.manual_seed(seed)
    actor = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    critic = torch.nn.Linear(4, 1)
    x = torch.randn(16, 4)
    a = torch.randint(0, 3, (16,))
    adv = torch.randn(16)

    def ppo_loss():
        logp = torch.log_softmax(actor(x), -1)[torch.arange(16), a]
        return -(logp * adv).mean() + 0.5 * (critic(x).squeeze(-1) - adv).pow(2).mean()

    def pain_loss():
        p = torch.softmax(actor(x[:3]), -1)[:, 0]
        return torch.clamp(0.9 - p, min=0).pow(2).mean()

    return actor, critic, ppo_loss, pain_loss


@pytest.mark.parametrize("clip", [None, 0.05])
def test_empty_memory_is_bitwise_plain_backward(clip):
    actor, critic, ppo_loss, _ = _model_and_losses()
    params = list(actor.parameters()) + list(critic.parameters())
    info = pain_backward(ppo_loss(), None, actor.parameters(), rho=0.25, other_params=critic.parameters(),
                         max_grad_norm=clip)
    got = [p.grad.clone() for p in params]
    for p in params:                                     # reference: ordinary backward on the same model
        p.grad = None
    ppo_loss().backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(params, clip)
    for g, p in zip(got, params):
        assert torch.equal(g, p.grad)
    assert info.scale == 0.0 and info.correction_norm == 0.0


def test_pain_loss_without_violation_is_bitwise_plain_backward():
    actor, critic, ppo_loss, _ = _model_and_losses()
    p_sat = torch.softmax(actor(torch.zeros(1, 4)), -1)[:, 0]
    zero_pain = torch.clamp(0.0 - p_sat, min=0).pow(2).mean()        # satisfied: value 0, gradient 0
    pain_backward(ppo_loss(), zero_pain, actor.parameters(), rho=0.25, other_params=critic.parameters())
    got = [p.grad.clone() for p in list(actor.parameters()) + list(critic.parameters())]
    actor_b, critic_b, ppo_b, _ = _model_and_losses()
    ppo_b().backward()
    for g, q in zip(got, list(actor_b.parameters()) + list(critic_b.parameters())):
        assert torch.equal(g, q.grad)


def test_pain_backward_composition_and_other_params():
    actor, critic, ppo_loss, pain_loss = _model_and_losses()
    ap, cp = list(actor.parameters()), list(critic.parameters())
    info = pain_backward(ppo_loss(), pain_loss(), ap, rho=0.25, alpha=1000.0, other_params=cp)
    got_a = torch.cat([p.grad.reshape(-1) for p in ap])
    got_c = torch.cat([p.grad.reshape(-1) for p in cp])
    g_a = torch.cat([g.reshape(-1) for g in torch.autograd.grad(ppo_loss(), ap)])
    g_c = torch.cat([g.reshape(-1) for g in torch.autograd.grad(ppo_loss(), cp)])
    g_p = torch.cat([g.reshape(-1) for g in torch.autograd.grad(pain_loss(), ap)])
    scale = min(1.0, 0.25 * float(g_a.norm()) / (1000.0 * float(g_p.norm())))
    assert torch.equal(got_c, g_c)                       # critic: PPO gradient only
    assert torch.allclose(got_a, g_a + 1000.0 * scale * g_p, rtol=1e-6, atol=1e-9)
    assert info.ppo_norm == pytest.approx(float(g_a.norm()), rel=1e-6)   # cap norm over actor only
    assert info.cap_binding and info.teaching_share == pytest.approx(0.25, rel=1e-5)


def test_regularization_form():
    """g_final = grad(L_PPO + beta L_P) with beta = alpha * scale (Proposition, adaptive regularization)."""
    actor, critic, ppo_loss, pain_loss = _model_and_losses(3)
    ap = list(actor.parameters())
    info = pain_backward(ppo_loss(), pain_loss(), ap, rho=0.1, alpha=1000.0)
    got = torch.cat([p.grad.reshape(-1) for p in ap])
    beta = 1000.0 * info.scale
    want = torch.cat([g.reshape(-1) for g in torch.autograd.grad(ppo_loss() + beta * pain_loss(), ap)])
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-8)


def test_clip_matches_torch():
    actor, critic, ppo_loss, pain_loss = _model_and_losses(5)
    ap, cp = list(actor.parameters()), list(critic.parameters())
    info = pain_backward(ppo_loss(), pain_loss(), ap, rho=0.5, other_params=cp, max_grad_norm=1e-3)
    total = torch.cat([p.grad.reshape(-1) for p in ap + cp]).norm()
    assert float(total) == pytest.approx(1e-3, rel=1e-5)
    assert info.total_norm is not None and info.total_norm > 1e-3
