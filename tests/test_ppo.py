"""Controls for the PAIN-PPO glue: zero teaching, a known-answer lesson, and Gates 2-3 on decisions."""
import copy

import numpy as np
import torch

from pain.memory import CorrectionMemory, MemoryConfig, Record
from pain.ppo import Decision, PainPPO, pain_ppo_step
from pain.replay import FunctionReplay


def _policy(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))


def _ppo_loss(net, x, a, adv):
    logp = torch.log_softmax(net(x), -1)[torch.arange(len(a)), a]
    return -(logp * adv).mean()


def _data(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(32, 3, generator=g), torch.randint(0, 4, (32,), generator=g), torch.randn(32, generator=g)


def test_zero_teaching_is_bitwise_plain_ppo():
    net_a = _policy(0)
    net_b = copy.deepcopy(net_a)
    opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-2)
    opt_b = torch.optim.Adam(net_b.parameters(), lr=1e-2)
    mem = CorrectionMemory(MemoryConfig(n_min=2), key_fn=lambda s: tuple(np.round(s, 3)), discrete=True)
    layer = PainPPO(mem, rho=0.25, max_grad_norm=1.0)
    probs = lambda x: torch.softmax(net_a(x), -1)
    for step in range(10):
        x, a, adv = _data(step)
        info = layer.step(opt_a, _ppo_loss(net_a, x, a, adv), net_a.parameters(), probs, u=step)
        assert info.scale == 0.0
        opt_b.zero_grad()
        _ppo_loss(net_b, x, a, adv).backward()
        torch.nn.utils.clip_grad_norm_(net_b.parameters(), 1.0)
        opt_b.step()
    for p, q in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(p, q)


def test_single_lesson_raises_target_probability():
    """Known-answer teaching test: one authorized discrete lesson raises log p(a*) relative to plain PPO."""
    s_star = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    mem = CorrectionMemory(MemoryConfig(n_min=2), key_fn=lambda s: tuple(np.round(s, 3)), discrete=True)
    mem.observe(Record(state=s_star, realization="w1", factual=0, target=3, strength=1.0), u=0)
    mem.observe(Record(state=s_star, realization="w2", factual=1, target=3, strength=1.0), u=0)
    assert len(mem.authorized()) == 1
    x_star = torch.as_tensor(s_star)[None]
    results = {}
    for arm in ("ppo", "pain"):
        net = _policy(1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        layer = PainPPO(mem, rho=0.5, eta=0.9)
        for step in range(60):
            x, a, adv = _data(100 + step)
            loss = _ppo_loss(net, x, a, adv)
            if arm == "ppo":
                pain_ppo_step(opt, loss, net.parameters(), pain_loss=None, rho=0.5)
            else:
                info = layer.step(opt, loss, net.parameters(), lambda s: torch.softmax(net(s), -1), u=step)
                assert info.teaching_share <= 0.5 + 1e-6
        with torch.no_grad():
            results[arm] = float(torch.log_softmax(net(x_star), -1)[0, 3])
    assert results["pain"] > results["ppo"] + 0.5
    assert np.exp(results["pain"]) > 0.5


def test_refresh_runs_gates_two_and_three():
    reward = {0: -4.0, 1: 0.0, 2: -3.0}
    replay = FunctionReplay(lambda tape, t, a: tape + reward[int(a)])
    mem = CorrectionMemory(MemoryConfig(n_min=2, n_directions=3, a_min=0.4), key_fn=lambda s: s, discrete=True)
    layer = PainPPO(mem, rho=0.25)
    decisions = [Decision(state="hazard", realization=i, tape=float(10 * i), t=0, factual=0, probes=[1, 2])
                 for i in range(3)]
    decisions.append(Decision(state="hazard", realization=0, tape=0.0, t=1, factual=2, probes=[0, 1]))
    decisions.append(Decision(state="calm", realization=5, tape=0.0, t=0, factual=1, probes=[0, 2]))
    counts = layer.refresh(decisions, replay, u=0)
    # hazard from 0: gains (4, 1) -> a* = 1; from 2: gains (-1, 3) -> a* = 1; calm from 1: gains (-4, -3) -> none
    assert counts["decisions"] == 5 and counts["verified"] == 4
    assert counts["new_entry"] == 1 and counts["new_realization"] == 2 and counts["same_realization"] == 1
    e = mem["hazard"]
    assert e.target == 1 and e.n == 3 and mem.is_authorized(e)
    assert "calm" not in mem
