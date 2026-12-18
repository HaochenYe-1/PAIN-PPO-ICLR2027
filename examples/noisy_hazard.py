"""Usage example: PAIN-PPO versus PPO on a small replayable task.

This script only demonstrates how the ``pain`` package plugs into a PPO loop.
It does not reproduce any number of the paper.

The task
--------
An episode has ``T = 8`` steps. At each step the situation is drawn from the
tape: one of four contexts, and with probability 0.02 a hazard. The agent picks
one of three actions. Step rewards are small:

    normal situation:  action 0 -> +0.5, action 1 -> 0, action 2 -> +0.25
    hazard situation:  action 0 -> -4,   action 1 -> 0, action 2 -> -3

and every episode also receives an exogenous shock ``xi ~ N(0, 10^2)`` that no
action controls. Returns are dominated by the shock, so PPO sees the rare,
avoidable hazard loss only through noisy episode returns, while the frequent
normal situations pull the shared network toward action 0 everywhere. Action 1
at a hazard is the avoidable fix. When hazards are frequent (probability 0.1
with a shock of standard deviation 6), plain PPO learns the fix within the same
budget and both arms end at the same policy.

The tape stores the situations, the exogenous shock and the uniforms used to
sample actions, so an episode can be replayed exactly with one action changed
(the continuation policy is the frozen snapshot that collected the batch).
Paired replay removes the shock, and PAIN stores, authorizes and retains the
verified correction "take action 1 at a hazard".

Run::

    python examples/noisy_hazard.py              # one seed, both arms
    python examples/noisy_hazard.py --seeds 0 1 2 3 4

Two runs with the same seed print identical output, including the parameter digests.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from pain import (CorrectionMemory, Decision, FunctionReplay, MemoryConfig, PainPPO, pain_ppo_step,
                  select_tail)

T = 8
N_CTX = 4
N_ACTIONS = 3
P_HAZARD = 0.02
NOISE_SD = 10.0
R_NORMAL = np.array([0.5, 0.0, 0.25])
R_HAZARD = np.array([-4.0, 0.0, -3.0])
FIX, BAD = 1, 0


# ----------------------------------------------------------------------------- environment
def obs_table() -> np.ndarray:
    """Observation of each situation (context, hazard): one-hot context and a hazard flag."""
    o = np.zeros((N_CTX, 2, N_CTX + 1), np.float32)
    for c in range(N_CTX):
        for h in range(2):
            o[c, h, c] = 1.0
            o[c, h, N_CTX] = float(h)
    return o


OBS = obs_table()


def make_tape(rng: np.random.Generator) -> dict:
    return dict(ctx=rng.integers(0, N_CTX, T), haz=(rng.random(T) < P_HAZARD).astype(np.int64),
                u=rng.random(T), xi=float(rng.normal(0.0, NOISE_SD)))


def sample(probs_row: np.ndarray, u: float) -> int:
    """Inverse-CDF sampling with a recorded uniform."""
    return int(min(np.searchsorted(np.cumsum(probs_row), u, side="right"), N_ACTIONS - 1))


def run_episode(tape: dict, table: np.ndarray, t_force: int = -1, a_force: int = -1):
    """Play one episode from its tape under the probability table ``table[ctx, haz]``.

    If ``t_force >= 0`` the action at that step is replaced by ``a_force``; every
    other action is sampled from the same recorded uniforms (the fixed continuation rule).
    """
    ret, acts = tape["xi"], []
    for t in range(T):
        c, h = int(tape["ctx"][t]), int(tape["haz"][t])
        a = a_force if t == t_force else sample(table[c, h], tape["u"][t])
        ret += (R_HAZARD if h else R_NORMAL)[a]
        acts.append(a)
    return ret, acts


def expected_step_reward(table: np.ndarray) -> tuple[float, float]:
    """Exact expected action-dependent reward per episode: (from normal steps, from hazard steps)."""
    normal = T * (1 - P_HAZARD) * float(np.mean(table[:, 0, :] @ R_NORMAL))
    hazard = T * P_HAZARD * float(np.mean(table[:, 1, :] @ R_HAZARD))
    return normal, hazard


# ----------------------------------------------------------------------------- PPO
class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(N_CTX + 1, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, N_ACTIONS))

    def forward(self, x):
        return self.net(x)

    def table(self) -> np.ndarray:
        with torch.no_grad():
            p = torch.softmax(self(torch.as_tensor(OBS.reshape(-1, N_CTX + 1))), -1)
        return p.numpy().astype(np.float64).reshape(N_CTX, 2, N_ACTIONS)


def ppo_loss(policy, x, a, adv, logp_old, clip=0.2):
    logp = torch.log_softmax(policy(x), -1)[torch.arange(len(a)), a]
    ratio = torch.exp(logp - logp_old)
    return -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()


def train(seed: int, use_pain: bool, n_updates: int = 80, batch: int = 64, epochs: int = 4, lr: float = 3e-3,
          rho: float = 0.25, log_every: int = 20):
    torch.manual_seed(seed)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    memory = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.4, n_directions=N_ACTIONS, n_scale=2.0),
                              key_fn=lambda s: (int(np.argmax(s[:N_CTX])), int(s[N_CTX])), discrete=True)
    layer = PainPPO(memory, rho=rho, eta=0.5, alpha=1000.0, max_grad_norm=1.0,
                    verify_kwargs=dict(eps_noise=0.0, strength_scale=1.0))
    probs_fn = lambda states: torch.softmax(policy(states), -1)
    curve, replay_ok, replay_n, n_tape = [], 0, 0, 0
    for u in range(n_updates):
        snapshot = policy.table()                                   # theta_u, collects the batch
        tapes = [make_tape(rng) for _ in range(batch)]
        rets, X, A = [], [], []
        for tp in tapes:
            r, acts = run_episode(tp, snapshot)
            rets.append(r)
            for t in range(T):
                X.append(OBS[tp["ctx"][t], tp["haz"][t]])
                A.append(acts[t])
        rets = np.asarray(rets)
        adv = np.repeat((rets - rets.mean()) / (rets.std() + 1e-8), T)
        x = torch.as_tensor(np.stack(X))
        a = torch.as_tensor(np.asarray(A, np.int64))
        adv_t = torch.as_tensor(adv, dtype=torch.float32)
        with torch.no_grad():
            logp_old = torch.log_softmax(policy(x), -1)[torch.arange(len(a)), a]
        # ---- update with the capped correction (memory M_{u-1}) ----
        cs = layer.constraint_set(u) if use_pain else None
        for _ in range(epochs):
            loss = ppo_loss(policy, x, a, adv_t, logp_old)
            if use_pain:
                layer.step(opt, loss, policy.parameters(), probs_fn, u, constraint_set=cs)
            else:
                pain_ppo_step(opt, loss, policy.parameters(), pain_loss=None, rho=rho, max_grad_norm=1.0)
        # ---- memory refresh on the snapshot theta_u (Gates 1 to 3) ----
        if use_pain:
            replay = FunctionReplay(lambda tp, t, act: run_episode(tp, snapshot, t, int(act))[0])
            decisions = []
            for i in select_tail(rets, quantile=0.1):              # Gate 1: worst 10% of the batch
                tp = tapes[int(i)]
                _, acts = run_episode(tp, snapshot)
                replay_n += 1
                replay_ok += int(replay.replay_return(tp, 0, acts[0]) == rets[int(i)])
                for t in range(T):
                    state = OBS[tp["ctx"][t], tp["haz"][t]]
                    decisions.append(Decision(state=state, realization=n_tape + int(i), tape=tp, t=t,
                                              factual=acts[t], probes=[b for b in range(N_ACTIONS) if b != acts[t]]))
            layer.refresh(decisions, replay, u)                     # Gates 2 and 3
        n_tape += batch
        if (u + 1) % log_every == 0:
            curve.append((u + 1, float(policy.table()[:, 1, FIX].mean())))
    return policy, memory, curve, (replay_ok, replay_n)


def digest(policy) -> str:
    h = hashlib.sha256()
    for p in policy.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--updates", type=int, default=80)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    rows = []
    for seed in args.seeds:
        out = {}
        for arm in ("PPO", "PAIN-PPO"):
            policy, memory, curve, (ok, n) = train(seed, arm == "PAIN-PPO", n_updates=args.updates)
            out[arm] = (policy, memory, curve, ok, n)
        print(f"=== seed {seed} ===")
        _, memory, _, ok, n = out["PAIN-PPO"]
        print(f"replay control: the factual actions replay to the logged return on {ok}/{n} inspected episodes")
        print("memory entries (key = (context, hazard)):")
        print("  key      verified action  n_j  against  A_j    P_j    w_j    status")
        for row in sorted(memory.summary(args.updates), key=lambda r: r["key"]):
            st = "authorized" if row["authorized"] else "pending"
            print(f"  {str(row['key']):8s} {row['target']:^15d}  {row['n']:3d}  {row['n_against']:7d}  "
                  f"{row['agreement']:5.2f}  {row['strength']:5.3f}  {row['weight']:5.3f}  {st}")
        print("action probabilities at hazard situations (mean over contexts), final policy:")
        print("            P(a0, bad)  P(a1, fix)  P(a2)   hazard loss/ep  normal reward/ep  digest")
        for arm in ("PPO", "PAIN-PPO"):
            tab = out[arm][0].table()
            ph = tab[:, 1, :].mean(0)
            nrm, haz = expected_step_reward(tab)
            print(f"  {arm:9s} {ph[0]:10.3f}  {ph[1]:10.3f}  {ph[2]:6.3f}   {haz:14.3f}  {nrm:16.3f}  {digest(out[arm][0])}")
        print("P(fix | hazard) during training:")
        for (u, p_ppo), (_, p_pain) in zip(out["PPO"][2], out["PAIN-PPO"][2]):
            print(f"  update {u:3d}:  PPO {p_ppo:.3f}   PAIN-PPO {p_pain:.3f}")
        rows.append((seed, out["PPO"][0].table()[:, 1, FIX].mean(), out["PAIN-PPO"][0].table()[:, 1, FIX].mean()))
    if len(rows) > 1:
        print("=== summary: final P(fix | hazard) ===")
        for seed, p0, p1 in rows:
            print(f"  seed {seed}: PPO {p0:.3f}   PAIN-PPO {p1:.3f}   difference {p1 - p0:+.3f}")
        d = np.array([r[2] - r[1] for r in rows])
        print(f"  PAIN-PPO higher on {int((d > 0).sum())}/{len(d)} seeds, median difference {np.median(d):+.3f}")


if __name__ == "__main__":
    main()
