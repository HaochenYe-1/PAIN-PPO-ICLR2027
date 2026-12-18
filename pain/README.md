# `pain`: a reference implementation of PAIN

PAIN (Paired Attribution of Improvable Negatives) is a correction layer for
policy optimization. Combined with PPO it gives PAIN-PPO. It leaves the PPO
objective, reward, critic and advantage estimator unchanged and adds one
channel: corrections that pass three gates are stored in a memory, act as
one-sided constraints on the stored states, and enter the PPO update through a
relative-norm cap.

This package is a small, task-independent implementation of that layer
(PyTorch and NumPy, Python 3.10 or newer). The arena folders of this repository
contain the code that produced the paper's numbers; this package follows the
paper's specification and is checked against the arena code by
`tests/check_against_arena_code.py`.

## Modules and the paper

| Module | What it does | Paper |
|---|---|---|
| `replay.py` | `ReplayInterface` (return `J(a; omega, t)` of a replay with one action changed), `paired_gains` | Section 2.2, Eq. (1) |
| `verify.py` | Gate 1 `select_tail`; Gate 2 `excess_gains`, `verify_continuous`, `verify_discrete`: `h_i = [G_i - G_com - eps_noise]_+`, `G_com = max(0, median G)`, target `a*`, and the record numbers `h_max`, `C_dir`, `P = (1 - exp(-h_max/s_P)) C_dir` | Section 3.1, Eq. (2); Appendix H, Gate 2 |
| `memory.py` | Gate 3: `CorrectionMemory` with the four record rules, distinct-realization counts `n_j`, authorization `n_j >= n_min` and `A_j = (s_j - 1/K)/(1 - 1/K) >= A_min`, the statistical gate `A_j sqrt(m_eff) > 1.645 c_n`, strengths `P_j = Pbar_j (1 - exp(-n_j/n_scale))`, weights `w_j = P_j gamma_j^(u - u_j)` | Appendix H, Gate 3 and memory weights |
| `constraint.py` | `psi_j = eta ||d_j|| - <z(s_j) - z_bad, d_hat_j>` (continuous), `psi_j = eta - pi(a*_j given s_j)` (discrete, single action or action set), `L_P = sum w_j [psi_j]_+^2 / (sum w_j + eps_num)` | Section 3.2, Eq. (3) |
| `update.py` | `g_corr = alpha g_P min{1, rho ||g_A|| / ||alpha g_P||}`, `g_final = g_A + g_corr`; `pain_backward` computes both gradients with autograd and writes `.grad`; optional global clip | Section 3.3, Eq. (4) |
| `actions.py` | `BoundedResidualMap`: decoder `D_s`, inverse `I_s`, canonical round trip `C_s` for bounded residual policies | Appendix H |
| `ppo.py` | `pain_ppo_step` (one optimizer step) and `PainPPO` (memory, constraint, update and memory refresh together) | Appendix H, Algorithm 1 |

## Adding PAIN to your PPO

```python
from pain import CorrectionMemory, MemoryConfig, PainPPO, Decision, FunctionReplay, select_tail

memory = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.4, n_directions=K), key_fn=state_key, discrete=True)
layer = PainPPO(memory, rho=0.25, eta=0.5, alpha=1000.0, max_grad_norm=1.0)

for u in range(n_updates):
    batch, snapshot = collect(policy)                      # on-policy rollout, keep theta_u
    cs = layer.constraint_set(u)                           # authorized entries of M_{u-1}
    for epoch in range(epochs):
        loss = my_ppo_loss(policy, batch)                  # unchanged PPO loss
        layer.step(opt, loss, policy.parameters(), lambda s: policy.probs(s), u, constraint_set=cs)
    tail = select_tail(batch.returns, quantile=0.1)        # Gate 1
    decisions = [Decision(state, tape_id, tape, t, a0, other_actions) for ... in tail]
    layer.refresh(decisions, FunctionReplay(lambda tape, t, a: replay(snapshot, tape, t, a)), u)  # Gates 2, 3
```

For continuous actions pass `discrete=False`, give per-axis probes
(`pain.axis_probes`), and let the policy output function return the
deterministic output `z_theta(s)` (for example the mean). If the policy acts
through a bounded residual, pass `to_latent=lambda s, a: m.to_latent(a, s)` with a
`BoundedResidualMap` `m` so that constraints are measured in latent coordinates.

The lower-level pieces can be used on their own: `pain_backward(ppo_loss,
pain_loss, params, rho=...)` replaces `ppo_loss.backward()` in any training loop,
and `compose(g_A, g_P, alpha, rho)` works on flat gradient vectors.

## Settings

`alpha = 1000` and `eta = 0.5` are fixed in all reported runs. The cap `rho` is
the one per-task quantity of the update; the paper calibrates it on held-out
seeds by a fixed rule (Section 3.3). The admission settings (`n_min`, `A_min`,
`K`, `n_scale`, `eps_noise`, the tail rule, the probes and the state key) are
supplied by the task; Appendix H lists how each was chosen. With an empty
memory, or when no stored constraint is violated, `g_P = 0` and the update is
the PPO update bit for bit (`tests/test_update.py`, `tests/test_ppo.py`).

## Tests and example

```
pytest tests                                # known-answer tests of every equation
python tests/check_against_arena_code.py    # equivalence with the arena code in arenas/
python examples/noisy_hazard.py             # usage example, CPU, a few seconds
```

`check_against_arena_code.py` skips an arena whose dependencies are missing; the
Guarded Maze part needs the environment and the upstream code described in
`arenas/guarded_maze/README.md` (pass `--maze-upstream DIR` if the upstream tree
is not at its default place). `--perturb rho|eta|z` runs it as a negative
control.

The example is a usage demonstration on a toy task; it does not reproduce any
number of the paper. Runs with the same seed are bitwise identical within the
same software environment, not across library versions.
