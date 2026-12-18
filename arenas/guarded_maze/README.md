# Guarded Maze

PAIN-PPO on the Guarded Maze, inside the official code of Return Capping (Mead et al., ICML 2025). Return Capping
is the baseline; PAIN-PPO is the same code with the Pain channel added through two hooks of the PPO policy.

## The arena

The environment is `guarded_maze_cesor` (mode 1) of the Return Capping repository: an 8x8 maze with continuous
moves (Gaussian action noise of standard deviation 0.2), four actions, at most 160 steps, a reward of -1 per step for
the first 32 steps and +16 at the goal. A guard hides on the short route with probability 0.05 and costs 64 once.
The long route is CVaR-optimal and the short route mean-optimal. All runs use the Return Capping settings for this
maze: 10,000 environment steps per batch (one update), 200 updates (2M steps), 6 epochs, minibatches of 500,
learning rate 1e-3, cap level 0.05, cap step 0.2, minimum cap -0.014453125.

The criterion: a run is converged at update t when the mean CVaR_5% of the five training batches ending at t is at
least -10. Strict: each of the last five batches is at least -10.

## Layout

```
setup_rcap.sh            builds ./rcap: upstream code at a fixed commit + patches/ + src/
patches/                 our changes to four upstream files (see "Changes to the upstream code")
src/PainPPO.py           the PAIN-PPO policy (policies/PainPPO.py in the built tree)
src/retention_hooks.py   fork protocol and read-only telemetry, used by main_ret.py
src/pstar.py             p* of the taught actions on the saved policy snapshots of a fork run
src/config/policy/PainPPO.yaml   the final configuration
launch/train.sh          one run: launch/train.sh ARM SEED
launch/runs.txt          every run behind results/, with its arm, seeds and published file
launch/run_all.sh        runs the lines of runs.txt in parallel
recompute/recompute_all.py     the maze numbers of the paper, from results/
recompute/train_time_ratio.py  wall-clock time of PAIN-PPO relative to Return Capping
recompute/plot_curves.py       the training-curve figure
results/                 one file per run (see "Results"); results/MANIFEST.txt lists size and sha256 of each file
requirements_maze.txt    pinned versions (Python 3.10)
```

## Setup

```
python3.10 -m venv .venv && . .venv/bin/activate
pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu    # Linux; on macOS: pip install torch==2.5.1
pip install -r requirements_maze.txt
./setup_rcap.sh            # clones https://github.com/HarryMJMead/cvar-return-capping into ./rcap at commit 29efde3
```

The upstream repository carries no license, so this directory does not redistribute its files: `setup_rcap.sh`
clones it, checks out commit `29efde316948c349edb6e38310e195a46a2bd0b9`, copies `main.py` to `main_ret.py`, applies
the four patches with `git apply`, and copies the files of `src/` into the tree.

## The algorithm

`PainPPO` subclasses the upstream `PPO`. Environment, rollout loop, PPO loss, GAE and value network are unchanged.

- Memory refresh, once per batch (`preprocess_batch`). Gate 1: the worst `q_tail` = 5% of the batch's episodes.
  Gate 2: at `n_probe` = 4 random decisions of each such episode, the executed action and each of the three other
  actions are replayed from the recorded environment state to the end of the episode under the current policy, with
  common random numbers (the same guard draw, environment noise and action-sampling stream for all four), and the
  action with the largest positive return gain is recorded for that cell. Gate 3: a cell is authorized when at least
  `k_min` = 2 distinct episodes support it and the gain-weighted share of its leading action is at least
  `purity` = 0.6. The stored observations of the authorized cells (at most 64 per cell and action) form the teaching
  set.
- Update (`optimize_model`): on minibatches with a non-empty teaching set the gradient is
  `g_A + min(alpha * ||g_P||, rho_P * ||g_A||) * g_P / ||g_P||`, where `g_A` is the PPO gradient, `g_P` the gradient
  of the one-sided loss `mean([eta - pi(a* | s)]_+^2)` over the teaching set, `alpha` = 1000, `rho_P` = 1 and
  `eta` = 0.5. The result goes through the upstream gradient clipping (max norm 1) and the Adam step. Without a
  teaching set the minibatch takes the upstream PPO step.

Replay steps are counted in the `cf_steps` column; the upstream loop counts only the training batch.

Configuration (`src/config/policy/PainPPO.yaml`, all overridable from the command line as `policy.<name>=<value>`):
`q_tail` 0.05, `n_probe` 4, `k_min` 2 (n_min in the paper), `purity` 0.6, `gain_eps` 0 (epsilon_noise: a correction
enters the memory only if its gain exceeds this), `eta` 0.5, `rho_P` 1.0, `alpha_teach` 1000, `replay_crn` true.

## Training

```
launch/train.sh painppo 100          # PAIN-PPO, seed 100, 2M steps
launch/train.sh rc 100               # Return Capping (upstream main.py, policy=PPO)
OUT=runs/fork launch/train.sh fork_kept 100
```

Each run takes one CPU core; a PAIN-PPO run takes about 23 minutes and a Return Capping run about 20 on the machine
used for the timing file. `launch/run_all.sh` runs every line of `launch/runs.txt` (`JOBS` in parallel).

| ARM | command line beyond the shared settings |
|---|---|
| `painppo` | `main_ret.py policy=PainPPO` |
| `rc` | `main.py policy=PPO` |
| `fork_off` | PAIN-PPO with `FORK_AT=100 FORK_BACKBONE=ppo FORK_PAIN=off` |
| `fork_kept` | PAIN-PPO with `FORK_AT=100 FORK_BACKBONE=ppo FORK_PAIN=kept FORK_RHO=1.0 FORK_ETA_NEW=0.9` |
| `fork_frozen` | PAIN-PPO with `FORK_AT=100 FORK_BACKBONE=ppo FORK_PAIN=frozen FORK_RHO=1.0 FORK_ETA_NEW=0.9` |
| `rc_fork` | `main_ret.py policy=PPO` with `FORK_AT=100 FORK_BACKBONE=ppo` |
| `nmin<k>` | PAIN-PPO with `policy.k_min=<k>` |
| `no_tail` | PAIN-PPO with `policy.q_tail=1.0` |
| `eps<x>` | PAIN-PPO with `policy.gain_eps=<x>` |
| `purity<x>` | PAIN-PPO with `policy.purity=<x>` |
| `rho<x>` | PAIN-PPO with `policy.rho_P=<x>` |

The fork arms train from scratch with the given seed; the first 100 updates are those of the unforked run of the same
seed (the code is deterministic on a given machine). From update 100 on, the Return Capping objective is replaced by
plain PPO on the mean return, which favors the short route. With `FORK_PAIN=off` replays and memory keep running but
no correction is applied. With `kept` the live memory acts as a retention constraint: each entry (cell, action) is
held at the probability `p(a*)` it had at the first minibatch after the fork, an entry first authorized after the fork
is taught to 0.9, and the same capped update with `rho_P` = 1 is used. With `frozen` the constrained entries are
fixed at the authorized set of update 99. Fork runs save policy snapshots and the authorized set of update 99
(`cohort.npz`); `src/pstar.py` then writes `pstar.json`, the probability of the taught actions on every snapshot.

## Recomputing the paper's numbers

```
python recompute/recompute_all.py        # the maze numbers, from results/ (numpy and the standard library)
python recompute/train_time_ratio.py     # training time relative to Return Capping
python recompute/plot_curves.py          # training-curve figure (matplotlib)
```

| Paper | Printed by `recompute_all.py` section | Files |
|---|---|---|
| Section 5, Guarded Maze paragraph; Figure (arenas) panels d and e | main table; fork | `main/`, `fork/` |
| Table "Guarded Maze, seeds meeting the criterion" | main table | `main/` |
| Appendix maze text: replay steps, steps to convergence | replay cost | `main/`, `telemetry/` |
| Table "Guarded Maze, relapse after the fork" and its text | fork; confirmation block | `fork/`, `fork_confirm/` |
| Table "Component controls" (maze rows), Table "The configuration in three groups" (n_min, epsilon_noise) | component controls | `components/` |
| Table "The configuration in three groups" (purity), robustness text | purity | `purity/`, `main/` |
| rho_P selection, Table "One update, four arenas" (maze row) | rho_P calibration | `rho_calibration/`, `fork/` |
| Table "Measured cost-to-budget ratio", Table "Local theoretical predictions" (maze rows) | telemetry | `telemetry/` |
| Table "Verification cost per arena" (maze row) | replay cost (replays per update: the median over all updates); `train_time_ratio.py` | `main/`, `telemetry/`, `timing/` |
| Figure "Guarded Maze, training curves" | `plot_curves.py` | `main/` |

The "1.5M interactions" column compares PAIN-PPO at update 100 (1M environment steps plus about 0.48M replay steps)
with Return Capping at update 150; `recompute_all.py` also prints the reading at the exact budget (the last update at
which environment plus replay steps stay within 1.5M).

## Results

One file per run, named by arm and seed. Seeds: main table 100-139, 220-259, 260-299; forks 100-139 and 260-299
(confirmation block 220-259); component controls 0-19; rho_P calibration 320-339 and its confirmation 340-359.

```
main/            painppo_s*.csv, rc_s*.csv                 120 seeds each
telemetry/       painppo_s*.jsonl                          per-update telemetry of the main PAIN-PPO runs
fork/            painoff, painkept, frozen, rc_fork _s*.csv; pstar/<arm>_s*.json; hooks/painkept_s*.jsonl
fork_confirm/    painoff_s*.csv, painkept_s*.csv          seeds 220-259
components/      nmin1, default (n_min 2), nmin3, nmin4, no_tail, eps1.5, eps3, rc _s*.csv
purity/          purity0.5, purity0.7, purity0.4 _s*.csv  (default 0.6 = main/painppo)
rho_calibration/ rho0.05, rho0.1, rho0.25, rho0.5, rho1 _s*.csv; confirm_rho1_s*.csv, confirm_rc_s*.csv
timing/          components_wallclock.csv                  start and end (seconds) of the painppo and rc runs, seeds 0-19
```

Each CSV has one row per update: `steps`, `eps` (episodes so far), `cvar0.05`, `cvar0.2`, `cvar1.0` and `mean` of the
batch's returns, `cap` (the current return cap, 0 when capping is off), `cf_steps` (replay steps so far), `n_ev`
(corrections stored so far), `n_auth` (authorized cells), `n_keys` (cells in memory). The published CSVs have one more
column, `R_P`, an agreement-and-support score the runs recorded; it does not enter the update of the final
configuration, and the code here no longer writes it.

The published telemetry (`.jsonl`) was written by an earlier version of `retention_hooks.py` with other key names.
Correspondence with the keys written by `src/retention_hooks.py`:

| published key | key written now | meaning |
|---|---|---|
| `veto_calls` | `corr_calls` | minibatches on which the capped correction was computed (non-empty teaching set) |
| `e17_nz_calls` | `corr_nz_calls` | of these, calls with `g_P` != 0 (some taught action below its target) |
| `teach_cap_bind` | `corr_cap_bind` | calls on which `alpha * ||g_P||` exceeds the cap `rho_P * ||g_A||` |
| `teach_over_gA_mean` | `corr_over_gA_mean` | mean of `||g_corr|| / ||g_A||` over the calls |
| `e17_bind_share_mean` | `corr_bind_share_mean` | mean of the same ratio over binding calls |
| `e20_tshare_mean`, `e20_tshare_max` | `corr_share_mean`, `corr_share_max` | mean and maximum of `||g_corr|| / ||g_A||` over calls with `g_P` != 0 |
| `e20_cos_mean` | `cos_gA_gP_mean` | mean `cos(g_A, g_P)` over calls with `g_P` != 0 |
| `e20_pstar_mean` | `pstar_mean` | mean `p(a*)` over the teaching set |
| `e20_rho` | `rho_P` | the cap in force |
| `n_crn` | `n_replays` | paired replays so far |
| `aux_rows` | `retain_rows` | rows of the authorized set at update 99 (fork arms) |
| `aux_live_rows` | `live_rows` | rows of the live memory after the fork |
| `aux_n`, `aux_viol_frac_mean` | `retain_n`, `retain_viol_frac_mean` | retention minibatches; share of rows below target |

`u`, `n_pain`, `n_sub`, `n_auth`, `n_ev`, `cf_steps`, `cap_on`, `teach_off` keep their names. Published keys without a
counterpart (`veto_on`, `veto_fire`, `veto_removed_frac_mean`, `e17_R_P`, `e17_cap_R`, `e17_conf_*`, `e20_veto_q`,
`e20_q_*`, `e20_qexp_absdiff_max`, `e20_fp_*`, the remaining `aux_*` keys, `cohort_matches_EX`,
`trace_*`) are diagnostics of switches that are off in the final configuration (`veto_fire` is 0 throughout), internal
consistency checks of the fork arms, or the state of one traced cell; `recompute_all.py` reads only the keys in the
table, and `veto_fire` to check that it is 0.

The current code also writes `live_rows` for the `frozen` fork arm, and for `rc_fork` it leaves out the counters
that are always zero for PPO runs (`corr_calls` and the like) and writes `n_replays` as null; the telemetry of these
two arms is not published.

`recompute_all.py` reads the published file names and keys. A new run is written under its arm name (for example
`fork/fork_off_s100.csv` or `components/eps3.0_s0.csv`; `launch/runs.txt` gives the published name of each) with
the keys written now, and the script stops with an error if it is given telemetry with the current keys.

## Changes to the upstream code

Upstream: https://github.com/HarryMJMead/cvar-return-capping, commit `29efde316948c349edb6e38310e195a46a2bd0b9`,
no license. Four upstream files are changed; every other upstream file is used as is.

- `main.py` (`patches/main.patch`): seeds `numpy` and `random` with `policy.seed` before the environment is built
  (upstream seeds only torch, while the guard draws from the global numpy generator), for every policy alike; and,
  when the environment variable `RC_OUT` is set, appends one CSV row per update with the CVaR metrics and the Pain
  counters (read-only).
- `main_ret.py` (`patches/main_ret.patch`, applied to a copy of upstream `main.py`): the same two changes, plus the
  calls of `retention_hooks.RetentionHooks` (`begin_update`, `end_update`) and a `cap_on` flag that turns Return Capping
  off after a fork with `FORK_BACKBONE=ppo`. With no `FORK_*` variable set it trains exactly as `main.py`.
- `policies/PPO.py` (`patches/ppo_fast_act.patch`): with `FAST_ACT=1`, action sampling calls the same policy network
  and `MaskedCategorical` directly instead of the per-step TensorDict wrapper; same draws in the same order, so the
  output is bit-identical. Off by default; the launch scripts turn it on for speed.
- `policies/__init__.py` (`patches/policies_init.patch`): registers `PainPPO`.

Added files: `policies/PainPPO.py`, `retention_hooks.py`, `pstar.py`, `config/policy/PainPPO.yaml`.

Our own files in this directory (our changes in `patches/`, `src/`, `launch/`, `recompute/` and `setup_rcap.sh`) are released under
the MIT license of this repository (`LICENSE` at the repository root). The upstream Return Capping code is not part of
this repository and is not covered by that license; `setup_rcap.sh` fetches it from its own repository.
