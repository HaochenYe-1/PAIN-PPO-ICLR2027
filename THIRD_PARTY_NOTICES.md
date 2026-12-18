# Third-party notices

## gumbel-max-scm (sepsis simulator)

`arenas/sepsis_scm/extern/` contains code from [clinicalml/gumbel-max-scm](https://github.com/clinicalml/gumbel-max-scm) (branch `sim-v2`), released under the MIT license. Its license file is included in that directory. The code is unmodified.

The learned parameters of the simulator are included as the unchanged upstream archive `arenas/sepsis_scm/data/diab_txr_mats-replication.zip` (file `data/diab_txr_mats-replication.zip` of branch `sim-v2`, commit `f923f7747ef00103337fa1e88dfad92b98db2993`; SHA-256 `79c42aecb5bc219a5bded4a767ae5c17cf0dc388c96ad9025ccfe3403de2a1c4`), under the same MIT license. [`arenas/sepsis_scm/README.md`](arenas/sepsis_scm/README.md) explains how to unpack and check it.

## Return Capping (Guarded Maze)

The Guarded Maze experiments run on the code of Mead et al., "Return Capping: Sample Efficient CVaR Policy Gradient Optimisation" (ICML 2025), [HarryMJMead/cvar-return-capping](https://github.com/HarryMJMead/cvar-return-capping). That repository does not state a license, so this repository does not redistribute its files: it contains only our patches and the files we wrote. The patches carry the upstream lines that `git apply` needs: 91 lines of context and the 4 lines they replace. [`arenas/guarded_maze/setup_rcap.sh`](arenas/guarded_maze/setup_rcap.sh) clones it at commit `29efde316948c349edb6e38310e195a46a2bd0b9`, applies the four patches in `arenas/guarded_maze/patches/`, and adds the files we wrote.

Changes to the upstream files, one patch each:

- `main.py` (`main.patch`): seeds `numpy` and `random` with `policy.seed` before the environment is built (upstream seeds only torch). When the environment variable `RC_OUT` is set, it appends one CSV row per update with the step count, the episode count, the CVaR values, the mean return, the return cap, and the PAIN counters. Nothing else changes.
- `main_ret.py` (`main_ret.patch`): `setup_rcap.sh` first copies the unpatched upstream `main.py` to `main_ret.py`. The patch makes the same two changes as `main.patch`. It also imports `RetentionHooks` from `retention_hooks.py`, calls its `begin_update` and `end_update` at the start and end of every update, and replaces the `cfg.cap_return` checks in the training loop by a flag `cap_on`. The flag turns Return Capping off after a fork with `FORK_BACKBONE=ppo`. With no `FORK_*` variable set, `main_ret.py` trains as `main.py` does.
- `policies/PPO.py` (`ppo_fast_act.patch`): when the environment variable `FAST_ACT=1` is set, `select_action` samples from the same policy network and `MaskedCategorical` directly instead of through the per-step TensorDict wrapper. The draws are the same, in the same order. It is off by default.
- `policies/__init__.py` (`policies_init.patch`): adds `from .PainPPO import PainPPO`.

Files that `setup_rcap.sh` adds to the upstream tree:

- `main_ret.py`, the copy of `main.py` described above;
- `policies/PainPPO.py`, from `arenas/guarded_maze/src/PainPPO.py`;
- `retention_hooks.py`, from `arenas/guarded_maze/src/retention_hooks.py`;
- `pstar.py`, from `arenas/guarded_maze/src/pstar.py`;
- `config/policy/PainPPO.yaml`, from `arenas/guarded_maze/src/config/policy/PainPPO.yaml`.

All other upstream files are used as they are.
