# Sepsis simulator arena

This directory holds the sepsis arena of PAIN-PPO. It contains the environment, the final algorithm, every experiment the paper reports for this arena, the result files behind those numbers, and a script that prints each of these numbers from the result files.

## What the arena is

The environment is the sepsis simulator of Oberst and Sontag (ICML 2019, "Counterfactual Off-Policy Evaluation with Gumbel-Max Structural Causal Models"). We use their code and their learned transition parameters, and we treat the transitions as a Gumbel-Max structural causal model.

- The simulator has 720 observed states. With the latent diabetes indicator there are 1,440; the indicator is hidden from the policy.
- There are eight actions: all combinations of antibiotics, ventilation and vasopressors.
- Episodes last at most 20 steps.
- The outcome is +1 at discharge, -1 at death and 0 at truncation.

We draw the exogenous noise ourselves and store it in noise tapes (`scm.py`). Replaying an episode with one action changed therefore gives the exact counterfactual under the model.

A dial `lambda` mixes each action's transition law toward the average over actions:

- `lambda = 0` is the original simulator.
- As `lambda` grows, the share of deaths that some treatment could have prevented falls.
- At `lambda = 1` that share is exactly zero. This setting is the negative control.

All arms share the same PPO backbone, warm start and evidence budget. They differ only in what enters the memory:

| Arm | Memory |
|---|---|
| backbone | nothing |
| PAIN-PPO | corrections verified by counterfactual replay |
| observational-association control | corrections read off observed associations at the same failure moments |
| oracle | the value-iteration optimum at the same entries |

## Requirements

- Python 3.9 or newer
- numpy, scipy, torch (CPU is enough)

| Task | Needs |
|---|---|
| Recompute (`recompute/`) | numpy, scipy, the standard library |
| Rerun experiments | numpy, scipy, torch |

The shipped results were produced on single-threaded CPUs with either:

- torch 2.8.0 and numpy 2.0.2 (macOS, arm64), or
- torch 2.7.1 and numpy 1.24.4 (Linux, x86_64).

Each `run.sh` says which applies. A rerun reproduces the stored files bit for bit only with the same versions on the same platform. With other versions, results agree up to floating-point differences that can change individual trajectories. One chain is stricter: `independent_q`, `gate_equivalence` and `theorem_check` start from the stored retention-fork points, which were produced on Linux with torch 2.7.1 and numpy 1.24.4. The formation step of `independent_q` re-creates each fork memory and records whether it equals the stored one. On another platform or with other versions it does not: the next step of `independent_q` then stops with an assertion error, and `gate_equivalence`, which needs that step's output and makes the same check, cannot run. `theorem_check` reads the stored fork memory, so it still runs; it records the mismatch in its `checks.inputs` entry. The recompute step does not depend on torch.

Every `run.sh` calls the interpreter named by the environment variable `PYTHON` (default `python3`). The shipped fork points (`results/retention_fork/fork_points/*.pt`) hold numpy arrays next to the tensors, so the code loads every `.pt` file, these and the warm starts the experiments write, with `torch.load(..., weights_only=False)`; load only files you trust this way.

## Data

The simulator's learned parameters (`diab_txr_mats-replication.pkl`, 132,722,297 bytes) are included in compressed form as `data/diab_txr_mats-replication.zip`, unchanged from the upstream repository (MIT license):

- Repository: https://github.com/clinicalml/gumbel-max-scm
- Branch `sim-v2`, commit `f923f7747ef00103337fa1e88dfad92b98db2993`
- File: `data/diab_txr_mats-replication.zip`

Unzip it in place before running any experiment:

```
unzip arenas/sepsis_scm/data/diab_txr_mats-replication.zip -d arenas/sepsis_scm/data/
```

Expected checksums:

```
sha256  79c42aecb5bc219a5bded4a767ae5c17cf0dc388c96ad9025ccfe3403de2a1c4  diab_txr_mats-replication.zip
sha256  1ea6183fa6e8d44819e19d00b09748d9899ef333fc86d37e2f993d42a19cf850  diab_txr_mats-replication.pkl
```

The recompute step does not need this file. Every experiment does.

## Layout

All commands below run from the package root, the directory that contains `arenas/`.

```
arenas/sepsis_scm/
  scm.py          Gumbel-Max SCM with noise tapes, the lambda dial, rollouts and counterfactual replays
  gt.py           ground truth: avoidable-death labels by counterfactual search on the same noise tape
  policy.py       value iteration and epsilon-greedy policies on the true model
  arms.py         failure-moment proposals, counterfactual replays, cross-tape verification, the admission gate
  neural.py       NeuralPPOPain: the PPO backbone (arm='none') and PAIN-PPO
  protocol.py     shared protocol: start-state families, memory construction with its controls, evaluation
  variants.py     switches for the follow-ups (evidence cap, observation, saved policies), read from MED_* variables
  fork.py         retention fork: stored-state sample dropping and the replay groups
  fork_cl.py      EWC and A-GEM on the retention fork
  extern/         upstream simulator code (MIT license, unchanged; see extern/PROVENANCE.txt and extern/LICENSE);
                  our code imports only extern/sepsisSimDiabetes. extern/cf is kept as shipped upstream, is not
                  used here, and needs packages outside requirements.txt.
  data/           the simulator parameters (upstream zip, unpacked in place; see above)
  experiments/    one directory per experiment, each with a run.sh
  recompute/      recompute_all.py and one module per experiment
  results/        the result files behind the paper's sepsis numbers; MANIFEST.txt lists size and sha256
```

## The algorithm

`neural.NeuralPPOPain` with its default arguments is the configuration used in the paper.

**Backbone.** PPO with:

- an 11-feature, shared-parameter policy (11 -> 64 -> 64 tanh -> 8);
- Adam with learning rate 3e-3;
- 256 episodes per update, 4 epochs, clip 0.2;
- advantage R - v, normalised within the batch.

**Memory.** It is built once from the warm-started policy (`protocol.build_lessons`):

- Proposals are the deaths among 12,000 proposal tapes, with 4 probe steps per death.
- Each proposal is replayed with the alternative actions on the same tape.
- Each candidate correction is verified on up to 1,500 tapes drawn from a pool of 100,000 verification tapes.
- A candidate is admitted if the lower confidence bound of the paired gain is positive (z = 1.645) and it has at least 40 tapes.
- Each entry's reliability is rel = 1 - exp(-n / 40).

**Correction.** Each update adds the following:

- A one-sided hinge on the stored entries, `L = sum_j w_j [eta - p_S(j)]_+^2 / sum_j w_j`, with eta = 0.5 and w_j = rel_j. Entries with rel_j <= `use_thresh` (0.05) are skipped.
- A snapshot KL anchor, `spill_w * KL(snapshot || current)` on the batch's visited states that are not in memory, with `spill_w` = 5. The snapshot is retaken before every update, so it is the policy before the current update: the anchor is zero in the first epoch and, in the later epochs, penalizes how far the update moves the policy on those states. The anchor is part of the correction gradient g_P and shares its cap.
- The correction is applied as `g_teach = alpha * g_P` (alpha = 1000), rescaled so that `||g_teach|| <= rho * ||g_A||` (rho = 0.05), where g_A is the PPO gradient. The update direction is g_A + g_teach.
- Gradients are clipped to norm 1.0 before the Adam step.

**Switches the experiments use:**

| Switch | Effect |
|---|---|
| `arm` | `'none'` gives the backbone |
| `rho_P` | the cap; the seed-block calibration and the retention fork vary it |
| `spill_w` | 0 turns the KL anchor off, as in the retention fork |
| `teach_on` | turns the correction off |
| `arch` | `mlp64`, `relu256` or `onehot` (the backbone controls) |

The memory-source controls are built in `protocol.build_lessons`:

- no admission gate;
- observational association;
- independent instead of paired replays;
- severity only.

## Recomputing the paper's numbers

```
python3 arenas/sepsis_scm/recompute/recompute_all.py
```

This prints one row per number: where it appears in the paper, what it is, the printed value and the recomputed value. It ends with a count of matches. It reads only `results/` and needs only numpy, scipy and the standard library; the whole run takes under 10 seconds.

Options:

- Pass module names to run part of it, for example `recompute_all.py retention independent_q`.
- `--json out.json` saves the rows.
- `--results DIR` points it at the output of a rerun (see below).

The bootstrap streams are seeded, and the seed order is kept as stored, so the intervals reproduce to the printed digit.

Two printed values differ from the recompute in the last digit. Both are reported as they are:

| Location | Paper | Recomputed | Reason |
|---|---|---|---|
| EWC / A-GEM table, replay row, family-B return relative to no memory | -0.017 | -0.018 | the lower end is -0.01750 |
| Cost-to-budget table, sepsis row, share of active calls where the cap binds | 0.78 to 0.90 | 0.78 to 0.89 | the first third is 0.8948 |

## Rerunning the experiments

Each experiment has a `run.sh` that runs every seed and arm behind its result files.

- Outputs go to `runs/sepsis_scm/<experiment>/` under the package root. Set `OUT` (or the positional argument noted in the script) to change this.
- The shipped `results/` are never overwritten.
- Output layouts mirror `results/`. After a rerun, `recompute_all.py --results runs/sepsis_scm <module>` recomputes from the new files.
- Every task runs single-threaded. `WORKERS` (or the first argument) sets the number of parallel processes.

| Experiment | Command | Seeds and arms | Paper |
|---|---|---|---|
| `main_results` | `bash arenas/sepsis_scm/experiments/main_results/run.sh 8` | segments S1 (lambda 0.25 / 0.57 / 0.81, seeds 11000-11015), S2 13000-, S3 14000-, S4 21000-, S5 28000-, S6 29000-, S7 34000-, the lambda = 1 control 18000-18011; follow-ups budget_6000 (40000-40015), obs_proj and obs_full (41000-41015); arms backbone, PAIN-PPO, observational association (S2, S3), oracle (S4, obs_proj), empty memory (one seed each of S1 and S7); also writes the lambda calibration | main sepsis result, per-segment figure, lambda dial, mortality, observational-association control, lambda = 1 control, memory size, verification cost, follow-up table |
| `seed_blocks` | `bash arenas/sepsis_scm/experiments/seed_blocks/run.sh 32` | reference block 40000-40015 at rho 0.05; calibration block 60000-60019 at rho in {0.05, 0.1, 0.25, 0.5, 1}; confirmation block 60100-60119 at rho 0.05 | choice of rho, cross-arena summary, cost-to-budget table, standard-budget row of the follow-up table |
| `policy_class_ceiling` | `bash arenas/sepsis_scm/experiments/policy_class_ceiling/run.sh 8` | greedy key-wise search over deterministic 144-key policies, seeds 40000-40007 | follow-ups, policy-class ceiling |
| `memory_controls` | `bash arenas/sepsis_scm/experiments/memory_controls/run.sh` | severity-only memory on S1 and S2; ReLU-256 and one-hot backbones (16000-16011) | severity-only control, other backbones |
| `drift` | `bash arenas/sepsis_scm/experiments/drift/run.sh` | distribution shift, 24 seeds (38000-38011, 39000-39011); on the 39000 block also rehearsal memories (16 and up to 512 entries) and an anchor to the phase-1 action at the same keys | shift results, component-controls table |
| `retention_fork` | `STEP=A ...run.sh`, then `STEP=B ...run.sh` | fork points 51000-51023; stage B with share f in {1, 0.1, 0.02, 0} for no memory, PAIN-PPO, replay, two-sided anchor; EWC (lambda 400, 0.4) and A-GEM (2,048 samples); `STEP=DEV` gives the EWC grid on development seeds 50000-50005; `STEP=CONTROLS` gives lambda = 0 and no-projection controls | retention fork, EWC / A-GEM table, stress-test retention panel |
| `learned_verifier` | `bash arenas/sepsis_scm/experiments/learned_verifier/run.sh` | fitted-model verifier, seeds 40000-40015 | learned verifier appendix |
| `equal_budget` | `bash arenas/sepsis_scm/experiments/equal_budget/run.sh` (after `learned_verifier`) | backbone trained to the same number of episodes as PAIN-PPO, 40000-40015 | equal-interaction comparison |
| `independent_validation` | `bash arenas/sepsis_scm/experiments/independent_validation/run.sh` | paired against independent verification, S3 seeds 14000-14015 | pairing appendix |
| `independent_q` | `bash arenas/sepsis_scm/experiments/independent_q/run.sh` | admitted corrections against the exact conditional gain (dynamic programming), 51000-51023, plus the evidence-cap sweep | independent-Q appendix, evidence-cap table |
| `gate_equivalence` | `bash arenas/sepsis_scm/experiments/gate_equivalence/run.sh` (after `independent_q`) | admission gate written as an agreement degree, 51000-51023 | admission-gate appendix |
| `theorem_check` | `bash arenas/sepsis_scm/experiments/theorem_check/run.sh` (after `independent_q`) | entrywise memory-loss bound on the retention fork | theory-checks table |

**Dependencies between experiments:**

- `independent_q` reads the fork points in `results/retention_fork/fork_points`. These are the stage-A checkpoints, shipped so that the later steps do not need stage A to be rerun first.
- `gate_equivalence` and `theorem_check` read intermediate files that `independent_q` writes: `formation_<seed>.json` and `warm_<seed>.npz`.
- `equal_budget` reads the warm starts and runs of `learned_verifier`.

`experiments/main_results/lambda_calibration.py` recomputes the lambda dial's calibration in about 20 seconds. It reports the avoidable share and mortality of an epsilon-greedy policy (eps = 0.15) on 1,500 tapes per lambda, seed 90002.

`experiments/main_results/timing.py` measures wall-clock cost on one CPU thread:

- the warm start;
- one memory build, together with its number of replays;
- 1,600 updates of the backbone and of PAIN-PPO from the same warm start;
- the ratio of PAIN-PPO to backbone training time.

Run it as:

```
PYTHONPATH=. python3 arenas/sepsis_scm/experiments/main_results/timing.py --seeds 34000,34001,34002
```

`experiments/independent_q/test_exact_gain.py` checks the dynamic program against Monte Carlo on a synthetic policy.

## Paper map

| Paper item | Recompute module | Result files |
|---|---|---|
| Sepsis section: gain over the backbone, share of the oracle gain, lambda = 1 control, per-segment figure, mortality, lambda dial | `main_results` | `results/main_results/seg`, `results/main_results/lambda_calibration.json` |
| Observational-association control (component-controls table, sepsis appendix) | `main_results` | `results/main_results/seg` (S2, S3) |
| Verification-cost table (replays per build) and memory size | `main_results` | `results/main_results/seg` |
| Follow-up table (evidence budget, observation) and policy-class ceiling | `main_results` | `results/main_results/seg`, `results/seed_blocks/reference`, `results/policy_class_ceiling` |
| Choice of rho, cross-arena summary, cost-to-budget table | `seed_blocks` | `results/seed_blocks` |
| Severity-only memory, other backbones | `retention` | `results/memory_controls`, `results/main_results/seg` |
| Distribution shift, rehearsal and anchor controls | `retention` | `results/drift` |
| Retention fork, EWC / A-GEM table, retention panel of the stress-test figure | `retention` | `results/retention_fork` |
| Learned verifier | `learned_verifier` | `results/learned_verifier` |
| Equal interaction | `equal_budget` | `results/equal_budget`, `results/learned_verifier/arms` |
| Paired against independent verification | `independent_validation` | `results/independent_validation` |
| Independent Q and the evidence-cap table | `independent_q` | `results/independent_q` |
| Admission gate as an agreement degree | `gate_equivalence` | `results/gate_equivalence` |
| Entrywise retention bound (theory-checks table) | `theorem_check` | `results/theorem_check` |

The wall-clock figures of the verification-cost table come from `timing.py`. They depend on the machine and are not recomputed from stored files.

## License

The code in `extern/` and the simulator parameters in `data/diab_txr_mats-replication.zip` are from clinicalml/gumbel-max-scm and are under the MIT license (`extern/LICENSE`).
