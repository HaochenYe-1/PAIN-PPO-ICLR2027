# Clean Corridor

The Clean Corridor is a 20-step simulator built so that the class of every failure is known. An
agent picks a speed `v` and a second action `p` at each step. A disaster settles once per episode, at
a hidden step between 7 and 13, and its size depends on the realized tail of the episode. Each episode
(a "tape") belongs to one of four regimes:

| regime | meaning | does the action matter? |
|---|---|---|
| NORMAL | no disaster | no |
| L (avoidable) | the disaster scales with the mean speed before the shock | yes: slowing down before the shock helps |
| U (exogenous) | the disaster is independent of the actions | no |
| H (hindsight) | the right direction depends on a variable `h` that is not observed | not in a way a policy can use |

Because the simulator is closed form, any alternative action can be replayed on the recorded tape,
and the regime label scores every admitted correction against ground truth. The paper uses the
corridor to show what PAIN admits and why (Section "Clean Corridor: the mechanism" and the corridor
appendix).

## Layout

```
env_clean.py           the environment (CleanCorridor, CleanConfig, regimes, tapes, closed-form shock)
clean_core.py          PPO backbone, rollouts, evaluation, budget controller, best-feasible snapshot,
                       tail screening and same-tape replay (harvest), baseline arms
pain_update.py         the final PAIN-PPO update: verified memory, one-sided hinge, capped correction,
                       shadow anchor, throttle; run_pain() trains one seed
controls.py            component controls that swap one part of the admission or memory
supervised.py          supervised teachers trained on PAIN-PPO's own memory
launch/train.py        one entry point for every trained arm (see "Training")
experiments/
  offline_admission/   admission rules scored on a fixed evidence pool
  gate_sweep/          precision and recall of the cross-tape gate; tolerance against noise
  pairing/             variance of paired against independent verification
  admission_checks/    the three constructive facts of the environment
  retention_fork/      keeping, shrinking or removing the cap after training
recompute/
  recompute_all.py     recomputes the corridor numbers of the paper from results/
  timing.py            wall-clock cost of PAIN-PPO relative to the backbone
results/               every result file the paper's corridor numbers are computed from
  MANIFEST.txt         file, size in bytes and SHA-256 of every file under results/
```

## Dependencies

Python 3.9 or later, `numpy`, `scipy`, `torch` (CPU is enough). `recompute/recompute_all.py` needs
only `numpy` and the standard library. All scripts are run from the repository root, where `arenas/`
is a top-level folder; no installation step is needed.

A run is deterministic: the same seed, machine and library versions give the same output. The shipped
files were written by an earlier version of the logging code. They also hold the configuration under
`canon_cfg` (including switches that are off in the final configuration), a diagnostic score `R_P` in
`hist`, and the step diagnostics `F_P`, `q`, `veto`, `rem` and `rem_share` in `tel/steps`, and they
label the PAIN-PPO arm `canonical:canonical`. The current code writes `pain_cfg`, `spill_w` and
`meta/{env,arms,updates}` instead and labels the arm `pain-ppo`. None of these fields enters a reported
number. A rerun of `main` on seed 200 with torch 2.11 and numpy 2.1 gives the shipped values apart from
these fields and the run times. With torch 2.8 and numpy 2.0 it reproduces every metric (`cvar`, `mean`,
the regime speeds `b_k`), and `auth_share_mass` differs in the last digits. With other library versions
a run can leave the shipped trajectory (with torch 2.16 and numpy 2.5 the `VN` arm of seed 200 probes a
different number of decisions from update 59 on), and the statistics over seeds are what should
reproduce.

## The final configuration

`pain_update.PainCfg()` holds the configuration used throughout the paper:

| parameter | value |
|---|---|
| cap `rho_P` (correction norm at most `rho_P` times the PPO actor gradient norm) | 0.25 |
| gain `alpha_P` | 1000 |
| Pain weight `eta` | 0.5 |
| cross-tape gate: minimum tapes `n_min`, entry scale `n_scale` | 2, 2 |
| throttle: up / down factor every 4 updates | 1.15 / 0.6 |

Shared settings (`clean_core.Cfg` plus `launch/train.py`): 60 updates of 256 tapes, tail screening of
the worst 10% of each batch, probes of +-0.2 on the speed, shadow-anchor weight 2.0, mean budget
-0.2 against the backbone, best-feasible snapshot on 300 validation tapes, evaluation on 6,000 tapes.

Normalization of the Pain loss: only authorized entries teach, but `L_P` is divided by the weight of
all entries in the memory, pending and demoted entries included (`persist_mass` in `pain_update.py`).
Equation 3 of the paper divides by the weight of the teaching entries. In the 40 main runs of PAIN-PPO
(arm `V`) the authorized entries hold a median 0.69 (minimum 0.34) of that total weight
(`auth_share_mass` in each update's `hist` entry). The relative-norm cap binds on 9,436 of the 9,600
update steps (`bind` in `hist[*].tel.steps`), and when it binds the scale of `L_P` does not change the
update. On the other 164 steps the larger denominator makes the correction smaller than Equation 3
would.

## Training

Every trained arm goes through one script:

```
python arenas/clean_corridor/launch/train.py --seeds 200-239 --arms 'V@0.25|0,VN@0.25|0' \
    --env D --out-dir runs/main --name main
```

For each seed it trains the backbone (`no-teach`) first, then every listed arm against that backbone,
and writes `<out-dir>/<name>_<seed>.json` with one key per arm, keyed by the arm string as given.
The full arm grammar is in the docstring of `launch/train.py`. Pass the arm strings exactly as in the
table below to reproduce the keys of the shipped files. `--seeds` takes a list (`200,201`) or a range
(`200-239`).

| results/ | seeds | `--env` | `--arms` | `--name` |
|---|---|---|---|---|
| `main/` | 200-239 | D | `V@0.25\|0,VN@0.25\|0,F:snap-only\|0` | `main` |
| `controls/` | 200-239 | D | `V,sev,fema,shuf,noguard` | `controls` |
| `supervised/` | 200-239 | D | `V@0.25\|0,C:fema-style\|0` | `supervised` |
| `supervised/` | 200-239 | D | `V@0.25\|0,C:supA16\|0` | `same_anchor` |
| `alpha/` | 200-219 | D | `V@0.25\|0,VA@0.25@100\|0,VA@0.25@10000\|0` | `alpha` |
| `agreement/` | 200-239 | D | `VA@0.25:0.4\|0,VA@0.25:1.0\|0` | `agreement` |
| `oat/` | 200-239 | D | `REF,ETA:0.3,ETA:0.7,ETA:0.9,NS:1,NS:4,SAT1,TW:1.05/0.8,TW:1.3/0.4` | `oat` |
| `noise_sweep/` | 240-259 | D | `V@<rho>\|<sigma>` for rho in {0.05, 0.1, 0.25, 0.5, 1}, sigma in {0, 0.5, 1.5, 3, 5} | `calibration_low` |
| `noise_sweep/` | 240-259 | D | the same rho grid, sigma in {8, 12, 20, 35, 60} | `calibration_high` |
| `noise_sweep/` | 300-319 | D | `V@<selected rho>\|<sigma>` and `V@0.25\|<sigma>` at every sigma, plus `V@0.1\|0,V@0.5\|0,V@1\|0` | `test` |
| `noise_sweep/` | 300-319 | D | `VT@<selected rho>\|<sigma>,VX@<selected rho>\|<sigma>` at every sigma | `test_variants` |
| `rho_rule/` | 240-259 | D | `V@0.05\|0,V@0.1\|0,V@0.25\|0,V@0.5\|0,V@1\|0` | `calibration` |
| `rho_rule/` | 260-279 | D | `V@0.25\|0,V@0.25\|1.5,V@0.25\|5` | `confirmation` |
| `rho_rule/` | 240-259 | D | the rho grid at sigma 5 and 1.5 | `noisy_calibration` |
| `rho_rule/` | 260-279 | D | `V@1\|0,V@1\|5,V@1\|1.5,V@0.5\|0` | `noisy_confirmation` |
| `exo_sweep/` | 500-509 | X0.1 ... X0.9 | `V,sev,fema,shuf` | `exo_<share>` |
| `screening/` | 600-619 | D, B, M, BM (E1-E4) | `V,keepall,randK,topmaxK,thin,dense` (E2 and E4: first four) | `screening_E<k>` |
| `pairing/` | 700-719 | D | one of `V`, `indep1`, `indep1024`, `indep4096` per call | `pairing_<arm>` |

The exact arm list of every shipped file is also stored in its `meta` entry (`jobs` or `arms`). The
selected rho per noise level is the one in `results/noise_sweep/rho_selected.json`; the selection
rule is implemented and checked in `recompute/recompute_all.py`.

Frozen baselines (`results/frozen_baselines/`) are the plain-PPO backbone and the baseline arms that
do not use the Pain channel, stored by arm and then by seed:

```
python arenas/clean_corridor/launch/train.py --seeds 200-239 \
    --arms 'F:snap-only|0,F:cvar-ppo|0,F:supervised|0' --out-dir runs/frozen --name frozen
python arenas/clean_corridor/launch/train.py --seeds 500-509 --env X0.5 \
    --arms 'F:cvar-ppo|0,F:supervised|0' --out-dir runs/frozen --name exo_0.5
```

`F:snap-only` is the backbone with best-feasible snapshot selection, `F:cvar-ppo` is CVaR-PPO
(lambda 0.1, quantile 0.2), and `F:supervised` is supervised regression on admitted evidence. The
second command, with `--env X<share> --name exo_<share>` for the other shares, reproduces the `exo_*`
files exactly with torch 2.11 and numpy 2.1 (only the file layout and the metadata, such as `spill_w`
and `secs`, differ); with torch 2.8 and numpy 2.0 one of their 150 records (share 0.5, seed 501,
supervised) differs by 3e-6 in CVaR.

The shipped `frozen_<seed>.json` files (seeds 200-239) were produced before the corridor code was
frozen, and the first command reproduces them only up to floating-point differences that grow on a
few seeds. Every arm of the end-to-end table is compared with their `no-teach` backbone ("R-F" in the
docstring of `recompute/recompute_all.py`). That backbone differs from the one stored in `main/` by
up to 0.18 in CVaR on a few seeds, while the rerun backbone equals the one in `main/`. With the rerun
files, 14 printed lines change, 13 in the end-to-end section (table and text) and one in the component
controls. The backbone with snapshot selection becomes feasible on 37 seeds instead of 36 (two lines),
with median L speed 0.739 instead of 0.727. CVaR-PPO becomes feasible on 18 seeds instead of 19, and
the supervised regression's median H speed moves from 0.093 to 0.102. The other nine lines change by
one unit in their last printed digit. The paper and `recompute/recompute_all.py` use the shipped files.

Experiments that do not train a policy, or that fork one:

```
python arenas/clean_corridor/experiments/offline_admission/offline_admission.py adm --out-dir runs/offline
python arenas/clean_corridor/experiments/offline_admission/offline_admission.py exo --out-dir runs/offline
python arenas/clean_corridor/experiments/offline_admission/offline_admission.py scr --env E1 --out-dir runs/offline   # E1 ... E4
python arenas/clean_corridor/experiments/gate_sweep/gate_sweep.py all --out-dir runs/gate_sweep
python arenas/clean_corridor/experiments/gate_sweep/tolerance.py all --out-dir runs/gate_sweep
python arenas/clean_corridor/experiments/pairing/variance.py --out-dir runs/pairing
python arenas/clean_corridor/experiments/admission_checks/constructive_checks.py runs/constructive_checks.json
python arenas/clean_corridor/experiments/retention_fork/retention_fork.py --seed 420 --arm K --out-dir runs/retention_fork
```

`tolerance.py all` runs three stages: `check` (the copied gate code reproduces `clean_core.harvest`),
`sweep` (`tolerance_raw.json`) and `calseeds` (`tolerance_calseeds.json`: the self-calibrated tolerance
with twenty other calibration seeds, seed + 88888 + 1000 j for j = 1..20, on the 20,000-tape pool).

The retention fork runs seeds 420-459 for each arm `K` (cap 0.25 kept), `C02` (cap 0.02) and `F0`
(cap 0); `results/retention_fork/design.json` lists them. The first `K1` entry of
`pairing/offline_variance.json` checks the open-loop return formula on an exploring policy with
unseeded initial weights, so its second value changes from run to run (it stays below 1e-3).

## Recomputing the paper's numbers

```
python arenas/clean_corridor/recompute/recompute_all.py            # uses results/ next to it
python arenas/clean_corridor/recompute/recompute_all.py --results PATH
```

It prints one line per number, `name | computed | paper | status`, grouped by section, and a count
per status at the end. It takes about 10 seconds. Status `KNOWN` marks a documented difference. Such a
line prints the computed value, which, rounded as the paper prints it, must equal the documented value
below; the paper's value makes the line a match, and any other value a `MISMATCH`:

- the one-at-a-time row `eta 0.7`: the median is -0.0048, printed as -0.01 in the paper and as +0.00 by
  the script;
- the training time ratio, which is measured by `recompute/timing.py` rather than read from `results/`
  (this line prints no value);
- in the gate sweep, the spread of precision over `n_min` under noise: the paper's bound (0.004) is
  the value at sigma 1.5, and the line marked `KNOWN` prints the largest spread over sigma 0.5-2,
  0.008 at sigma 2;
- in the gate sweep, precision at tolerances of 2.7 to 4 noise SDs: the paper's range (0.980 to 0.995)
  is the lowest non-default tolerance at or above 2.7 SDs at each sigma (4/1.5 = 2.67 SDs at sigma 1.5
  counts as 2.7; printed as a match). The two lines marked `KNOWN` print the range over all grid points
  in that band, 0.896 to 1.000: the default tolerance at sigma 0.5 (3 SDs) gives 0.896, and 4 SDs at
  sigma 1, 1.5 and 2 give 1.000.

Lines with status `NOTE` print supporting values that have no single counterpart in the paper.

```
python arenas/clean_corridor/recompute/timing.py --seed 200 --reps 3
```

times the backbone and the final PAIN-PPO arm on one thread and prints the time per update of each
and their ratio.

## Where each result appears in the paper

| paper item | results/ |
|---|---|
| Figure "Three simulator arenas", panel (a) | `offline_admission/exo.json` |
| Figure "Three simulator arenas", panel (b) | `screening/`, `offline_admission/screening_E*.json` |
| Figure "Three simulator arenas", panel (c); table "Clean Corridor, end to end"; per-seed figure of every arm | `main/`, `frozen_baselines/frozen_*`, `controls/`, `supervised/` |
| Figure "The Clean Corridor" and "scoring the admission rule against ground truth" | `offline_admission/admission_batch.json`, `admission_checks/`, `gate_sweep/` |
| Table "Component controls" (corridor column) | `controls/`, `main/` (no shadow anchor), `noise_sweep/test_variants_*` |
| Figure "Clean Corridor, varying the exogenous share" | `exo_sweep/`, `frozen_baselines/exo_*`, `offline_admission/exo.json` |
| Table "Count-matched selection in the corridor" | `screening/`, `offline_admission/screening_E*.json` |
| Paired against independent verification | `pairing/` |
| Figure "Noisy verification and distribution shift", corridor panel | `noise_sweep/` |
| Calibration rule for the cap and table "One update, four arenas" (corridor row) | `rho_rule/`, `noise_sweep/` |
| Table "One-at-a-time sensitivity in the corridor" | `oat/`, `agreement/`, `alpha/` |
| Table "Measured cost-to-budget ratio" (corridor rows) | `main/`, `noise_sweep/test_*` |
| Table "Local theoretical predictions and empirical checks" (corridor row) | `main/` |
| Retention after a fork (corridor) | `retention_fork/` |
| Table "Verification cost per arena" (corridor row) | `main/` and `recompute/timing.py` |
