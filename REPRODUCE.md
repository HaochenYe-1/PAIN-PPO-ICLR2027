# Reproducing the paper's tables and figures

This file maps each table and figure of the paper for the three simulator arenas to the script that recomputes it from the result files and to the command that trains it from scratch. The last section covers Table 1 of the theory appendix, which one script recomputes without result files. Table, figure and appendix numbers follow the typeset paper.

Before recomputing, download the result files (see the top-level [README](README.md)):

```bash
python scripts/download_results.py
```

The arena READMEs give the full settings, the seeds, the arm grammar and the expected run times:
[`arenas/clean_corridor/README.md`](arenas/clean_corridor/README.md),
[`arenas/guarded_maze/README.md`](arenas/guarded_maze/README.md),
[`arenas/sepsis_scm/README.md`](arenas/sepsis_scm/README.md).

The execution experiment (Section 5.5 and Appendix F.4) is not included: its market data and execution system are confidential.

## Clean Corridor

Run from the repository root. The numbers are printed by `python arenas/clean_corridor/recompute/recompute_all.py` (about 10 seconds); the second column names its section of the output. Lines marked `KNOWN` are documented differences, listed at the end of the output and in the arena README. Training rows refer to the `--name` column of the training table in the arena README; each row there is one call of `arenas/clean_corridor/launch/train.py`.

| Paper | Recompute (`recompute_all.py` section) | Training (arena README) |
|---|---|---|
| Figure 2 (a) | Exogenous-share sweep (offline admission at each share) | `offline_admission.py exo` |
| Figure 2 (c); Table 4; Figure 6 | Main results | `train.py` rows `main`, `controls`, `supervised`, `same_anchor`; frozen baselines (`--name frozen`) |
| Figure 5; Appendix F.1 and F.1.3 (admission scored against ground truth, gate parameters) | Offline admission; Gate sweep | `offline_admission.py adm`; `gate_sweep.py all`; `tolerance.py all`; `constructive_checks.py` |
| Table 3 (corridor column) | Component controls table | `train.py` rows `controls`, `main`, `test_variants` |
| Figure 7 | Exogenous-share sweep | `train.py` rows `exo_<share>`; frozen baselines (`--name exo_0.5`); `offline_admission.py exo` |
| Figure 2 (b); Table 5 | Count-matched selection | `train.py` rows `screening_E<k>`; `offline_admission.py scr --env E1` ... `E4` |
| Appendix F.1.5 (corridor part) | Paired against independent verification | `train.py` rows `pairing_<arm>`; `pairing/variance.py` |
| Figure 3 (a) | Noise sweep | `train.py` rows `calibration_low`, `calibration_high`, `test`, `test_variants` |
| Table 22 (corridor row); calibration rule of Appendix H.4 | Rho rule; Noise sweep | `train.py` rows `calibration`, `confirmation`, `noisy_calibration`, `noisy_confirmation` |
| Table 20 (corridor rows); Table 21 | Sensitivity | `train.py` rows `oat`, `agreement`, `alpha` |
| Table 23 (corridor rows) | Cost-to-budget ratio | `train.py` rows `main`, `test` |
| Table 24 (corridor row) | Local predictions: corridor direction check | `train.py` row `main` |
| Appendix H.4 text (corridor retention fork) | Retention fork | `retention_fork.py --seed <420-459> --arm <K, C02, F0>` |
| Table 2 (corridor row) | Verification cost; `python arenas/clean_corridor/recompute/timing.py --seed 200 --reps 3` | `train.py` row `main` |

## Guarded Maze

Training needs the pinned environment and the upstream code built by `setup_rcap.sh`; see the arena README. The training commands below run from `arenas/guarded_maze/`. `launch/runs.txt` lists the arm, the seeds and the result files of every run, and `launch/run_all.sh` runs them all. A new run is written under its arm name, with the telemetry keys of the current code; `launch/runs.txt` gives the published file it corresponds to, and the arena README gives the published key of each telemetry field. `recompute_all.py` reads the published names and keys and stops with an error on telemetry that uses the current keys.

The recompute scripts need only `numpy` (and `matplotlib` for the figure). Run them from the repository root:

```bash
python arenas/guarded_maze/recompute/recompute_all.py
python arenas/guarded_maze/recompute/train_time_ratio.py
python arenas/guarded_maze/recompute/plot_curves.py
```

| Paper | Recompute | Training (`launch/train.sh ARM SEED`) |
|---|---|---|
| Figure 2 (d); Table 6 | `recompute_all.py`, maze-blocks table | `painppo`, `rc`; seeds 100-139, 220-299 |
| Figure 2 (e); Table 7; Appendix F.2.1 | `recompute_all.py`, maze-retention table and confirmation-block fork | `fork_off`, `fork_kept`, `fork_frozen`, `rc_fork` with `OUT=runs/fork`; seeds 100-139, 260-299 (`fork_off`, `fork_kept` also 220-259) |
| Figure 9 | `plot_curves.py` | `painppo`, `rc` (main runs) |
| Table 2 (maze row); Appendix F.2 replay cost | `recompute_all.py`, replay cost; `train_time_ratio.py` | `painppo`, `rc`; seeds 0-19 for the timing file |
| Table 3 (maze rows); Table 20 (`n_min`, `epsilon_noise`) | `recompute_all.py`, component controls | `nmin1`, `painppo`, `nmin3`, `nmin4`, `no_tail`, `eps1.5`, `eps3.0`, `rc`; seeds 0-19 |
| Table 20 (purity) | `recompute_all.py`, agreement threshold (purity) | `purity0.4`, `purity0.5`, `purity0.7`; seeds 100-139, 220-299 |
| Table 22 (maze row); choice of `rho_P` | `recompute_all.py`, rho_P calibration | `rho0.05` ... `rho1.0`, seeds 320-339; `painppo`, `rc`, seeds 340-359 |
| Table 23 and Table 24 (maze rows) | `recompute_all.py`, telemetry | `painppo` (main runs) |

## Sepsis simulator

Run from the repository root. `python arenas/sepsis_scm/recompute/recompute_all.py` prints the numbers, grouped by module; `recompute_all.py <module>` runs one module. The experiments need the simulator parameters unpacked from `arenas/sepsis_scm/data/diab_txr_mats-replication.zip` (see the arena README). `WORKERS` (or the first argument of a `run.sh`) sets the number of parallel processes.

| Paper | Recompute module | Training |
|---|---|---|
| Figure 2 (f); Section 5.3; Figure 10; Appendix F.3.1 (mortality, lambda dial, lambda = 1 control) | `main_results` | `bash arenas/sepsis_scm/experiments/main_results/run.sh 8` |
| Table 3 (sepsis column) | `main_results`, `retention` | `main_results/run.sh`; `memory_controls/run.sh`; `drift/run.sh` |
| Table 2 (sepsis row); memory size | `main_results` | `main_results/run.sh`; wall-clock: `PYTHONPATH=. python3 arenas/sepsis_scm/experiments/main_results/timing.py --seeds 34000,34001,34002` |
| Table 10 | `main_results` | `main_results/run.sh`; `seed_blocks/run.sh`; `policy_class_ceiling/run.sh` |
| Table 22 (sepsis row); Table 23 (sepsis rows); choice of `rho_P` | `main_results` (main entry of Table 22); `seed_blocks`; `retention` (fork entry of Table 22) | `bash arenas/sepsis_scm/experiments/seed_blocks/run.sh 32` |
| Appendix F.3.1 (severity-only memory, other backbones) | `retention` | `bash arenas/sepsis_scm/experiments/memory_controls/run.sh` |
| Section 5.4 (distribution shift, rehearsal and anchor controls) | `retention` | `bash arenas/sepsis_scm/experiments/drift/run.sh` |
| Figure 3 (b); Table 8 (retention fork, EWC and A-GEM) | `retention` | `STEP=A bash arenas/sepsis_scm/experiments/retention_fork/run.sh`, then the same with `STEP=B`; `STEP=DEV` and `STEP=CONTROLS` give the EWC grid and the controls |
| Appendix F.3.2 | `learned_verifier` | `bash arenas/sepsis_scm/experiments/learned_verifier/run.sh` |
| Appendix F.3.4 (equal interaction) | `equal_budget` | `bash arenas/sepsis_scm/experiments/equal_budget/run.sh` (after `learned_verifier`) |
| Appendix F.1.5 (sepsis part) | `independent_validation` | `bash arenas/sepsis_scm/experiments/independent_validation/run.sh` |
| Appendix F.3.3; Table 9 | `independent_q` | `bash arenas/sepsis_scm/experiments/independent_q/run.sh` |
| Appendix H.2 (admission gate as an agreement degree) | `gate_equivalence` | `bash arenas/sepsis_scm/experiments/gate_equivalence/run.sh` (after `independent_q`) |
| Table 24 (sepsis row) | `theorem_check` | `bash arenas/sepsis_scm/experiments/theorem_check/run.sh` (after `independent_q`) |

`independent_q` reads the stage-A fork points shipped in `results/retention_fork/fork_points`, so it does not need the retention fork to be rerun first. After a rerun, `recompute_all.py --results runs/sepsis_scm <module>` recomputes from the new files.

## Theory (Appendix C.2)

`python theory/separation_numcheck.py` recomputes Table 1 (numerical check of the shared-parameter construction) in under a second and compares it with the printed values. It needs no result files: it reruns both dynamics and writes their trajectories to `runs/theory/separation_numcheck_trajectories.csv`. The trajectories of this default run are shipped as `theory/results/separation_numcheck_trajectories.csv`. `--no-teaching` is the negative control, in which PAIN-PPO equals PPO.
