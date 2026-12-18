# Bad Outcomes Need Not Mean Bad Actions: Counterfactually Verified Pain Memory for Policy Optimization

Haochen Ye\*, Boyu Sun\*, Wen Shuai, Yamin Wang, Ziliang Shen

\* Equal contribution.

ICLR 2027 · Paper: [OpenReview](https://openreview.net/forum?id=U3Bmzztjq3)

This repository contains a reference implementation of PAIN, the code and results of the three simulated arenas reported in the paper (Clean Corridor, Guarded Maze, and the sepsis simulator), and scripts that recompute the paper's numbers for these arenas from the per-seed results. [`theory/`](theory/) holds the script and the trajectories of the numerical check in the theory appendix.

## What PAIN does

When exogenous randomness dominates the return, a bad outcome does not show that the agent's action was at fault, and later policy updates can erase the rare lessons that were. PAIN (Paired Attribution of Improvable Negatives) adds a second channel to PPO that keeps only corrections verified by counterfactual replay:

1. **Tail screening.** Only episodes in the failure tail of the current batch are inspected.
2. **Paired replay.** At a selected decision, local alternatives to the executed action are replayed under the same recorded realization of the exogenous randomness, so the comparison removes everything the action does not control.
3. **Recurrence.** A correction is authorized only when the same direction is supported on at least `n_min` distinct realizations.

Each authorized correction becomes a one-sided retention constraint at its stored state. Its gradient is added to the PPO gradient through a relative-norm cap. Rewards, the critic, and the advantage estimates are not changed, and with an empty memory the update is exactly PPO.

## The algorithm

For a candidate action `a` at time `t` of an episode with recorded realization `ω`, the paired gain is

```
Δ_t(a; a0, ω) = J(a; ω, t) − J(a0; ω, t)
```

where `J` replays the episode from `t` with the action replaced and the continuation rule held fixed.

**Verified correction (Eq. 2).** For probes `a_1, ..., a_K` with gains `G_i = Δ_t(a_i; a0, ω)`,

```
G_com = max(0, median_l G_l)
h_i   = max(0, G_i − G_com − ε_noise)
a*    = a0 + Σ_i h_i (a_i − a0) / Σ_i h_i          (no correction if all h_i = 0)
```

For discrete actions, `a*` is the verified alternative itself.

**Retention constraint (Eq. 3).** With `z_θ(s)` the deterministic policy output, `d_j = z_target − z_bad` and `d̂_j = d_j / ||d_j||`,

```
ψ_j(θ) = η ||d_j|| − < z_θ(s_j) − z_bad_j , d̂_j >       (continuous actions)
ψ_j(θ) = η − π_θ(a*_j | s_j)                             (discrete actions)
L_P(θ) = Σ_j w_j [ψ_j(θ)]_+^2 / (Σ_j w_j + ε_num)
```

The constraint is one-sided: progress beyond the retained fraction `η` of the verified change costs nothing.

**Capped update (Eq. 4).** With `g_A` the PPO gradient and `g_P = ∇_θ L_P`,

```
g_corr  = α_P g_P · min(1, ρ_P ||g_A|| / ||α_P g_P||)      (g_corr = 0 if g_P = 0)
g_final = g_A + g_corr
```

so the correction never exceeds a fraction `ρ_P` of the PPO gradient norm. `ρ_P` is calibrated per arena by a fixed rule on held-out seeds: among `{0.05, 0.1, 0.25, 0.5, 1}`, keep the candidates with at least 18 of 20 calibration seeds feasible, take the one with the largest median tail gain (near-ties go to the smaller value), and confirm it on a fresh block of seeds.

**One iteration.**

```
collect an on-policy batch B_u with π_θu
g_A ← ∇ L_PPO(B_u);  g_P ← ∇ L_P(memory M_{u-1})
θ_{u+1} ← optimizer step with g_A + g_corr
if a memory refresh is scheduled (on the snapshot θ_u):
    gate 1: pick the failure-tail episodes of B_u and the decisions to probe
    gate 2: replay the probes under the recorded realization; keep records with some h_i > 0
    gate 3: pool each record with stored records at matching states into an entry j;
            authorize j when n_j ≥ n_min and its realizations agree on the direction
```

The memory rules (how records are pooled, how conflicting evidence weakens an entry, and how authorized entries are weighted and forgotten) are given in Appendix H of the paper and implemented in [`pain/`](pain/).

## Repository layout

| Path | Content |
|---|---|
| [`pain/`](pain/) | Reference implementation of PAIN for use with any PPO code: replay interface, verification, correction memory, retention constraint, and capped update. |
| [`tests/`](tests/) | Unit tests of the reference implementation against worked examples. |
| [`examples/`](examples/) | A small replayable toy problem that runs PAIN-PPO and plain PPO on a CPU in a few seconds. It illustrates the API and is not an experiment of the paper. |
| [`arenas/clean_corridor/`](arenas/clean_corridor/) | Clean Corridor: the code used for the paper, launch scripts, results, and recompute scripts. |
| [`arenas/guarded_maze/`](arenas/guarded_maze/) | Guarded Maze: our additions to the Return Capping code base as a patch and new files, a setup script that fetches the upstream code, launch scripts, results, and recompute scripts. |
| [`arenas/sepsis_scm/`](arenas/sepsis_scm/) | Sepsis simulator: the code used for the paper, launch scripts, results, and recompute scripts. |
| [`theory/`](theory/) | `separation_numcheck.py`, which recomputes Table 1 (the numerical check of the shared-parameter construction in Appendix C.2), and the trajectories of its default run. |
| [`scripts/`](scripts/) | `download_results.py`, which fetches the result files of the three arenas and checks them against each arena's `MANIFEST.txt`. |

The arena directories hold the exact code that produced the paper's numbers. Each has its own README with the settings of that arena, the training command for every reported arm, and the map from tables and figures to scripts.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CPU is enough for the reference implementation, the example, the tests, and every recompute script. The Guarded Maze needs its own pinned environment (see [`arenas/guarded_maze/README.md`](arenas/guarded_maze/README.md)).

## Use PAIN with your own PPO

See [`pain/README.md`](pain/README.md) and [`examples/`](examples/).

## Reproduce the paper's numbers

The result files of the three arenas are not in the git history. They are attached to the GitHub release `results-v1` as one archive per arena (about 166 MB compressed and 725 MB unpacked in total). Fetch them first:

```bash
python scripts/download_results.py                        # all three arenas
python scripts/download_results.py --arena sepsis_scm     # one arena
python scripts/download_results.py --from-dir DIR         # use archives already downloaded into DIR
```

The script needs only the Python standard library. It checks the SHA-256 of each archive, unpacks it into `arenas/<arena>/results/`, and checks every file against that arena's `MANIFEST.txt`. It exits with a non-zero status if anything does not match.

Then recompute the numbers:

```bash
python arenas/clean_corridor/recompute/recompute_all.py
python arenas/guarded_maze/recompute/recompute_all.py
python arenas/sepsis_scm/recompute/recompute_all.py
```

`python theory/separation_numcheck.py` recomputes Table 1 of the theory appendix in under a second; it needs no download.

Each arena script reads the downloaded per-seed results and prints the numbers the paper reports for that arena. [`REPRODUCE.md`](REPRODUCE.md) lists each table and figure with the script and the part of its output that recompute it, and the command that trains it from scratch. The arena READMEs list the few documented differences between a computed value and the paper (marked `KNOWN` in the Clean Corridor output). A training run is deterministic per seed on a fixed machine with fixed library versions. On another machine or with other library versions, runs of the same seed can differ, and the statistics are what should reproduce.

## Not included

The market data and the execution system of the paper's execution experiment are confidential, so its code and data are not released.

## Third-party code

- `arenas/sepsis_scm/extern/` and `arenas/sepsis_scm/data/diab_txr_mats-replication.zip`: code and learned simulator parameters from [clinicalml/gumbel-max-scm](https://github.com/clinicalml/gumbel-max-scm), MIT license, unmodified.
- The Guarded Maze runs on the Return Capping code of Mead et al. (ICML 2025), [HarryMJMead/cvar-return-capping](https://github.com/HarryMJMead/cvar-return-capping). It is not redistributed here: `arenas/guarded_maze/setup_rcap.sh` fetches it at a fixed commit and applies our changes.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Our code is released under the MIT license ([LICENSE](LICENSE)).

## Citation

```bibtex
@inproceedings{ye2027pain,
  title     = {Bad Outcomes Need Not Mean Bad Actions: Counterfactually Verified Pain Memory for Policy Optimization},
  author    = {Ye, Haochen and Sun, Boyu and Shuai, Wen and Wang, Yamin and Shen, Ziliang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
