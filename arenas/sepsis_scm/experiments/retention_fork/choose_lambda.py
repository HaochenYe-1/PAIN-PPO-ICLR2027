"""Choose the EWC strength on the development seeds (50000-50005) by two rules.
    python -m arenas.sepsis_scm.experiments.retention_fork.choose_lambda <development results dir> <comma-separated grid>
Primary  lam_ret: smallest lam in the grid with, at every f in {1,0.1,0.02,0}, median over development seeds of pS_end >= T,
                  T = median over development seeds of pS at the fork - 0.01. If no lam qualifies: highest min-over-f
                  median pS (ties <= 0.001 -> smaller lam).
Secondary lam_R : argmax over the grid of the mean over development seeds and f in {0.1,0.02} of (A_end + B_end);
                  ties -> smaller lam.
pS = curve[i]['pS'] (mean over the stored states of the probability of the verified side).
Writes <development dir>/lam_choice.json and prints the full grid.
"""
import json, os, sys, statistics as st
import numpy as np

D = sys.argv[1]
GRID = sorted(float(x) for x in sys.argv[2].split(','))
SEEDS = list(range(50000, 50006)); FS = [1.0, 0.1, 0.02, 0.0]
R = {}
for lam in GRID:
    for f in FS:
        for s in SEEDS:
            fp = os.path.join(D, f'B_{s}_f{f}_ewc_r{lam}.json')
            R[(lam, f, s)] = json.load(open(fp))          # missing file -> error: the rule needs the full grid
fork = {}
for (lam, f, s), r in R.items():
    fork.setdefault(s, set()).add(r['curve'][0]['pS'])
assert all(len(v) == 1 for v in fork.values()), 'fork pS differs across runs of one seed'
pS_fork_med = st.median(next(iter(fork[s])) for s in SEEDS)
T = pS_fork_med - 0.01
grid = {}
for lam in GRID:
    g = {}
    for f in FS:
        rs = [R[(lam, f, s)] for s in SEEDS]
        last = [r['curve'][-1] for r in rs]
        tl = [r['cl']['telemetry'] for r in rs]
        g[str(f)] = dict(pS_end_median=st.median(c['pS'] for c in last), pS_med_end_median=st.median(c['pS_med'] for c in last),
                         viol_end_median=st.median(c['viol'] for c in last),
                         A_end_mean=float(np.mean([c['A'] for c in last])), B_end_mean=float(np.mean([c['B'] for c in last])),
                         dA_mean=float(np.mean([r['curve'][-1]['A'] - r['curve'][0]['A'] for r in rs])),
                         dB_mean=float(np.mean([r['curve'][-1]['B'] - r['curve'][0]['B'] for r in rs])),
                         ewc_over_gA_median=st.median(t['ewc_over_gA_median'] for t in tl),
                         n_penalty_nonzero_min=min(t['n_penalty_nonzero'] for t in tl),
                         tv_from_fork_mean_median=st.median(r['cl']['tv_from_fork_mean'] for r in rs))
    g['min_pS_end_median'] = min(g[str(f)]['pS_end_median'] for f in FS)
    g['qualifies'] = bool(g['min_pS_end_median'] >= T)
    g['score_R'] = float(np.mean([R[(lam, f, s)]['curve'][-1]['A'] + R[(lam, f, s)]['curve'][-1]['B'] for f in (0.1, 0.02) for s in SEEDS]))
    grid[str(lam)] = g
q = [lam for lam in GRID if grid[str(lam)]['qualifies']]
if q:
    lam_ret, how = q[0], 'smallest lambda meeting the threshold at every f'
else:
    best = max(grid[str(l)]['min_pS_end_median'] for l in GRID)
    lam_ret = min(l for l in GRID if grid[str(l)]['min_pS_end_median'] >= best - 0.001)
    how = 'no lambda met the threshold; highest min-over-f median pS (ties<=0.001 -> smaller)'
bestR = max(grid[str(l)]['score_R'] for l in GRID)
lam_R = min(l for l in GRID if grid[str(l)]['score_R'] == bestR)
out = dict(grid_values=GRID, pS_fork_median=pS_fork_med, T=T, lam_ret=lam_ret, lam_ret_rule=how, lam_R=lam_R,
           run_secondary=bool(lam_R != lam_ret), grid=grid)
json.dump(out, open(os.path.join(D, 'lam_choice.json'), 'w'), indent=1)
print(f'pS fork median {pS_fork_med:.4f}  T = {T:.4f}')
for lam in GRID:
    g = grid[str(lam)]
    print(f'lam={lam:<8g} ' + '  '.join(f"f={f}: pS {g[str(f)]['pS_end_median']:.3f} B {g[str(f)]['B_end_mean']:+.4f} A {g[str(f)]['A_end_mean']:+.4f}" for f in FS)
          + f"  | min pS {g['min_pS_end_median']:.3f} qual {g['qualifies']}  scoreR {g['score_R']:+.4f}")
print(f'lam_ret = {lam_ret} ({how});  lam_R = {lam_R};  run secondary: {lam_R != lam_ret}')
