"""Training curves of the Guarded Maze (the paper's maze training-curve figure): CVaR_5% of each 10,000-step training
batch, median and interquartile band over the 120 seeds per arm.

    python recompute/plot_curves.py [RESULTS_DIR] [OUT_FILE]      (default OUT_FILE: maze_curves.pdf)
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else 'maze_curves.pdf'
SEEDS = list(range(100, 140)) + list(range(220, 300))


def read(arm):
    C, steps = [], None
    for s in SEEDS:
        rows = list(csv.DictReader(open(os.path.join(R, 'main', f'{arm}_s{s}.csv'))))
        assert len(rows) == 200
        st = np.array([float(r['steps']) for r in rows]); assert steps is None or np.array_equal(st, steps); steps = st
        C.append([float(r['cvar0.05']) for r in rows])
    return steps, np.array(C)


fig, ax = plt.subplots(figsize=(3.4, 2.0))
for arm, col, lab in (('rc', '0.45', 'Return Capping'), ('painppo', 'tab:blue', 'PAIN-PPO')):
    steps, C = read(arm)
    ax.plot(steps / 1e6, np.median(C, 0), color=col, lw=1.4, label=lab)
    ax.fill_between(steps / 1e6, np.percentile(C, 25, 0), np.percentile(C, 75, 0), color=col, alpha=0.18, lw=0)
ax.axhline(-10, color='k', lw=0.8, ls='--')
ax.set_xlabel('environment steps (millions)'); ax.set_ylabel('CVaR$_{5\\%}$ of return'); ax.set_ylim(-60, 8)
ax.legend(frameon=False, loc='lower right', fontsize=7.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.savefig(OUT, bbox_inches='tight')
print('saved', OUT)
