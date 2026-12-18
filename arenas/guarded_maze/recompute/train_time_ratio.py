"""Wall-clock training time of PAIN-PPO relative to Return Capping, from results/timing/components_wallclock.csv.

    python recompute/train_time_ratio.py [RESULTS_DIR]

The file holds the start and end of each run (seconds from the first start) for the component batch on seeds 0-19:
PAIN-PPO with the final configuration and Return Capping, 2M environment steps each, run on one CPU core per run
on a shared machine. The ratio is taken per seed and summarized by the median and the range.
"""
import csv
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results')
d = {}
for r in csv.DictReader(open(os.path.join(R, 'timing', 'components_wallclock.csv'))):
    d[(r['arm'], int(r['seed']))] = int(r['end_s']) - int(r['start_s'])
seeds = sorted(s for a, s in d if a == 'painppo')
assert seeds == sorted(s for a, s in d if a == 'rc') == list(range(20))
ratio = [d[('painppo', s)] / d[('rc', s)] for s in seeds]
print(f"median run time: PAIN-PPO {st.median(d[('painppo', s)] for s in seeds):.1f} s, "
      f"Return Capping {st.median(d[('rc', s)] for s in seeds):.1f} s")
print(f'per-seed ratio PAIN-PPO / Return Capping: median {st.median(ratio):.2f}, range {min(ratio):.2f} to {max(ratio):.2f} ({len(ratio)} seeds)')
