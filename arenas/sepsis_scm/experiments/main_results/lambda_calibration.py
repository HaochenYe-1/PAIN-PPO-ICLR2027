# -*- coding: utf-8 -*-
"""Calibration of the lambda grid: share of avoidable deaths and mortality along lambda.

Calibration policy: epsilon-greedy (epsilon = 0.15) on the value-iteration optimum of the marginal MDP. On each of the
two dedicated calibration seeds (90001, 90002), 1,500 tapes are rolled out at each lambda of the grid; every death is
labelled avoidable when some single-step single-action replacement on the same tape changes the outcome
(gt.batch_label). The grid values quoted in the paper are those of seed 90002. Runs in a few seconds.

    python lambda_calibration.py --out results/main_results/lambda_calibration.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from arenas.sepsis_scm.scm import SepsisSCM
from arenas.sepsis_scm.policy import value_iteration, eps_greedy
from arenas.sepsis_scm.gt import batch_label

LAM_GRID = [0.25, 0.57, 0.81, 0.94, 0.975]
SEEDS = [90001, 90002]
EPS = 0.15
N_TAPES = 1500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cells = []
    for lam in LAM_GRID:
        env = SepsisSCM(lam=lam)
        _, Q = value_iteration(env)
        pol = eps_greedy(Q, EPS)
        for s in SEEDS:
            _, _, st = batch_label(env, env.make_tapes(N_TAPES, seed=s), pol)
            cells.append(dict(lam=lam, seed=s, n_tapes=N_TAPES, n_death=st['n_death'], n_avoidable=st['n_avoidable'],
                              avoidable_rate=st['avoidable_rate'], death_rate=st['death_rate']))
            print(f"lam={lam} seed={s} avoidable {st['n_avoidable']}/{st['n_death']} = {st['avoidable_rate']:.4f} "
                  f"mortality {st['death_rate']:.4f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(eps=EPS, n_tapes=N_TAPES, lam_grid=LAM_GRID, seeds=SEEDS, cells=cells), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
