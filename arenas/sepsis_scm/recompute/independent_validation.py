# -*- coding: utf-8 -*-
"""Sepsis, paired against independent verification (appendix 'Paired against independent verification').

Inputs (results/independent_validation/, segment S3, lambda 0.25, seeds 14000-14015):
  seg/S3_<seed>.json        arms none (backbone), pain_final (paired memory), cf_indep_final (independent memory),
                            final algorithm; memory summaries mem_cf / mem_ind
  exactD/exactD_<seed>.json exact conditional value D of every admitted lesson of both memories (dynamic programming)
Statistics: seed bootstrap of the mean (20,000 resamples, RandomState(0)); correctness = share of admitted lessons with
D > 0 pooled over seeds (seed-cluster bootstrap for its interval). The bootstrap runs over the seeds in SEED_ORDER, the
order of the runs in the segment's original result file; the resamples depend on this order.

    python3 recompute/independent_validation.py
"""
import json
import os

import numpy as np

SEED_ORDER = [14003, 14004, 14000, 14001, 14002, 14005, 14007, 14006, 14008, 14009, 14010, 14014, 14012, 14011,
              14013, 14015]


def ci(x, B=20000, seed=0):
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cluster_share(num, den, B=20000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.RandomState(seed)
    idx = np.arange(len(num))
    bs = []
    for _ in range(B):
        s = rng.choice(idx, len(idx))
        d = den[s].sum()
        if d > 0:
            bs.append(num[s].sum() / d)
    return float(num.sum() / den.sum()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def summ(x):
    x = np.asarray(x, float)
    lo, hi = ci(x)
    return dict(n=len(x), mean=float(x.mean()), ci=[lo, hi], pos=int((x > 0).sum()), neg=int((x < 0).sum()))


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    D = os.path.join(root, 'independent_validation')
    J = lambda p: json.load(open(p))
    S = SEED_ORDER
    MY = {s: J(os.path.join(D, 'seg', f'S3_{s}.json')) for s in S}
    XD = {s: J(os.path.join(D, 'exactD', f'exactD_{s}.json')) for s in S}
    ret = lambda r, arm: r['arms'][arm]['eval']['mean_return']
    R1 = summ([ret(MY[s], 'cf_indep_final') - ret(MY[s], 'none') for s in S])
    acc = {}
    for nm in ('mem_cf', 'mem_ind'):
        num = [sum(1 for v in XD[s][nm].values() if v['D'] > 0) for s in S]
        den = [len(XD[s][nm]) for s in S]
        acc[nm] = cluster_share(num, den)
    W = 'app:pairing'
    rows = []

    def add(id_, quantity, paper, value):
        rows.append(dict(id=id_, where=W, quantity=quantity, paper=paper, value=value, match=(paper == value)))

    add('iv_gain', 'independent verifier: gain over the backbone, mean [95% CI]', '+0.049 [+0.031,+0.067]',
        f"{R1['mean']:+.3f} [{R1['ci'][0]:+.3f},{R1['ci'][1]:+.3f}]")
    add('iv_pos', 'independent verifier: seeds with a positive gain', '15 of 16 seeds', f"{R1['pos']} of {R1['n']} seeds")
    add('iv_acc_paired', 'share of corrections admitted with pairing that raise the expected return (exact D > 0)', '96%',
        f"{100 * acc['mem_cf'][0]:.0f}%")
    add('iv_acc_indep', 'share of corrections admitted with independent draws that raise the expected return', '86%',
        f"{100 * acc['mem_ind'][0]:.0f}%")
    return rows


if __name__ == '__main__':
    R = numbers()
    w = max(len(r['id']) for r in R)
    for r in R:
        print(f"{r['id']:<{w}}  {'OK ' if r['match'] else 'BAD'}  paper {r['paper']:<24} value {r['value']:<24} {r['quantity']}")
    print(f"{sum(r['match'] for r in R)}/{len(R)} match")
