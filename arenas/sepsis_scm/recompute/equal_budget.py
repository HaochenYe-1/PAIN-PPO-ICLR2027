# -*- coding: utf-8 -*-
"""Sepsis, gain at equal interaction (appendix 'What bounds the gain', evidence-budget segment, seeds 40000-40015).

Inputs:
  results/equal_budget/eb/eb_<seed>.json          PPO backbone trained until it has used as many episodes as PAIN-PPO,
                                                  replays included (final eval; label eval at update 1,600)
  results/learned_verifier/arms/exact_<seed>.json  PAIN-PPO with the exact verifier (final algorithm, rho_P = 0.05)
Statistics: seed bootstrap of the mean (20,000 resamples, RandomState(0)), seeds in increasing order.

    python3 recompute/equal_budget.py
"""
import json
import os

import numpy as np

SEEDS = list(range(40000, 40016))


def ci(x, B=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(x):
    x = np.asarray(x, float)
    lo, hi = ci(x)
    return dict(n=int(len(x)), mean=float(x.mean()), ci=[lo, hi], pos=int((x > 0).sum()), neg=int((x < 0).sum()))


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    J = lambda p: json.load(open(p))
    pain, eb, eb1600 = [], [], []
    for s in SEEDS:
        e = J(os.path.join(root, 'equal_budget', 'eb', f'eb_{s}.json'))
        p = J(os.path.join(root, 'learned_verifier', 'arms', f'exact_{s}.json'))
        pain.append(float(p['train']['eval']['mean_return']))
        eb.append(float(e['train']['eval']['mean_return']))
        eb1600.append(float(e['train']['label_u1600']['mean_return']))
    pain, eb, eb1600 = np.array(pain), np.array(eb), np.array(eb1600)
    prim = summ(pain - eb)
    ext = summ(eb - eb1600)
    W = 'Appendix, sepsis: What bounds the gain (equal interaction)'
    rows = []

    def add(id_, quantity, paper, value):
        rows.append(dict(id=id_, where=W, quantity=quantity, paper=paper, value=value, match=(paper == value)))

    add('eb_lead', 'PAIN-PPO minus the equal-interaction backbone, mean [95% CI]', '+0.034 [+0.015,+0.055]',
        f"{prim['mean']:+.3f} [{prim['ci'][0]:+.3f},{prim['ci'][1]:+.3f}]")
    add('eb_n_seeds', 'number of seeds', '16', f"{prim['n']}")
    add('eb_n_pos', 'seeds with a positive lead', '12 positive', f"{prim['pos']} positive")
    add('eb_ext_gain', "extra training's gain in the backbone's own return (final minus update 1,600)", '+0.011',
        f"{ext['mean']:+.3f}")
    return rows


if __name__ == '__main__':
    R = numbers()
    w = max(len(r['id']) for r in R)
    for r in R:
        print(f"{r['id']:<{w}}  {'OK ' if r['match'] else 'BAD'}  paper {r['paper']:<24} value {r['value']:<24} {r['quantity']}")
    print(f"{sum(r['match'] for r in R)}/{len(R)} match")
