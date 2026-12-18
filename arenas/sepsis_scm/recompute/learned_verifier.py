# -*- coding: utf-8 -*-
"""Sepsis, a fitted model as the verifier (appendix 'A fitted model as the verifier').

Inputs (results/learned_verifier/):
  arms/<verifier>_<seed>.json   seeds 40000-40015; verifier none (backbone), exact (exact replay), cov1_100000
                                (fitted on 100,000 episodes with uniformly random treatments), paired_100000 (fitted on
                                100,000 episodes with paired random deviations); final algorithm, rho_P = 0.05
  exactD/exactD_<seed>.json     exact conditional value D of every admitted lesson (dynamic programming); per fitted
                                verifier 'own' (its memory) and 'exact_vec' (the exact verifier's memory, same seed)
Statistics: seed bootstrap of the mean (20,000 resamples, RandomState(0)); precision = share of admitted lessons
with D > 0, pooled over seeds (seed-cluster bootstrap for its interval).

    python3 recompute/learned_verifier.py
"""
import json
import os

import numpy as np

SEEDS = list(range(40000, 40016))
VERS = ('exact', 'cov1_100000', 'paired_100000')


def ci(x, B=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cluster_share(num, den, B=20000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() <= 0:
        return float('nan'), [float('nan'), float('nan')]
    rng = np.random.RandomState(seed)
    idx = np.arange(len(num))
    bs = []
    for _ in range(B):
        s = rng.choice(idx, len(idx))
        d = den[s].sum()
        if d > 0:
            bs.append(num[s].sum() / d)
    return float(num.sum() / den.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summ(g):
    g = np.asarray(g, float)
    return dict(mean=float(g.mean()), ci=ci(g), n_pos=int((g > 0).sum()), n_neg=int((g < 0).sum()), n=len(g))


def f4(d):
    return f"{d['mean']:+.4f} [{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]"


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    D = os.path.join(root, 'learned_verifier')
    J = lambda p: json.load(open(p))
    A = {(v, s): J(os.path.join(D, 'arms', f'{v}_{s}.json')) for v in ('none',) + VERS for s in SEEDS}
    XD = {s: J(os.path.join(D, 'exactD', f'exactD_{s}.json')) for s in SEEDS}
    ret = lambda v, s: A[(v, s)]['train']['eval']['mean_return']
    rows = []

    def add(id_, where, quantity, paper, value):
        rows.append(dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=(paper == value)))

    W = 'app:sepsis-learned-verifier'
    # precision: share of admitted lessons with exact D > 0, pooled over the 16 seeds
    prec = {}
    for nm, (a, part) in (('cov1_100000', ('cov1_100000', 'own')), ('paired_100000', ('paired_100000', 'own')),
                          ('exact', ('cov1_100000', 'exact_vec'))):
        num = [sum(1 for v in XD[s][a][part].values() if v['D'] > 0) for s in SEEDS]
        den = [len(XD[s][a][part]) for s in SEEDS]
        prec[nm] = cluster_share(num, den)
    n_ep = sorted({A[(v, s)]['formation']['model']['data']['n_episodes'] for v in ('cov1_100000', 'paired_100000')
                   for s in SEEDS})
    add('lv_n_episodes', W, 'episodes in the fitting data of each covered model', '100,000',
        ', '.join(f'{x:,}' for x in n_ep))
    add('lv_prec_uniform', W, 'precision (share of admitted lessons with exact D > 0), model fitted under uniformly random treatments',
        '0.882', f"{prec['cov1_100000'][0]:.3f}")
    add('lv_prec_paired', W, 'precision, model fitted under paired random deviations', '0.852',
        f"{prec['paired_100000'][0]:.3f}")
    add('lv_prec_exact', W, 'precision, exact replay', '0.946', f"{prec['exact'][0]:.3f}")
    # end-to-end gains under the final update
    S = [s for s in SEEDS if ('none', s) in A and all((v, s) in A for v in VERS)]
    rho = sorted({A[(v, s)]['protocol']['rho'] for v in VERS for s in S})
    add('lv_rho', W, 'cap rho_P of the final update', 'rho_P=0.05', 'rho_P=' + ', '.join(f'{x:g}' for x in rho))
    add('lv_n_seeds', W, 'number of seeds', '16 seeds', f'{len(S)} seeds')
    g = {v: summ([ret(v, s) - ret('none', s) for s in S]) for v in VERS}
    add('lv_gain_uniform', W, 'gain over the same-seed backbone, model fitted under uniformly random treatments',
        '+0.0415 [+0.0207,+0.0632]', f4(g['cov1_100000']))
    add('lv_gain_paired', W, 'gain over the same-seed backbone, model fitted under paired random deviations',
        '+0.0451 [+0.0229,+0.0689]', f4(g['paired_100000']))
    add('lv_gain_exact', W, 'gain over the same-seed backbone, exact replay', '+0.0449 [+0.0250,+0.0671]', f4(g['exact']))
    d1 = summ([ret('cov1_100000', s) - ret('exact', s) for s in S])
    d2 = summ([ret('paired_100000', s) - ret('exact', s) for s in S])
    add('lv_diff_uniform', W, 'same-seed difference from exact replay, uniformly random treatments',
        '-0.0035 [-0.0137,+0.0103]', f4(d1))
    add('lv_diff_paired', W, 'same-seed difference from exact replay, paired random deviations',
        '+0.0002 [-0.0121,+0.0147]', f4(d2))
    return rows


if __name__ == '__main__':
    R = numbers()
    w = max(len(r['id']) for r in R)
    for r in R:
        print(f"{r['id']:<{w}}  {'OK ' if r['match'] else 'BAD'}  paper {r['paper']:<28} value {r['value']:<28} {r['where']}: {r['quantity']}")
    print(f"{sum(r['match'] for r in R)}/{len(R)} match")
