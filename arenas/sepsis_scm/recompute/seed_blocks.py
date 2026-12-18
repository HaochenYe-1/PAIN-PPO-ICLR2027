# -*- coding: utf-8 -*-
"""Sepsis simulator: the rule that sets rho, its confirmation block, and the measured cost-to-budget ratio.

Reads (numpy and the standard library only) results/seed_blocks/:
  calibration/   seeds 60000-60019: backbone none_<seed>.json and PAIN-PPO pain_r<rho>_<seed>.json, rho in RHOS
  confirmation/  seeds 60100-60119: backbone and PAIN-PPO at the selected rho (0.05)
  reference/     seeds 40000-40015: backbone and PAIN-PPO at rho 0.05

Rule (calibration block): G_s(rho) = final mean return of PAIN-PPO minus that of the same-seed backbone; a seed is
feasible when G_s >= -NB (NB = 52/1500, the arena's feasibility band); among the rho with at least 18 of 20 feasible
seeds take the largest median G rounded to two decimals, ties to the smaller rho.
Cost-to-budget ratio (tab:cost-budget): per training third (updates split into three equal parts), PAIN-PPO runs at
rho = 0.05 of all three blocks pooled (56 runs); binding fraction among calls with a correction, teaching share over all
calls, and the measured ratio = minus the mean cos(g_A, g_P) on the last minibatch of each update where the cap binds.
Mean intervals: seed bootstrap of the mean, 20,000 resamples, RandomState(0).

    python3 recompute/seed_blocks.py
"""
import glob
import json
import os

import numpy as np

CAL = list(range(60000, 60020))
CONF = list(range(60100, 60120))
RHOS = ['0.05', '0.1', '0.25', '0.5', '1']
NB = 52.0 / 1500.0
FEAS_EPS = 1e-9


def ci(x, B=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def decide(rows, med='median'):
    ok = [x for x in rows if x['feasible'] >= 18]
    if ok:
        best = sorted(ok, key=lambda x: (-round(x[med], 2), x['rho']))[0]; how = 'rule'
    else:
        best = sorted(rows, key=lambda x: (-x['feasible'], -round(x[med], 2), x['rho']))[0]; how = 'fallback (no candidate >= 18/20)'
    return best, how


def thirds(nU):
    return [(0, nU // 3), (nU // 3, 2 * nU // 3), (2 * nU // 3, nU)]


def ret(d):
    return d['train']['eval']['mean_return']


def numbers(results_root=None):
    root = results_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    SB = os.path.join(root, 'seed_blocks')
    L = lambda *p: json.load(open(os.path.join(SB, *p)))
    rows = []

    def add(id_, where, quantity, paper, value):
        rows.append(dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=paper == value))

    # ---------------- rule on the calibration block ----------------
    N = {s: L('calibration', f'none_{s}.json') for s in CAL}
    cells = []
    for r in RHOS:
        g = np.array([ret(L('calibration', f'pain_r{r}_{s}.json')) - ret(N[s]) for s in CAL])
        cells.append(dict(rho=float(r), median=float(np.median(g)), mean=float(g.mean()),
                          feasible=int(np.sum(g >= -NB - FEAS_EPS)), n=len(CAL)))
    best, how = decide(cells)
    desc = '; '.join(f"rho {c['rho']:g}: {c['feasible']}/20 feasible, median {c['median']:+.4f}" for c in cells)
    add('rho_rule', 'Sec. arbitration; tab:config-tiers; tab:crossarena',
        f'rho selected by the rule on the calibration block ({how}; {desc})', '0.05', f"{best['rho']:g}")

    # ---------------- confirmation block ----------------
    rs = f"{best['rho']:g}"
    Nc = {s: L('confirmation', f'none_{s}.json') for s in CONF}
    g = np.array([ret(L('confirmation', f'pain_r{rs}_{s}.json')) - ret(Nc[s]) for s in CONF])
    lo, hi = ci(g)
    add('confirmation_gain', 'tab:crossarena', f'gain on the fresh confirmation block (20 seeds) {g.mean():+.4f} '
        f'[{lo:+.4f},{hi:+.4f}], {int((g >= -NB - FEAS_EPS).sum())}/20 feasible, {int((g > 0).sum())}/{int((g < 0).sum())} +/-',
        '+0.0329 (20 fresh)', f'{g.mean():+.4f} ({len(g)} fresh)')
    add('confirmation_ci', 'tab:crossarena (interval not printed)', 'confirmation: mean interval excludes zero',
        'positive', 'positive' if lo > 0 else 'interval includes zero')

    # ---------------- cost-to-budget ratio, rho = 0.05 ----------------
    rho = 0.05
    files = sorted(glob.glob(os.path.join(SB, 'calibration', 'pain_r0.05_*.json'))
                   + glob.glob(os.path.join(SB, 'confirmation', 'pain_r0.05_*.json'))
                   + glob.glob(os.path.join(SB, 'reference', 'pain_r0.05_*.json')))
    SH, BD, TC, TB = [], [], [], []
    for f in files:
        d = json.load(open(f))
        assert abs(d['flags']['rho_P'] - rho) < 1e-12
        t = d['traj']
        sh = np.array(d['tel']['share'], float); bd = np.array(d['tel']['bound'], bool)
        nU = len(t['cos']); assert sh.size == 4 * nU and d['tel']['counters']['n_arb'] == sh.size
        sh = sh.reshape(nU, 4); bd = bd.reshape(nU, 4)
        assert np.abs(np.array(t['share'], float) - sh[:, 3]).max() < 1e-12   # traj = last minibatch of each update
        SH.append(sh); BD.append(bd); TC.append(np.array(t['cos'], float)); TB.append(np.array(t['bind'], bool))
    SH = np.stack(SH); BD = np.stack(BD); TC = np.stack(TC); TB = np.stack(TB)
    nR, nU = TC.shape
    Bv, Sv, Pv = [], [], []
    for a_, b_ in thirds(nU):
        sh = SH[:, a_:b_, :]; bd = BD[:, a_:b_, :]; tc = TC[:, a_:b_]; tb = TB[:, a_:b_]
        arm = sh > 0
        Bv.append(float(bd[arm].mean())); Sv.append(float(sh.mean())); Pv.append(float(-tc[tb].mean()))
    where = f'tab:cost-budget (sepsis row; {nR} runs, {nU} updates, thirds)'
    add('cost_runs', where, 'PAIN-PPO runs at rho 0.05 pooled', '56 runs', f'{nR} runs')
    add('cost_binding', where, f'cap binds, per third {[round(v, 4) for v in Bv]}', '0.78 to 0.90',
        f'{min(Bv):.2f} to {max(Bv):.2f}')
    add('cost_share', where, f'teaching share over all calls, per third {[round(v, 5) for v in Sv]}', '0.040 to 0.045',
        f'{min(Sv):.3f} to {max(Sv):.3f}')
    add('cost_ratio', where, f'measured rho*, per third {[round(v, 5) for v in Pv]}', '-0.069 to -0.034',
        f'{min(Pv):.3f} to {max(Pv):.3f}')
    add('cost_below_cap', where, 'measured ratio below the calibrated rho in every third', 'below',
        'below' if max(Pv) < rho else 'not below')
    return rows


def main():
    rows = numbers()
    w = max(len(r['id']) for r in rows)
    for r in rows:
        print(f"{'OK ' if r['match'] else 'XX '} {r['id']:<{w}}  paper: {r['paper']:<22}  recomputed: {r['value']:<22} "
              f"[{r['where']}] {r['quantity']}")
    print(f"# {sum(r['match'] for r in rows)}/{len(rows)} match")


if __name__ == '__main__':
    main()
