"""Recompute the Clean Corridor numbers reported in the paper from the files in results/.

Usage:
    python recompute/recompute_all.py [--results PATH]

Only numpy and the standard library are used. Each number is printed as
    name | computed | paper | match / MISMATCH / KNOWN
where "computed" is rounded to the precision printed in the paper. A row is a match when the
rounded value equals the printed value. Rows marked KNOWN are documented differences: their rounded
value equals the documented one; a row whose value equals neither that nor the printed value is a
MISMATCH. The script ends with a count per status.

Conventions used throughout:
  * dCVaR and dMean of an arm are taken against a backbone PPO run of the same seed. "R-F" uses the
    frozen backbone in results/frozen_baselines/, "R-L" uses the backbone stored in the same result file.
  * Feasible = the best-feasible snapshot met the mean budget on the validation tapes (ckpt == 'feasible').
  * Paired comparisons use a two-sided exact sign test and a percentile bootstrap (10,000 resamples,
    RandomState(2030)) of the median paired difference.
  * Speeds b_0..b_3 are the regimes FLAT (NORMAL), L, U, H.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
ROWS = []          # (section, name, computed_str, paper_str, status)
SECTION = ['']


def section(title):
    SECTION[0] = title
    print(f'\n== {title} ==')


def _emit(name, comp, paper, status):
    ROWS.append((SECTION[0], name, comp, paper, status))
    print(f'{name} | {comp} | {paper} | {status}')


def num(name, value, paper, nd, sign=False, known=None):
    """Compare value rounded to nd decimals with the printed paper value (a float).

    known = (documented value, explanation) marks a documented difference: the row is KNOWN when the
    rounded value equals the documented one, and a MISMATCH when it equals neither that nor the paper."""
    fmt = f'{{:{"+" if sign else ""}.{nd}f}}'

    def show(x):
        r_ = round(float(x), nd)
        return fmt.format(r_ if r_ != 0 else 0.0)
    r = round(float(value), nd)
    comp = show(value)
    pap = fmt.format(paper)
    ok = abs(r - paper) < 0.5 * 10 ** (-nd) * 1e-6 or comp == pap
    if ok:
        status = 'match'
    elif known is not None and comp == show(known[0]):
        status = 'KNOWN: ' + known[1]
    else:
        status = 'MISMATCH'
    _emit(name, f'{comp} (raw {float(value):.6g})', pap, status)
    return ok


def integer(name, value, paper):
    ok = int(value) == int(paper)
    _emit(name, f'{int(value):,}', f'{int(paper):,}', 'match' if ok else 'MISMATCH')
    return ok


def sig(name, value, paper, digits=2):
    """Compare a p-value at the printed number of significant digits."""
    comp = float(f'{float(value):.{digits}g}')
    ok = math.isclose(comp, paper, rel_tol=1e-9)
    _emit(name, f'{comp:.{digits}g} (raw {float(value):.4g})', f'{paper:g}', 'match' if ok else 'MISMATCH')
    return ok


def claim(name, cond, computed_text, paper_text):
    _emit(name, computed_text, paper_text, 'match' if cond else 'MISMATCH')
    return cond


def note(name, text):
    _emit(name, text, '-', 'NOTE')


def jl(path):
    with open(path) as f:
        return json.load(f)


def med(v):
    return float(np.median(np.asarray(v, float)))


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(x, B_=10000, seed=2030):
    rs = np.random.RandomState(seed)
    x = np.asarray(x, float)
    n = len(x)
    m = np.array([np.median(x[rs.randint(0, n, n)]) for _ in range(B_)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def pr(u, v):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    w, l = int((u > v).sum()), int((u < v).sum())
    return dict(win=w, loss=l, p=sign_p(w, l), med=float(np.median(u - v)), mean=float(np.mean(u - v)), ci=boot_ci(u - v))


def feas(runs):
    return int(sum(r['ckpt'] == 'feasible' for r in runs))


def bmed(runs, j):
    return med([r[f'b_{j}'] for r in runs])


# ---------------------------------------------------------------------------------------------
# arguments and data
# ---------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
args = ap.parse_args()
RES = os.path.abspath(args.results)


def R(*p):
    return os.path.join(RES, *p)


SEEDS_MAIN = list(range(200, 240))
FZ = {s: jl(R('frozen_baselines', f'frozen_{s}.json')) for s in SEEDS_MAIN}
FL = {s: FZ[s]['no-teach'][str(s)] for s in SEEDS_MAIN}                     # frozen backbone, per seed
MAIN = {s: jl(R('main', f'main_{s}.json')) for s in SEEDS_MAIN}
CTRL = {s: jl(R('controls', f'controls_{s}.json')) for s in SEEDS_MAIN}
V = 'V@0.25|0'


def dRF(r, s, f='cvar'):
    return r[f] - FL[s][f]


# =============================================================================================
section('Main results: Clean Corridor end to end (40 seeds)')
# =============================================================================================
fb = [med([FL[s][f'b_{j}'] for s in SEEDS_MAIN]) for j in range(4)]
for j, (lab, p) in enumerate(zip(('FLAT', 'L', 'U', 'H'), (0.936, 0.935, 0.936, 0.934))):
    num(f'backbone speed {lab}', fb[j], p, 3)

arms = OrderedDict()
arms['snapshot selection'] = ([FZ[s]['snap-only'][str(s)] for s in SEEDS_MAIN], (3.8, 11.2, 0.4, 0.04, 0.29, [0.934, 0.727, 0.931, 0.927], 36))
arms['shuffled keys'] = ([CTRL[s]['shuf'] for s in SEEDS_MAIN], (5.2, 11.4, 1.2, -0.08, 0.23, [0.924, 0.682, 0.918, 0.917], 28))
arms['severity only'] = ([CTRL[s]['sev'] for s in SEEDS_MAIN], (7.9, 11.6, 5.3, -0.06, 0.25, [0.930, 0.697, 0.876, 0.886], 29))
arms['failure memory'] = ([CTRL[s]['fema'] for s in SEEDS_MAIN], (7.7, 11.7, 5.9, -0.05, 0.27, [0.930, 0.678, 0.872, 0.888], 29))
arms['CVaR-PPO'] = ([FZ[s]['cvar-ppo'][str(s)] for s in SEEDS_MAIN], (18.3, 22.6, 8.9, -1.02, 1.78, [0.882, 0.435, 0.935, 0.935], 19))
arms['supervised regression'] = ([FZ[s]['supervised'][str(s)] for s in SEEDS_MAIN], (35.2, 25.9, 42.4, -1.28, 2.07, [0.932, 0.062, 0.163, 0.093], 13))
arms['PAIN-PPO'] = ([MAIN[s][V] for s in SEEDS_MAIN], (41.1, 24.3, 47.4, 1.20, 1.02, [0.936, 0.371, 0.933, 0.893], 39))
DC = {}
for a, (runs, P) in arms.items():
    dc = np.array([dRF(r, s) for r, s in zip(runs, SEEDS_MAIN)])
    dm = np.array([dRF(r, s, 'mean') for r, s in zip(runs, SEEDS_MAIN)])
    DC[a] = dc
    num(f'{a}: dCVaR mean', dc.mean(), P[0], 1, True)
    num(f'{a}: dCVaR SD', dc.std(ddof=1), P[1], 1)
    num(f'{a}: dCVaR median', np.median(dc), P[2], 1, True)
    num(f'{a}: dMean mean', dm.mean(), P[3], 2, True)
    num(f'{a}: dMean SD', dm.std(ddof=1), P[4], 2)
    for j, lab in enumerate(('FLAT', 'L', 'U', 'H')):
        num(f'{a}: speed {lab}', bmed(runs, j), P[5][j], 3)
    integer(f'{a}: feasible of 40', feas(runs), P[6])
same_v = sum(all(CTRL[s]['V'][k] == MAIN[s][V][k] for k in ('cvar', 'mean', 'b_0', 'b_1', 'b_2', 'b_3', 'val_mean'))
             and CTRL[s]['V']['ckpt'] == MAIN[s][V]['ckpt'] for s in SEEDS_MAIN)
claim('PAIN-PPO in controls files equals the main files (seeds)', same_v == 40, f'{same_v}/40', '40/40 (consistency)')

dV = DC['PAIN-PPO']
order = ['backbone', 'snapshot selection', 'shuffled keys', 'severity only', 'failure memory', 'CVaR-PPO', 'supervised regression']
paper_w = [40, 40, 38, 40, 40, 38, 35]
ps = []
for a, pw in zip(order, paper_w):
    if a == 'backbone':
        w, l = int((dV > 0).sum()), int((dV < 0).sum()); p = sign_p(w, l)
    else:
        q = pr(dV, DC[a]); w, p = q['win'], q['p']
    ps.append(p)
    integer(f'sign test wins of 40 vs {a}', w, pw)
claim('all seven sign-test p <= 1.4e-6', max(ps) <= 1.4e-6 + 1e-12 and float(f'{max(ps):.2g}') == 1.4e-6,
      f'max p {max(ps):.3g}', 'p <= 1.4x10^-6')
for a, (pm, lo, hi) in (('supervised regression', (8.0, 4.4, 10.5)), ('CVaR-PPO', (7.5, 4.9, 14.4))):
    q = pr(dV, DC[a])
    num(f'lead over {a}: median', q['med'], pm, 1, True)
    num(f'lead over {a}: CI low', q['ci'][0], lo, 1, True)
    num(f'lead over {a}: CI high', q['ci'][1], hi, 1, True)
fast = [s for s in SEEDS_MAIN if FL[s]['b_1'] >= 0.93]
gt50 = [s for s, x in zip(SEEDS_MAIN, dV) if x > 50]
integer('seeds with gain above 50', len(gt50), 19)
integer('backbone fast in L (>= 0.93)', len(fast), 21)
claim('all gain>50 seeds lie among fast-L seeds', set(gt50) <= set(fast), f'{len(set(gt50) & set(fast))} of {len(gt50)} inside', 'all inside')
num('median gain on the 21 fast-L seeds', med([dV[SEEDS_MAIN.index(s)] for s in fast]), 65.5, 1, True)
num('median gain on the other 19 seeds', med([dV[SEEDS_MAIN.index(s)] for s in SEEDS_MAIN if s not in fast]), 15.2, 1, True)
claim('PAIN-PPO improves the tail on every seed', int((dV > 0).sum()) == 40, f'{int((dV > 0).sum())}/40', 'every seed')
integer('PAIN-PPO feasible (main text: 39 of 40)', feas(arms['PAIN-PPO'][0]), 39)
cv = np.array([FL[s]['cvar'] for s in SEEDS_MAIN])
num('backbone CVaR median', np.median(cv), -83.23, 2, True)
num('backbone CVaR min', cv.min(), -101.4, 1, True)
num('backbone CVaR max', cv.max(), -19.9, 1, True)
Lf = np.array([FL[s]['b_1'] for s in SEEDS_MAIN])
integer('backbone L speed near 0.94 (>= 0.9)', int((Lf >= 0.9).sum()), 21)
integer('backbone L speed in 0.3-0.8', int(((Lf >= 0.3) & (Lf <= 0.8)).sum()), 16)
integer('backbone L speed near 0.06 (< 0.1)', int((Lf < 0.1).sum()), 3)
Ls = np.array([FZ[s]['snap-only'][str(s)]['b_1'] for s in SEEDS_MAIN])
integer('L speed: backbone and backbone + snapshot selection within 0.05 (seeds)', int((np.abs(Lf - Ls) <= 0.05).sum()), 34)
Ll = np.array([MAIN[s]['no-teach']['b_1'] for s in SEEDS_MAIN])
claim('backbone stored with the main runs matches the frozen backbone in L (within 0.05)', int((np.abs(Lf - Ll) <= 0.05).sum()) == 40,
      f'{int((np.abs(Lf - Ll) <= 0.05).sum())}/40', '40/40 (consistency)')
# anchor and supervised variants
vn = [MAIN[s]['VN@0.25|0'] for s in SEEDS_MAIN]
num('no anchor: dCVaR median', med([dRF(r, s) for r, s in zip(vn, SEEDS_MAIN)]), 47.3, 1, True)
num('no anchor: dMean mean', np.mean([dRF(r, s, 'mean') for r, s in zip(vn, SEEDS_MAIN)]), -0.44, 2, True)
integer('no anchor: feasible', feas(vn), 22)
SUP = {s: jl(R('supervised', f'supervised_{s}.json')) for s in SEEDS_MAIN}
fo = [SUP[s]['C:fema-style|0'] for s in SEEDS_MAIN]
num('failure memory, own loss: dCVaR median', med([dRF(r, s) for r, s in zip(fo, SEEDS_MAIN)]), 12.2, 1, True)
num('failure memory, own loss: dMean mean', np.mean([dRF(r, s, 'mean') for r, s in zip(fo, SEEDS_MAIN)]), -0.10, 2, True)
integer('failure memory, own loss: feasible', feas(fo), 31)
SA = {s: jl(R('supervised', f'same_anchor_{s}.json')) for s in SEEDS_MAIN}
sa = [SA[s]['C:supA16|0'] for s in SEEDS_MAIN]
num('supervised, same anchor: dCVaR median', med([dRF(r, s) for r, s in zip(sa, SEEDS_MAIN)]), 2.6, 1, True)
num('supervised, same anchor: dMean mean', np.mean([dRF(r, s, 'mean') for r, s in zip(sa, SEEDS_MAIN)]), -0.07, 2, True)
integer('supervised, same anchor: feasible', feas(sa), 33)

# =============================================================================================
section('Component controls table (corridor rows)')
# =============================================================================================
for a, pm, pf in (('severity only', 5.3, 29), ('failure memory', 5.9, 29), ('shuffled keys', 1.2, 28),
                  ('supervised regression', 42.4, 13), ('snapshot selection', 0.4, 36), ('PAIN-PPO', 47.4, 39)):
    num(f'{a}: median', np.median(DC[a]), pm, 1, True)
    integer(f'{a}: feasible', feas(arms[a][0]), pf)

# =============================================================================================
section('Noise sweep (seeds 300-319; rho selected on calibration seeds 240-259)')
# =============================================================================================
SIG = ['0', '0.5', '1.5', '3', '5', '8', '12', '20', '35', '60']
RHOS = ['0.05', '0.1', '0.25', '0.5', '1']
CAL = list(range(240, 260))
NZ = list(range(300, 320))


def select(D, keyf, seeds):
    rows = []
    for r in RHOS:
        k = keyf(r)
        dc = [D[s][k]['cvar'] - D[s]['no-teach']['cvar'] for s in seeds]
        rows.append(dict(rho=float(r), median_dcvar=float(np.median(dc)), feasible=int(sum(D[s][k]['ckpt'] == 'feasible' for s in seeds))))
    ok = [x for x in rows if x['feasible'] >= 18]
    if ok:
        return sorted(ok, key=lambda x: (-round(x['median_dcvar'], 2), x['rho']))[0], 'rule', rows
    return sorted(rows, key=lambda x: (-x['feasible'], -round(x['median_dcvar'], 2), x['rho']))[0], 'fallback', rows


CALD = {}
for s in CAL:
    d = jl(R('noise_sweep', f'calibration_low_{s}.json'))
    d.update({k: v for k, v in jl(R('noise_sweep', f'calibration_high_{s}.json')).items() if k not in ('no-teach', 'meta')})
    CALD[s] = d
RSEL = jl(R('noise_sweep', 'rho_selected.json'))['selected']
RS = {}; HOW = {}
for sg in SIG:
    b, how, _ = select(CALD, lambda r: f'V@{r}|{sg}', CAL)
    RS[sg] = b['rho']; HOW[sg] = how
claim('selected rho agrees with the stored selection file', all(RS[sg] == RSEL[sg]['A'] for sg in SIG),
      str([RS[sg] for sg in SIG]), str([RSEL[sg]['A'] for sg in SIG]))
for sg, p in zip(SIG, (0.25, 1, 1, 1, 1, 0.5, 0.5, 0.1, 0.5, 1)):
    num(f'rho by the rule, sigma {sg}', RS[sg], p, 2)
claim('fallback used exactly at sigma 35 and 60', [sg for sg in SIG if HOW[sg] == 'fallback'] == ['35', '60'],
      str([sg for sg in SIG if HOW[sg] == 'fallback']), "['35', '60']")
NZD = {}
for s in NZ:
    d = jl(R('noise_sweep', f'test_{s}.json'))
    d.update({k: v for k, v in jl(R('noise_sweep', f'test_variants_{s}.json')).items() if k not in ('no-teach', 'meta')})
    NZD[s] = d


def dcL(key):
    return np.array([NZD[s][key]['cvar'] - NZD[s]['no-teach']['cvar'] for s in NZ])


def feasN(key):
    return int(sum(NZD[s][key]['ckpt'] == 'feasible' for s in NZ))


P_V = (59.4, 63.2, 61.3, 58.1, 51.3, 28.1, 19.8, 2.6, 5.9, 6.1)
P_F = (19, 20, 20, 20, 20, 19, 18, 16, 16, 14)
P_T = (60.0, 31.3, 15.4, 6.9, 3.4, 2.5, 1.3, 1.2, 1.3, 1.8)
P_Q = (59.4, 56.2, 50.4, 34.6, 24.0, 15.3, 10.6, 6.3, 2.8, 2.3)
med_v = {}; med_t = {}; vt = {}; vq = {}
for i, sg in enumerate(SIG):
    r = f'{RS[sg]:g}'
    kV, kT, kQ = f'V@{r}|{sg}', f'VT@{r}|{sg}', f'V@0.25|{sg}'
    med_v[sg] = med(dcL(kV)); med_t[sg] = med(dcL(kT))
    num(f'PAIN-PPO sigma {sg}', med_v[sg], P_V[i], 1, True)
    integer(f'feasible seeds sigma {sg}', feasN(kV), P_F[i])
    num(f'no tail condition sigma {sg}', med_t[sg], P_T[i], 1, True)
    num(f'rho 0.25 at every level sigma {sg}', med(dcL(kQ)), P_Q[i], 1, True)
    vt[sg] = pr(dcL(kV), dcL(kT))
    if r != '0.25':
        vq[sg] = pr(dcL(kV), dcL(kQ))
num('no tail condition at sigma 0.5 (main text +31)', med_t['0.5'], 31, 0, True)
claim('no tail condition below +7 from sigma 3 on (main text)', max(med_t[sg] for sg in SIG[3:]) < 7,
      f'max {max(med_t[sg] for sg in SIG[3:]):+.1f}', 'below +7 (at most +6.9)')
num('no tail condition: at most from sigma 3', max(med_t[sg] for sg in SIG[3:]), 6.9, 1, True)
ret = min(med_v[sg] / med_v['0'] for sg in ('0.5', '1.5', '3', '5'))
num('PAIN-PPO keeps at least this share of its noise-free gain up to sigma 5 (86%)', 100 * ret, 86, 0)
num('PAIN-PPO retention at sigma 5 (main text 86%)', 100 * med_v['5'] / med_v['0'], 86, 0)
noisy = SIG[1:]
claim('ahead of no-tail arm on 15 to 20 of 20 seeds at every noisy level',
      min(vt[sg]['win'] for sg in noisy) == 15 and max(vt[sg]['win'] for sg in noisy) == 20,
      str([vt[sg]['win'] for sg in noisy]), '15 to 20')
claim('sign-test p <= 0.003 up to sigma 20', max(vt[sg]['p'] for sg in SIG[1:8]) <= 0.003 + 1e-12 or
      float(f"{max(vt[sg]['p'] for sg in SIG[1:8]):.1g}") <= 0.003, f"max p {max(vt[sg]['p'] for sg in SIG[1:8]):.2g}", 'p <= 0.003')
sig('sign-test p at sigma 35', vt['35']['p'], 0.012)
sig('sign-test p at sigma 60', vt['60']['p'], 0.041)
num('rho 0.25 kept: gain at sigma 5', med(dcL('V@0.25|5')), 24.0, 1, True)
integer('calibrated rho ahead of rho 0.25 at sigma 5 (seeds of 20)', vq['5']['win'], 20)
claim('calibrated rho ahead on 19 or 20 of 20 seeds at every level 0.5-12',
      all(vq[sg]['win'] in (19, 20) for sg in ('0.5', '1.5', '3', '5', '8', '12')),
      str([vq[sg]['win'] for sg in ('0.5', '1.5', '3', '5', '8', '12')]), '19 or 20')
num('component controls: no tail condition at sigma 5', med_t['5'], 3.4, 1, True)
num('component controls: PAIN-PPO at sigma 5', med_v['5'], 51.3, 1, True)

# =============================================================================================
section('Rho rule (calibration 240-259, confirmation 260-279)')
# =============================================================================================
RC = {s: jl(R('rho_rule', f'calibration_{s}.json')) for s in CAL}
RF = {s: jl(R('rho_rule', f'confirmation_{s}.json')) for s in range(260, 280)}
b0, how0, rows0 = select(RC, lambda r: f'V@{r}|0', CAL)
num('selected rho (noise-free)', b0['rho'], 0.25, 2)
RSF = jl(R('rho_rule', 'rho_selected.json'))
claim('selection agrees with the stored selection file (noise-free)', RSF['selected'] == b0['rho'] and RSF['how'] == how0,
      f"{b0['rho']:g} by {how0}", f"{RSF['selected']:g} by {RSF['how']}")
NRS = jl(R('rho_rule', 'noisy_rho_selected.json'))
x = np.array([RF[s][V]['cvar'] - RF[s]['no-teach']['cvar'] for s in RF])
num('confirmation dCVaR median', np.median(x), 42.6, 1, True)
integer('confirmation feasible of 20', int(sum(RF[s][V]['ckpt'] == 'feasible' for s in RF)), 18)
m05 = [r for r in rows0 if r['rho'] == 0.05][0]['median_dcvar']; m25 = [r for r in rows0 if r['rho'] == 0.25][0]['median_dcvar']
num('calibration median at rho 0.05', m05, 9.9, 1, True)
num('calibration median at rho 0.25', m25, 50.3, 1, True)
claim('rho 0.05 loses more than half of the gain at 0.25', m05 < 0.5 * m25, f'{m05:+.1f} vs {m25:+.1f}', 'more than half lost')
NC = {s: jl(R('rho_rule', f'noisy_calibration_{s}.json')) for s in CAL}
NF = {s: jl(R('rho_rule', f'noisy_confirmation_{s}.json')) for s in range(260, 280)}
for sg, p in (('1.5', 47.6), ('5', 45.2)):
    b, hw, _ = select(NC, lambda r: f'V@{r}|{sg}', CAL)
    num(f'selected rho at sigma {sg}', b['rho'], 1, 2)
    claim(f'selection agrees with the stored selection file (sigma {sg})', NRS[sg]['A'] == b['rho'] and NRS[sg]['how'] == hw,
          f"{b['rho']:g} by {hw}", f"{NRS[sg]['A']:g} by {NRS[sg]['how']}")
    k = f"V@{b['rho']:g}|{sg}"
    num(f'confirmation dCVaR median at sigma {sg}', med([NF[s][k]['cvar'] - NF[s]['no-teach']['cvar'] for s in NF]), p, 1, True)

# =============================================================================================
section('Offline admission (fixed reference policy)')
# =============================================================================================
AD = jl(R('offline_admission', 'admission_batch.json'))
T = AD['20k']['k2']
LAB = {'L': 'L(avoidable)', 'U': 'U(exogenous)', 'H': 'H(hindsight)'}
for nm, ev, prec, comp in (('severity', 39995, 0.664, dict(L=26539, U=6600, H=6856)),
                           ('no-cross', 15993, 0.788, dict(L=12600, H=3393)),
                           ('full', 12602, 1.000, dict(L=12599, H=3)),
                           ('no-tail', 13064, 1.000, dict(L=13060, H=4)),
                           ('shuffle', 15504, 0.790, dict(L=12242, H=3262))):
    integer(f'rule {nm}: events', T[nm]['n_ev'], ev)
    num(f'rule {nm}: precision', T[nm]['prec'], prec, 3)
    num(f'rule {nm}: base rate', T[nm]['base'], 0.663, 3)
    for c, v in comp.items():
        integer(f'rule {nm}: admitted from {c}', T[nm]['comp'].get(LAB[c], 0), v)
    claim(f'rule {nm}: no other class admitted', set(T[nm]['comp']) <= {LAB[c] for c in comp},
          str(sorted(T[nm]['comp'])), str(sorted(LAB[c] for c in comp)))
integer('rule (iii) loses L tapes relative to rule (ii)', T['no-cross']['comp'][LAB['L']] - T['full']['comp'][LAB['L']], 1)
Bt = AD['batch256']['k2']
integer('batch scale rule (iii) L', Bt['full']['L'], 9363)
integer('batch scale rule (iii) H', Bt['full']['H'], 662)
num('batch scale rule (iii) precision', Bt['full']['precision'], 0.934, 3)
integer('batch scale rule (ii) L', Bt['no-cross']['L'], 9491)
integer('batch scale rule (ii) H', Bt['no-cross']['H'], 2467)
num('batch scale rule (ii) precision', Bt['no-cross']['precision'], 0.794, 3)
CK = jl(R('admission_checks', 'constructive_checks.json'))
integer('property checks: tapes', CK['n_tapes'], 200000)
num('posterior P(L) by severity quintile: min', min(CK['P_L_given_quintile']), 0.6613, 4)
num('posterior P(L) by severity quintile: max', max(CK['P_L_given_quintile']), 0.6735, 4)
num('prior P(L)', CK['prior_P_L'], 0.6669, 4)
claim('U shock at v=0 and v=1 differs by exactly zero', CK['U_max_abs_shock_diff_w0_w1'] == 0.0, str(CK['U_max_abs_shock_diff_w0_w1']), '0')
integer('L direction flips of 3,000', CK['L_pos_neg'][0], 0)
integer('L tapes checked', sum(CK['L_pos_neg']), 3000)
integer('H positive', CK['H_pos_neg'][0], 2358)
integer('H negative', CK['H_pos_neg'][1], 2388)

# =============================================================================================
section('Exogenous-share sweep')
# =============================================================================================
EX = jl(R('offline_admission', 'exo.json'))
precs = [p['k2']['full']['prec'] for p in EX['points']]
recs = [p['k2']['recall_full_over_severity_L'] for p in EX['points']]
claim('cross-tape precision at least 0.999 at every mixture', min(precs) >= 0.999 - 5e-4 and round(min(precs), 3) >= 0.999,
      f'min {min(precs):.4f}', '>= 0.999')
claim('recall just under one half at every mixture', all(0.45 <= r < 0.5 for r in recs), ', '.join(f'{r:.3f}' for r in recs), 'just under 0.5')
sevp = [(p['k2']['severity']['prec'], p['k2']['severity']['base']) for p in EX['points']]
claim('severity admission at chance (precision = base rate within 0.001)', all(abs(a - b) <= 1e-3 for a, b in sevp),
      ', '.join(f'{a:.4f}/{b:.4f}' for a, b in sevp), 'at chance')
num('avoidable share at exo 0.1', EX['points'][0]['pL'], 0.405, 3)
num('avoidable share at exo 0.9', EX['points'][-1]['pL'], 0.045, 3)
EXO = ['0.1', '0.3', '0.5', '0.7', '0.9']; SX = list(range(500, 510))
vfeas = []; supU = []; supF = []; wins = []; uok = []
for x in EXO:
    D = {s: jl(R('exo_sweep', f'exo_{x}_{s}.json')) for s in SX}
    Fz = {s: jl(R('frozen_baselines', f'exo_{x}_{s}.json')) for s in SX}
    v = [D[s]['V'] for s in SX]; fm = [D[s]['fema'] for s in SX]
    dv = np.array([D[s]['V']['cvar'] - D[s]['no-teach']['cvar'] for s in SX])
    dfm = np.array([D[s]['fema']['cvar'] - D[s]['no-teach']['cvar'] for s in SX])
    wins.append(pr(dv, dfm)['win']); vfeas.append(feas(v))
    uok.append(bmed(v, 2) >= med([D[s]['no-teach']['b_2'] for s in SX]) - 0.02)
    sup = [Fz[s]['supervised'][str(s)] for s in SX]
    supU.append(bmed(sup, 2)); supF.append(feas(sup))
claim('PAIN-PPO keeps backbone U speed at every point (within 0.02)', all(uok), str(uok), 'every point')
claim('PAIN-PPO feasible 10/10 up to exo share 0.7', vfeas[:4] == [10, 10, 10, 10], str(vfeas), '10/10 up to 0.7')
claim('PAIN-PPO ahead of failure memory 10 of 10 at every point', wins == [10] * 5, str(wins), '10:0 at every point')
claim('supervised regression slows in U at shares up to 0.5', all(u < 0.8 for u in supU[:3]) and all(u > 0.9 for u in supU[3:]),
      ', '.join(f'{u:.3f}' for u in supU), 'slow U up to 0.5')
integer('supervised regression: most infeasible seeds of ten', 10 - min(supF), 6)

# =============================================================================================
section('Gate sweep (fixed reference policy; 20,000 tapes and batch scale)')
# =============================================================================================
SW = jl(R('gate_sweep', 'sweep_raw.json'))
PS = {(r['scale'], r['name']): r for r in SW['pools']}


def nm_(d=0.2, s=0.0, tail=True, topk=None, ab=False):
    return f"d{d}_s{s}_{'tail' if tail else 'all'}_{'k' + str(topk) if topk else 'every'}{'_abs' if ab else ''}"


REFP = nm_()
REF_L = {sc: PS[(sc, REFP)]['grid']['1|0.0']['L'] for sc in ('20k', 'b256')}
integer('exact single-tape L pool, 20,000 tapes', REF_L['20k'], 12600)
integer('exact single-tape L pool, batch scale', REF_L['b256'], 9491)


def g(sc, name, k, d):
    c = PS[(sc, name)]['grid'][f'{k}|{d}']
    return (c['L'] / c['ev'] if c['ev'] else float('nan')), c['L'] / REF_L[sc], c


pr20 = [g('20k', REFP, k, 0.7)[0] for k in range(1, 7)] + [g('20k', REFP, 3, d)[0] for d in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
rc20 = [g('20k', REFP, k, 0.7)[1] for k in range(1, 7)] + [g('20k', REFP, 3, d)[1] for d in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
num('exact, 20,000 tapes, n_min 1-6 and thresholds 0.5-1.0: precision min', min(pr20), 0.999, 3)
num('exact, 20,000 tapes: precision max', max(pr20), 1.000, 3)
claim('exact, 20,000 tapes: recall 1.000 throughout', all(round(r, 3) == 1.0 for r in rc20), f'{min(rc20):.4f}-{max(rc20):.4f}', '1.000')
amp = [g('20k', nm_(d=0.1), 3, 0.7)[0], g('20k', nm_(d=0.3), 3, 0.7)[0], g('20k', nm_(topk=1), 3, 0.7)[0], g('20k', nm_(topk=3), 3, 0.7)[0]]
claim('probe amplitude 0.1/0.3 and top-1/top-3 steps: precision 1.000', all(round(p, 3) == 1.0 for p in amp),
      ', '.join(f'{p:.4f}' for p in amp), '1.000')
for k, pp, rr in zip(range(1, 7), (0.907, 0.934, 0.965, 0.987, 0.994, 0.998), (1.000, 0.987, 0.974, 0.956, 0.915, 0.860)):
    p_, r_, _ = g('b256', REFP, k, 0.7)
    num(f'batch scale precision n_min {k}', p_, pp, 3)
    num(f'batch scale recall n_min {k}', r_, rr, 3)
num('batch scale precision at threshold 0.5', g('b256', REFP, 3, 0.5)[0], 0.932, 3)
for d in (0.8, 0.9, 1.0):
    num(f'batch scale precision at threshold {d}', g('b256', REFP, 3, d)[0], 0.969, 3)
claim('agreement threshold costs no recall at either scale',
      all(len({round(g(sc, REFP, 3, d)[1], 9) for d in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}) == 1 for sc in ('20k', 'b256')),
      'recall identical across thresholds 0.5-1.0', 'no recall cost')
for s_, p in zip((0.5, 1.0, 1.5, 2.0), (0.896, 0.808, 0.788, 0.879)):
    num(f'20,000 tapes precision at sigma {s_}', g('20k', nm_(s=s_), 3, 0.7)[0], p, 3)
s15 = nm_(s=1.5)
_, _, c = g('20k', s15, 3, 0.7)
integer('sigma 1.5: speed-up U and H admissions', c['U_speed'] + c['H_speed'], 3136)
integer('sigma 1.5: admitted U and H events', c['U'] + c['H'], 3436)
hi = [g('20k', nm_(s=s_), 3, 0.7) for s_ in (3.0, 4.0, 5.0, 8.0)]
claim('from sigma 3 on: precision 1.000', all(round(h[0], 3) == 1.0 for h in hi), ', '.join(f'{h[0]:.4f}' for h in hi), '1.000')
num('from sigma 3 on: recall min', min(h[1] for h in hi), 0.50, 2)
num('from sigma 3 on: recall max', max(h[1] for h in hi), 0.73, 2)
p_, r_, _ = g('20k', s15, 3, 0.9)
num('sigma 1.5 threshold 0.9: precision (20,000)', p_, 0.972, 3); num('sigma 1.5 threshold 0.9: recall (20,000)', r_, 0.766, 3)
p_, r_, _ = g('b256', s15, 3, 0.9)
num('sigma 1.5 threshold 0.9: precision (batch)', p_, 0.872, 3); num('sigma 1.5 threshold 0.9: recall (batch)', r_, 0.853, 3)
num('sigma 1.5 without the tail condition: precision', g('20k', nm_(s=1.5, tail=False), 3, 0.7)[0], 0.157, 3)
for lab, (sc_, nmx, k), (pp, rr) in (('exact, n_min 2', ('20k', REFP, 2), (1.000, 1.000)), ('exact, n_min 2', ('b256', REFP, 2), (0.934, 0.987)),
                                     ('exact, n_min 1', ('20k', REFP, 1), (0.999, 1.000)), ('exact, n_min 1', ('b256', REFP, 1), (0.907, 1.000)),
                                     ('exact, n_min 3', ('20k', REFP, 3), (1.000, 1.000)), ('exact, n_min 3', ('b256', REFP, 3), (0.965, 0.974)),
                                     ('exact, n_min 6', ('20k', REFP, 6), (1.000, 1.000)), ('exact, n_min 6', ('b256', REFP, 6), (0.998, 0.860)),
                                     ('sigma 1.5, n_min 2', ('20k', s15, 2), (0.788, 1.013)), ('sigma 1.5, n_min 2', ('b256', s15, 2), (0.801, 1.041)),
                                     ('sigma 1.5, n_min 6', ('20k', s15, 6), (0.788, 1.013)), ('sigma 1.5, n_min 6', ('b256', s15, 6), (0.998, 0.924))):
    p_, r_, _ = g(sc_, nmx, k, 0.7)
    num(f'table: {lab} [{sc_}] precision', p_, pp, 3)
    num(f'table: {lab} [{sc_}] recall', r_, rr, 3)
# tolerance sweep
TB = jl(R('gate_sweep', 'tolerance_raw.json'))
PT = {}
for r in TB['pools']:
    key = (r['scale'], r['sigma'], 'nm', r['param']) if r['kind'] == 'nm' else (r['scale'], r['sigma'], 'cal', tuple(r['param']))
    PT[key] = r
TREF = {sc: PT[(sc, 0.0, 'nm', 1.5)]['grid']['1|0.0']['L'] for sc in ('20k', 'b256')}


def gt(pool, gk='3|0.7'):
    c = pool['grid'][gk]
    return (c['L'] / c['ev'] if c['ev'] else float('nan')), c['L'] / TREF[pool['scale']], c


def nspread(s_, nm):
    ps = [gt(PT[('20k', s_, 'nm', nm)], f'{k}|0.7')[0] for k in range(1, 7)]
    return max(ps) - min(ps)


SP4 = (0.5, 1.0, 1.5, 2.0)
num('noise: precision spread over n_min 1-6, default tolerance, sigma 0.5-2, at most', max(nspread(s_, 1.5) for s_ in SP4), 0.001, 3)
num('noise: precision spread over n_min 1-6, any tolerance, sigma 1.5, at most', max(nspread(1.5, nm) for nm in TB['nms_main']), 0.004, 3)
worst = max(((nspread(s_, nm), s_, nm) for s_ in SP4 for nm in TB['nms_main']))
num(f'noise: precision spread over n_min 1-6, any tolerance, sigma 0.5-2, at most (worst at sigma {worst[1]}, tolerance x{worst[2]:g})',
    worst[0], 0.004, 3, known=(0.008, 'the printed bound is the sigma 1.5 value (row above); over sigma 0.5-2 the largest spread is this row'))
v = PT[('20k', 1.5, 'nm', 1.5)]['vgrid']['3|0.7']
labU = [float(k.split('|')[2]) for k in v if k.startswith('val|U|') and float(k.split('|')[2]) > 0]
num('true expected gain of the false speed-up admissions', max(labU), 0.199, 3, True)
ok = sum(v.get(f'ok|{c}', 0) for c in 'NLUH')
num('share of admitted events correct by the sign of the true expected gain', ok / v['ev'], 0.958, 3)
for lab, key, (pp, rr), (pb, rb) in (('tolerance 2.7x noise SD', ('nm', 4.0), (0.980, 0.718), (0.962, 0.686)),
                                     ('tolerance 4x noise SD', ('nm', 6.0), (1.000, 0.530), (0.971, 0.475)),
                                     ('tolerance self-calibrated', ('cal', ('add', 2.0)), (0.997, 0.634), (0.968, 0.603))):
    for sc_, (a_, b_) in (('20k', (pp, rr)), ('b256', (pb, rb))):
        pool = PT[(sc_, 1.5, key[0], key[1])]
        p_, r_, _ = gt(pool)
        num(f'table: {lab} [{sc_}] precision', p_, a_, 3)
        num(f'table: {lab} [{sc_}] recall', r_, b_, 3)
# Tolerance in noise SDs = tolerance multiplier / sigma (the default multiplier 1.5 is one SD at sigma 1.5; 4/1.5 is printed as 2.7).
inband = [(s_, nm, gt(PT[('20k', s_, 'nm', nm)])[0]) for s_ in SP4 for nm in TB['nms_main'] if 2.6 <= nm / s_ <= 4.0 + 1e-9]
note('grid points with tolerance 2.7-4 noise SDs (sigma, multiplier, precision)', '; '.join(f'{a:g},{b:g},{c:.3f}' for a, b, c in inband))
GRID_KNOWN = ('the printed range is the lowest non-default tolerance at or above 2.7 SDs at each sigma (next two rows; '
              '4/1.5 = 2.67 SDs counts as 2.7); all grid points also include the default tolerance at sigma 0.5 '
              '(3 SDs, 0.896) and 4 SDs at sigma 1, 1.5 and 2 (1.000)')
num('tolerance 2.7-4 noise SDs, sigma 0.5-2: precision min (all grid points)', min(x[2] for x in inband), 0.980, 3, known=(0.896, GRID_KNOWN))
num('tolerance 2.7-4 noise SDs, sigma 0.5-2: precision max (all grid points)', max(x[2] for x in inband), 0.995, 3, known=(1.000, GRID_KNOWN))
low = [min((x for x in inband if x[0] == s_ and x[1] != 1.5), key=lambda x: x[1])[2] for s_ in SP4]
num('lowest non-default tolerance at or above 2.7 SDs, per sigma: precision min', min(low), 0.980, 3)
num('lowest non-default tolerance at or above 2.7 SDs, per sigma: precision max', max(low), 0.995, 3)
sc2 = [gt(PT[('20k', s_, 'cal', ('add', 2.0))]) for s_ in (0.5, 1.0, 1.5, 2.0)]
num('self-calibrated tolerance, sigma 0.5-2: precision min', min(x[0] for x in sc2), 0.994, 3)
num('self-calibrated tolerance, sigma 0.5-2: precision max', max(x[0] for x in sc2), 1.000, 3)
num('self-calibrated tolerance, sigma 0.5-2: recall min', min(x[1] for x in sc2), 0.54, 2)
num('self-calibrated tolerance, sigma 0.5-2: recall max', max(x[1] for x in sc2), 0.87, 2)
# The same rule (progress floor plus two estimated SDs) with twenty other calibration seeds, 20,000 tapes.
CS = jl(R('gate_sweep', 'tolerance_calseeds.json'))
cs_p, cs_r = [], []
for s_ in (0.5, 1.0, 1.5, 2.0):
    cs = [r['cell'] for r in CS['rows'] if r['sigma'] == s_ and r['rule'] == 'add' and r['c'] == 2.0]
    pr_ = [(c['L'] / c['ev'], c['L'] / TREF['20k']) for c in cs]
    cs_p += [p for p, _ in pr_]; cs_r += [r for _, r in pr_]
    integer(f'self-calibrated tolerance, sigma {s_:g}: calibration seeds with precision >= 0.95 and recall >= 0.5 (of {len(cs)})',
            sum(1 for p, r in pr_ if p >= 0.95 and r >= 0.5), 20)
note('self-calibrated tolerance on the twenty other calibration seeds, sigma 0.5-2',
     f'precision {min(cs_p):.3f}-{max(cs_p):.3f}, recall {min(cs_r):.3f}-{max(cs_r):.3f}')

# =============================================================================================
section('Count-matched selection (screening)')
# =============================================================================================
SS = list(range(600, 620))
EN = ['E1', 'E2', 'E3', 'E4']


def dep(r, b):
    return (r['cvar'] - b['cvar']) if (r['ckpt'] == 'feasible' and (r['mean'] - b['mean']) >= -0.2) else 0.0


SCR = {}
for E in EN:
    D = {s: jl(R('screening', f'screening_{E}_{s}.json')) for s in SS}
    jobs = [k for k in D[SS[0]] if k not in ('no-teach', 'meta')]
    o = {}
    for a in jobs:
        runs = [D[s][a] for s in SS]; fl = [D[s]['no-teach'] for s in SS]
        o[a] = dict(dc=np.array([x['cvar'] - f['cvar'] for x, f in zip(runs, fl)]), dm=np.array([x['mean'] - f['mean'] for x, f in zip(runs, fl)]),
                    dep=np.array([dep(x, f) for x, f in zip(runs, fl)]),
                    feas=int(sum(x['ckpt'] == 'feasible' and x['mean'] - f['mean'] >= -0.2 for x, f in zip(runs, fl))),
                    cum=np.array([sum(h['n_auth'] for h in x['hist']) for x in runs], float))
    SCR[E] = o
TAB = {'E1': {'V': (48.8, 1.45, 20), 'randK': (16.2, 0.26, 18), 'topmaxK': (31.2, 0.98, 19), 'keepall': (49.9, 1.81, 17)},
       'E3': {'V': (32.8, 0.70, 18), 'randK': (16.0, 0.27, 18), 'topmaxK': (17.5, 0.30, 16), 'keepall': (34.7, 0.84, 18)}}
NAMES = {'V': 'PAIN', 'randK': 'random', 'topmaxK': 'strongest evidence', 'keepall': 'keep all'}
for E, t in TAB.items():
    for a, (pc, pm, pf) in t.items():
        num(f'{E} {NAMES[a]}: dCVaR median', np.median(SCR[E][a]['dc']), pc, 1, True)
        num(f'{E} {NAMES[a]}: dMean median', np.median(SCR[E][a]['dm']), pm, 2, True)
        integer(f'{E} {NAMES[a]}: feasible', SCR[E][a]['feas'], pf)
PAIRS = {}
for E in EN:
    for a in ('randK', 'topmaxK'):
        PAIRS[(E, a)] = dict(dep=pr(SCR[E]['V']['dep'], SCR[E][a]['dep']), mean=pr(SCR[E]['V']['dm'], SCR[E][a]['dm']))
for (E, a), (pm, w, l) in {('E1', 'randK'): (27.36, 19, 1), ('E1', 'topmaxK'): (6.17, 18, 2), ('E3', 'randK'): (11.76, 16, 2), ('E3', 'topmaxK'): (4.96, 18, 0)}.items():
    q = PAIRS[(E, a)]['dep']
    num(f'{E} PAIN - {NAMES[a]}, paired median (infeasible = 0)', q['med'], pm, 2, True)
    integer(f'{E} PAIN - {NAMES[a]}: seeds for PAIN', q['win'], w)
    integer(f'{E} PAIN - {NAMES[a]}: seeds against PAIN', q['loss'], l)
num('main text: E3 PAIN', np.median(SCR['E3']['V']['dc']), 33, 0, True)
num('main text: E3 random', np.median(SCR['E3']['randK']['dc']), 16, 0, True)
num('main text: E3 strongest evidence', np.median(SCR['E3']['topmaxK']['dc']), 18, 0, True)
num('E1 gap to random (paired)', PAIRS[('E1', 'randK')]['dep']['med'], 27.4, 1, True)
num('E1 gap to strongest (paired)', PAIRS[('E1', 'topmaxK')]['dep']['med'], 6.2, 1, True)
claim('E3: mean significantly higher than strongest-evidence rule only', PAIRS[('E3', 'topmaxK')]['mean']['p'] < 0.05 <= PAIRS[('E3', 'randK')]['mean']['p'],
      f"p {PAIRS[('E3', 'topmaxK')]['mean']['p']:.2g} vs {PAIRS[('E3', 'randK')]['mean']['p']:.2g}", 'significant vs strongest')
claim('E1: mean significantly higher only against the random rule', PAIRS[('E1', 'randK')]['mean']['p'] < 0.05 <= PAIRS[('E1', 'topmaxK')]['mean']['p'],
      f"p {PAIRS[('E1', 'randK')]['mean']['p']:.2g} vs {PAIRS[('E1', 'topmaxK')]['mean']['p']:.2g}", 'significant vs random only')
ratios = [med(SCR[E][a]['cum'] / np.maximum(SCR[E]['V']['cum'], 1)) for E in EN for a in ('randK', 'topmaxK')]
num('matched rules accumulate entries relative to PAIN: min', min(ratios), 1.01, 2)
num('matched rules accumulate entries relative to PAIN: max', max(ratios), 1.16, 2)
for E, (pp, pl, ph, cc, cl, ch) in (('E3', (10.5, 5.2, 15.1, 0.4, None, None)), ('E1', (8.5, 2.4, 16.5, 13.0, 3.4, 24.8))):
    Vv = {a: SCR[E][a]['dep'] for a in ('V', 'thin', 'dense', 'randK')}
    Pe = 0.5 * ((Vv['V'] - Vv['dense']) + (Vv['thin'] - Vv['randK']))
    Ce = 0.5 * ((Vv['V'] - Vv['thin']) + (Vv['dense'] - Vv['randK']))
    G = Vv['V'] - Vv['randK']
    ciP = boot_ci(Pe); ciC = boot_ci(Ce)
    num(f'{E} 2x2: which keys (median)', np.median(Pe), pp, 1, True)
    num(f'{E} 2x2: which keys CI low', ciP[0], pl, 1, True)
    num(f'{E} 2x2: which keys CI high', ciP[1], ph, 1, True)
    num(f'{E} 2x2: how many (median)', np.median(Ce), cc, 1, True)
    if cl is not None:
        num(f'{E} 2x2: how many CI low', ciC[0], cl, 1, True)
        num(f'{E} 2x2: how many CI high', ciC[1], ch, 1, True)
    if E == 'E3':
        share = float(np.mean(Pe) / np.mean(G))
        num('E3 2x2: share of the gap from entry choice (about nine tenths / 90%)', share, 0.9, 1)
OFF = {E: jl(R('offline_admission', f'screening_{E}.json'))['rules']['k2'] for E in EN}
for E, (pp, po) in zip(EN, ((0.762, 0.749), (0.867, 0.780), (0.816, 0.674), (0.869, 0.726))):
    num(f'{E} offline hold-out reproduction: PAIN', OFF[E]['pain']['ho_rep'], pp, 3)
    num(f'{E} offline hold-out reproduction: best matched rule', max(OFF[E]['rand-K']['ho_rep'], OFF[E]['topmax-K']['ho_rep']), po, 3)
claim('PAIN reproduces more often than random and strongest in all four settings',
      all(OFF[E]['pain']['ho_rep'] > max(OFF[E]['rand-K']['ho_rep'], OFF[E]['topmax-K']['ho_rep']) for E in EN), 'all four', 'all four')
note('E1 offline: top-sum rule (not in the paper)', f"{OFF['E1']['topsum-K']['ho_rep']:.3f} vs PAIN {OFF['E1']['pain']['ho_rep']:.3f}")

# =============================================================================================
section('Paired against independent verification')
# =============================================================================================
SP = list(range(700, 720))
PAI = {a: {s: jl(R('pairing', f'pairing_{a}_{s}.json')) for s in SP} for a in ('V', 'indep1', 'indep1024', 'indep4096')}
flP = {s: PAI['V'][s]['no-teach'] for s in SP}
claim('backbone identical across the four files of each seed',
      all(PAI[a][s]['no-teach']['cvar'] == flP[s]['cvar'] for a in PAI for s in SP), 'identical', '(consistency)')
dP = {a: np.array([PAI[a][s][a]['cvar'] - flP[s]['cvar'] for s in SP]) for a in PAI}
num('pairing: dCVaR median', np.median(dP['V']), 32.6, 1, True)
num('n = 1: dCVaR median', np.median(dP['indep1']), 1.9, 1, True)
integer('n = 1: pairing ahead (seeds of 20)', pr(dP['V'], dP['indep1'])['win'], 20)


def demoted(a):
    return float(np.mean([h['n_demoted'] / max(1, h['n_keys']) for s in SP for h in PAI[a][s][a]['hist']]))


num('n = 1: share of keys demoted (%)', 100 * demoted('indep1'), 57, 0)
num('pairing: share of keys demoted (%)', 100 * demoted('V'), 12, 0)
num('n = 1024: dCVaR median', np.median(dP['indep1024']), 28.0, 1, True)
q = pr(dP['V'], dP['indep1024'])
num('n = 1024: pairing ahead by (median)', q['med'], 0.87, 2, True)
num('n = 1024: CI low', q['ci'][0], 0.06, 2, True)
num('n = 1024: CI high', q['ci'][1], 2.28, 2, True)
integer('n = 1024: pairing ahead (seeds of 20)', q['win'], 15)
sig('n = 1024: sign-test p', q['p'], 0.041)
num('n = 4096: dCVaR median', np.median(dP['indep4096']), 35.1, 1, True)
q = pr(dP['indep4096'], dP['V'])
num('n = 4096: ahead of pairing by (median)', q['med'], 1.22, 2)
num('n = 4096: CI low', -pr(dP['V'], dP['indep4096'])['ci'][1], 0.96, 2)
num('n = 4096: CI high', -pr(dP['V'], dP['indep4096'])['ci'][0], 2.31, 2)
integer('n = 4096: ahead of pairing (seeds of 20)', q['win'], 18)
OV = jl(R('pairing', 'offline_variance.json'))
num('variance of independent over paired estimate (about 850x)', round(OV['K23']['all']['n1']['var_ratio'], -1), 850, 0)

# =============================================================================================
section('Sensitivity (configuration tiers, agreement threshold, one at a time)')
# =============================================================================================
S20 = list(range(200, 220))
AL = {s: jl(R('alpha', f'alpha_{s}.json')) for s in S20}
F7 = ('cvar', 'mean', 'b_0', 'b_1', 'b_2', 'b_3', 'val_mean')


def same(r, f):
    return (all(r[k] == f[k] for k in F7) and r['ckpt'] == f['ckpt'] and len(r['hist']) == len(f['hist'])
            and all(a['IS'] == b['IS'] and a['teach_w'] == b['teach_w'] for a, b in zip(r['hist'], f['hist'])))


nb = sum(same(AL[s]['VA@0.25@100|0'], AL[s][V]) and same(AL[s]['VA@0.25@10000|0'], AL[s][V]) for s in S20)
integer('alpha 100 to 10,000: seeds bit-identical of 20', nb, 19)
AG = {s: jl(R('agreement', f'agreement_{s}.json')) for s in SEEDS_MAIN}
ag = {}
for a in ('VA@0.25:0.4|0', 'VA@0.25:1.0|0'):
    runs = [AG[s][a] for s in SEEDS_MAIN]
    q = pr([r['cvar'] for r in runs], [MAIN[s][V]['cvar'] for s in SEEDS_MAIN])
    ag[a] = q
    integer(f'agreement threshold {a.split(":")[1].split("|")[0]}: feasible of 40', feas(runs), 39)
num('agreement threshold 0.4: tail change (median paired)', ag['VA@0.25:0.4|0']['med'], -0.08, 2, True)
claim('largest tail change is at threshold 0.4', abs(ag['VA@0.25:0.4|0']['med']) >= abs(ag['VA@0.25:1.0|0']['med']),
      f"{ag['VA@0.25:0.4|0']['med']:+.3f} vs {ag['VA@0.25:1.0|0']['med']:+.3f}", 'largest at 0.4')
num('default median gain over the backbone (A_min and OAT text)', np.median(DC['PAIN-PPO']), 47.4, 1)
OAT = {s: jl(R('oat', f'oat_{s}.json')) for s in SEEDS_MAIN}
integer('OAT default feasible', feas([OAT[s]['REF'] for s in SEEDS_MAIN]), 39)
rows = (('ETA:0.3', 'eta 0.3', -0.17, -0.34, -0.04, 12, 28, 0.017, None),
        ('ETA:0.7', 'eta 0.7', -0.01, -0.16, 0.12, 20, 20, 1.0, (-0.0048, 'printed -0.01; the median -0.0048 rounds to +0.00')),
        ('ETA:0.9', 'eta 0.9', 0.02, -0.13, 0.09, 22, 18, 0.64, None),
        ('NS:1', 's 1', -0.07, -0.28, -0.01, 13, 27, 0.038, None),
        ('NS:4', 's 4', 0.05, -0.04, 0.15, 23, 17, 0.43, None),
        ('SAT1', 'equal weights', -0.13, -0.26, -0.05, 8, 32, 1.8e-4, None))
oat_meds = []
for key, lab, pm, lo, hi, w, l, p, known in rows:
    runs = [OAT[s][key] for s in SEEDS_MAIN]; ref = [OAT[s]['REF'] for s in SEEDS_MAIN]
    q = pr([r['cvar'] for r in runs], [r['cvar'] for r in ref])
    oat_meds.append(q['med'])
    num(f'OAT {lab}: paired median', q['med'], pm, 2, True, known=known)
    num(f'OAT {lab}: CI low', q['ci'][0], lo, 2, True)
    num(f'OAT {lab}: CI high', q['ci'][1], hi, 2, True)
    integer(f'OAT {lab}: wins', q['win'], w)
    integer(f'OAT {lab}: losses', q['loss'], l)
    sig(f'OAT {lab}: p', q['p'], p)
    integer(f'OAT {lab}: feasible', feas(runs), 39)
claim('OAT: median paired tail change stays within 0.17', max(abs(m) for m in oat_meds) <= 0.17 + 5e-3,
      f'max |median| {max(abs(m) for m in oat_meds):.3f}', 'within 0.17')

# =============================================================================================
section('Cost-to-budget ratio (corridor rows)')
# =============================================================================================


def corridor_setting(files, key):
    steps = []; rounds = []
    for f in files:
        d = jl(f)
        if key not in d:
            continue
        prev = 1.0
        for u, h in enumerate(d[key]['hist']):
            st = h['tel'].get('steps', [])
            for j, s in enumerate(st):
                steps.append((u, j, prev, s))
            rounds.append((u, len(st)))
            prev = h['teach_w']
    nU = max(r[0] for r in rounds) + 1; n_ep = max(r[1] for r in rounds)
    U = np.array([x[0] for x in steps]); gA = np.array([x[3]['gA'] for x in steps]); gP = np.array([x[3]['gP'] for x in steps])
    cos = np.array([x[3]['cos'] for x in steps]); bind = np.array([x[3]['bind'] for x in steps], bool)
    share = np.array([x[3]['share'] for x in steps]); RU = np.array([r[0] for r in rounds]); RN = np.array([r[1] for r in rounds])
    out = []
    for a_, b_ in ((0, nU // 3), (nU // 3, 2 * nU // 3), (2 * nU // 3, nU)):
        m = (U >= a_) & (U < b_)
        ncall = int(m.sum()) + int(((RU >= a_) & (RU < b_) & (RN == 0)).sum()) * n_ep
        arm = m & (gP > 0)
        w = gA[arm] * gP[arm]
        out.append(dict(B=float(bind[arm].sum() / arm.sum()), S=float(share[m].sum() / ncall), p=float(-(cos[arm] * w).sum() / w.sum())))
    return out


ex = corridor_setting([R('main', f'main_{s}.json') for s in SEEDS_MAIN], V)
nzf = [R('noise_sweep', f'test_{s}.json') for s in NZ]
nzr = [t for sg in ('0.5', '1.5', '3', '5') for t in corridor_setting(nzf, f'V@1|{sg}')]
for lab, rr, (b0_, b1_, s0_, s1_, p0_, p1_, pdig) in (('exact verifier', ex, (0.97, 1.00, 0.23, 0.25, -0.011, 0.004, 3)),
                                                    ('noisy verifier', nzr, (0.98, 1.00, 0.95, 1.00, -0.10, 0.014, None))):
    num(f'{lab}: cap binds min', min(x['B'] for x in rr), b0_, 2)
    num(f'{lab}: cap binds max', max(x['B'] for x in rr), b1_, 2)
    num(f'{lab}: teaching share min', min(x['S'] for x in rr), s0_, 2)
    num(f'{lab}: teaching share max', max(x['S'] for x in rr), s1_, 2)
    if pdig:
        num(f'{lab}: measured rho* min', min(x['p'] for x in rr), p0_, 3, True)
        num(f'{lab}: measured rho* max', max(x['p'] for x in rr), p1_, 3, True)
    else:
        num(f'{lab}: measured rho* min', min(x['p'] for x in rr), p0_, 2, True)
        num(f'{lab}: measured rho* max', max(x['p'] for x in rr), p1_, 3, True)
# per-update ratio distribution of the exact-verifier corridor
rr = []
for s in SEEDS_MAIN:
    for h in MAIN[s][V]['hist']:
        arm = [x for x in h['tel']['steps'] if x['gP'] > 0]
        if arm:
            w = np.array([x['gA'] * x['gP'] for x in arm]); c = np.array([x['cos'] for x in arm])
            rr.append(float(-(c * w).sum() / w.sum()))
num('per-update ratio: lower quartile', np.percentile(rr, 25), -0.18, 2, True)
num('per-update ratio: upper quartile', np.percentile(rr, 75), 0.17, 2, True)
num('per-update ratio: 90th percentile', np.percentile(rr, 90), 0.36, 2)

# =============================================================================================
section('Local predictions: corridor direction check')
# =============================================================================================
grp = {'gt': ([], []), 'lt': ([], [])}
for s in SEEDS_MAIN:
    prev = 1.0
    for h in MAIN[s][V]['hist']:
        st = h['tel'].get('steps', [])
        w = prev
        for j, x in enumerate(st):
            if j + 1 < len(st) and x['bind']:
                dlt = st[j + 1]['L_P'] - x['L_P']; rel = dlt / x['L_P'] if x['L_P'] > 0 else np.nan
                gk = 'gt' if x['cos'] > -w * 0.25 else 'lt'
                grp[gk][0].append(dlt); grp[gk][1].append(rel)
        prev = h['teach_w']
d_gt = np.array(grp['gt'][0]); d_lt = np.array(grp['lt'][0])
integer('predicted-decrease group: steps', len(d_gt), 4826)
integer('predicted-increase group: steps', len(d_lt), 2255)
num('loss decreases in predicted-decrease group (%)', 100 * (d_gt < 0).mean(), 63.6, 1)
num('loss increases in predicted-increase group (%)', 100 * (d_lt > 0).mean(), 68.3, 1)
num('median relative change, predicted decrease (%)', 100 * np.nanmedian(grp['gt'][1]), -5.4, 1, True)
num('median relative change, predicted increase (%)', 100 * np.nanmedian(grp['lt'][1]), 6.6, 1, True)

# =============================================================================================
section('Retention fork (cap kept at 0.25 or set to zero after update 60)')
# =============================================================================================
GT = jl(R('retention_fork', 'design.json'))
arms_rf = GT['arms']; seeds_rf = GT['seeds']
F = {}
for s in seeds_rf:
    K = jl(R('retention_fork', f'K_{s}.json'))['compliance']
    d = np.array(K['d'], float)
    if len(d) == 0:
        continue
    cB = d * np.array(K['mu_piB']); I = float(np.mean(d * np.array(K['mu_uf']) - cB))
    if I <= 0:
        continue
    F[s] = {}
    for a in arms_rf:
        c = jl(R('retention_fork', f'{a}_{s}.json'))['compliance']
        F[s][a] = float(np.mean(d * np.array(c['mu_uend']) - cB)) / I
valid = sorted(F)
integer('seeds with a positive movement', len(valid), 39)
rel = {a: {s: F[s][a] < 0.5 for s in valid} for a in arms_rf}
integer('relapse without the budget (cap 0)', sum(rel['F0'].values()), 11)
integer('relapse with the budget (cap 0.25)', sum(rel['K'].values()), 2)
b = sum(1 for s in valid if rel['F0'][s] and not rel['K'][s]); c_ = sum(1 for s in valid if rel['K'][s] and not rel['F0'][s])
sig('paired exact test p', sign_p(b, c_), 0.004, 1)
num('median share retained without the budget', med([F[s]['F0'] for s in valid]), 0.65, 2)
num('median share retained with the budget', med([F[s]['K'] for s in valid]), 1.15, 2)

# =============================================================================================
section('Verification cost')
# =============================================================================================
npr = [h['n_probe'] for s in SEEDS_MAIN for h in MAIN[s][V]['hist']]
num('closed-form evaluations per update (median)', np.median(npr), 905, 0)
_emit('training time relative to plain PPO', 'see recompute/timing.py', '1.4x', 'KNOWN: timing is measured by the timing script, not from results/')

# =============================================================================================
# summary
# =============================================================================================
print('\n== Summary ==')
cnt = OrderedDict()
for r in ROWS:
    k = r[4].split(':')[0]
    cnt[k] = cnt.get(k, 0) + 1
for k, v in cnt.items():
    print(f'{k}: {v}')
bad = [r for r in ROWS if r[4] == 'MISMATCH']
if bad:
    print('\nMISMATCH rows:')
    for r in bad:
        print(' | '.join(r))
kn = [r for r in ROWS if r[4].startswith('KNOWN')]
if kn:
    print('\nKNOWN rows:')
    for r in kn:
        print(' | '.join(r))
