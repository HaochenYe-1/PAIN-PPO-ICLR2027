"""Recompute the Guarded Maze numbers reported in the paper from the per-run files in results/.

    python recompute/recompute_all.py [RESULTS_DIR]

Only numpy and the standard library are used. Definitions:
  converged at row t   mean CVaR_5% of the five training batches ending at row t is at least -10
                       (row 99 = 1M environment steps, row 149 = 1.5M, row 199 = 2M)
  strict               each of the last five batches is at least -10
  1.5M interactions    PAIN-PPO at row 99 (1M environment steps plus about 0.48M replay steps) against Return Capping
                       at row 149; the exact-budget reading (last row with steps + replay steps <= 1.5M) is printed too
  tests                Fisher exact two-sided on converged counts; exact two-sided sign test on discordant pairs
                       (McNemar) and on paired differences; bootstrap 95% intervals with 10,000 resamples, seed 0
  fork                 sample = seeds whose parent PAIN-PPO run is converged at row 99; relapse = not converged at
                       row 199 of the continuation
"""
import csv
import json
import os
import statistics as st
import sys
from math import comb, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results')
NB = 10000
BLOCKS = {'100-139': list(range(100, 140)), '220-259': list(range(220, 260)), '260-299': list(range(260, 300))}
FORK_BLOCKS = ('100-139', '260-299')
ALL120 = [s for S in BLOCKS.values() for s in S]
COMP = list(range(0, 20))


def fisher(a, b, c, d):
    n1, n2, m = a + b, c + d, a + c; N = n1 + n2
    pr = lambda x: comb(n1, x) * comb(n2, m - x) / comb(N, m); p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, m - n2), min(n1, m) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def sign(x, y):
    n = x + y; k = min(x, y)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def boot_mean(v):
    v = np.asarray(v, float); rs = np.random.RandomState(0)
    m = v[rs.randint(0, len(v), size=(NB, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_median(v):
    v = np.asarray(v, float); rs = np.random.RandomState(0)
    m = np.median(v[rs.randint(0, len(v), size=(NB, len(v)))], 1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


_cache = {}


def load(rel):
    p = os.path.join(R, rel)
    if p in _cache: return _cache[p]
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 200, (rel, len(rows))
    d = dict(cvar=[float(r['cvar0.05']) for r in rows], mean=[float(r['mean']) for r in rows],
             steps=[int(r['steps']) for r in rows], cf=[int(float(r.get('cf_steps', 0) or 0)) for r in rows])
    _cache[p] = d
    return d


def hooks(rel):
    H = [json.loads(l) for l in open(os.path.join(R, rel))]
    if H and 'n_crn' not in H[0]:
        sys.exit(f'{rel}: telemetry with the key names of src/retention_hooks.py; this script reads the published key '
                 f'names (README, "Correspondence with the keys written by src/retention_hooks.py")')
    return H


ok5 = lambda c, t: sum(c[t - 4:t + 1]) / 5 >= -10
l5 = lambda v: sum(v[-5:]) / 5
strict = lambda c: all(x >= -10 for x in c[-5:])
PAIN = lambda s: load(f'main/painppo_s{s}.csv')
RC = lambda s: load(f'main/rc_s{s}.csv')


def first_stay(c):
    return next((i for i in range(len(c)) if all(x >= -10 for x in c[i:])), None)


def conv_at_budget(d, budget=1_500_000):
    tot = [a + b for a, b in zip(d['steps'], d['cf'])]
    t = max((i for i, x in enumerate(tot) if x <= budget), default=None)
    return t is not None and t >= 4 and ok5(d['cvar'], t)


def g(x, n=2):
    return f'{x:.{n}g}' if isinstance(x, float) else str(x)


def head(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


# ------------------------------------------------------------------------------------------------ main table
head('Table maze-blocks (and Section 5, Figure arenas d): seeds meeting the criterion, out of 40 per block')
print(f"{'seeds':<9}| {'1M: RC PAIN p':<26}| {'1.5M: RC PAIN p':<26}| {'2M: RC PAIN p':<26}| strict RC PAIN | 1.5M exact budget: PAIN p")
tot = dict(n=0, rc1=0, p1=0, rc15=0, p15=0, rc2=0, p2=0, src=0, sp=0, ex=0)
for b, S in list(BLOCKS.items()) + [('All 120', ALL120)]:
    n = len(S)
    c = dict(rc1=sum(ok5(RC(s)['cvar'], 99) for s in S), p1=sum(ok5(PAIN(s)['cvar'], 99) for s in S),
             rc15=sum(ok5(RC(s)['cvar'], 149) for s in S), p15=sum(ok5(PAIN(s)['cvar'], 99) for s in S),
             rc2=sum(ok5(RC(s)['cvar'], 199) for s in S), p2=sum(ok5(PAIN(s)['cvar'], 199) for s in S),
             src=sum(strict(RC(s)['cvar']) for s in S), sp=sum(strict(PAIN(s)['cvar']) for s in S),
             ex=sum(conv_at_budget(PAIN(s)) for s in S))
    f = lambda a, r: fisher(a, n - a, r, n - r)
    print(f"{b:<9}| {c['rc1']:>3} {c['p1']:>3} p={f(c['p1'], c['rc1']):<15.2g}| {c['rc15']:>3} {c['p15']:>3} p={f(c['p15'], c['rc15']):<15.2g}"
          f"| {c['rc2']:>3} {c['p2']:>3} p={f(c['p2'], c['rc2']):<15.2g}| {c['src']:>3} {c['sp']:>3}       | {c['ex']:>3} p={f(c['ex'], c['rc15']):.2g}")

# ------------------------------------------------------------------------------------------------ replays and cost
head('Replay cost (Section 5, Appendix maze text, Table verification-cost)')
cf_final = [PAIN(s)['cf'][-1] for s in ALL120]
print(f'replay steps per run, median over 120 seeds: {st.median(cf_final):,.1f} '
      f'(share of the 2M training steps {st.median(cf_final) / 2e6:.2f})')
nrep, per_update = [], []
for s in ALL120:
    H = hooks(f'telemetry/painppo_s{s}.jsonl')
    nrep.append(H[-1]['n_crn'] / len(H))
    n = [h['n_crn'] for h in H]                          # the counter is cumulative
    per_update += [n[0]] + [b - a for a, b in zip(n, n[1:])]
print(f'paired replays per update (from the telemetry replay counter), median over seeds: {st.median(nrep):.1f}')
print(f'paired replays per update, median over all {len(per_update):,} updates of the 120 seeds: {st.median(per_update):.1f} '
      f'(mean {np.mean(per_update):.1f})')
rows = []
for b, S in BLOCKS.items():
    for s in S:
        r, p = RC(s), PAIN(s)
        if not (ok5(r['cvar'], 199) and ok5(p['cvar'], 199)): continue
        ir, ip = first_stay(r['cvar']), first_stay(p['cvar'])
        if ir is None or ip is None: continue
        rows.append((p['steps'][ip], r['steps'][ir]))
earlier = sum(a < c for a, c in rows); later = sum(a > c for a, c in rows)
print(f'seeds converged under both arms: {len(rows)}; environment steps to the first batch from which CVaR stays >= -10, '
      f'median PAIN-PPO {st.median(a for a, _ in rows):,.0f} vs Return Capping {st.median(c for _, c in rows):,.0f}; '
      f'PAIN earlier on {earlier}, later on {later}, sign test p={sign(earlier, later):.2f}')

# ------------------------------------------------------------------------------------------------ retention fork
head('Table maze-retention, Section 5, Figure arenas e: relapse after the fork (sample = parent converged at row 99)')
SAMPLE = {b: [s for s in BLOCKS[b] if ok5(PAIN(s)['cvar'], 99)] for b in FORK_BLOCKS}
rel = lambda f, s: not ok5(load(f'fork/{f}_s{s}.csv')['cvar'], 199)
allS = [s for b in FORK_BLOCKS for s in SAMPLE[b]]
rc_kept = rc_n = 0
for b in FORK_BLOCKS:
    S = SAMPLE[b]
    rcp = [s for s in BLOCKS[b] if ok5(load(f'fork/rc_fork_s{s}.csv')['cvar'], 99)]
    rr = sum(rel('rc_fork', s) for s in rcp); rc_kept += len(rcp) - rr; rc_n += len(rcp)
    print(f"seeds {b}: Return Capping parent, plain PPO {rr}/{len(rcp)} | Pain off {sum(rel('painoff', s) for s in S)}/{len(S)} | "
          f"Pain kept {sum(rel('painkept', s) for s in S)}/{len(S)} | entries frozen {sum(rel('frozen', s) for s in S)}/{len(S)}")
    x = sum(rel('painoff', s) and not rel('painkept', s) for s in S); y = sum(rel('painkept', s) and not rel('painoff', s) for s in S)
    print(f'   kept vs off, McNemar (only off relapses : only kept relapses) {x}:{y}, p={sign(x, y):.2g}')
n = len(allS)
kF = sum(not rel('painoff', s) for s in allS); kK = sum(not rel('painkept', s) for s in allS); kZ = sum(not rel('frozen', s) for s in allS)
print(f'both blocks: relapse off {n - kF}/{n}, kept {n - kK}/{n}, frozen {n - kZ}/{n}; '
      f'keep the route: Return Capping {rc_kept}/{rc_n}, off {kF}/{n}, kept {kK}/{n}, frozen {kZ}/{n}')
dk = [int(not rel('painkept', s)) - int(not rel('painoff', s)) for s in allS]
lo, hi = boot_mean(dk)
print(f'share of seeds keeping the route, kept minus off: {np.mean(dk):+.2f} [{lo:+.2f}, {hi:+.2f}]')
x = sum(rel('frozen', s) and not rel('painkept', s) for s in allS); y = sum(rel('painkept', s) and not rel('frozen', s) for s in allS)
print(f'frozen vs kept, McNemar (only frozen relapses : only kept relapses) {x}:{y}, p={sign(x, y):.2g}')

# p* of the verified actions taught before the fork (authorized set of update 99, median over its rows, per seed)
def pstar_traj(arm):
    P = {s: json.load(open(os.path.join(R, f'fork/pstar/{arm}_s{s}.json'))) for s in allS}
    P = {s: j for s, j in P.items() if j.get('rows', 0)}
    return {u: float(np.median([P[s][f'u{u}']['median'] for s in P if f'u{u}' in P[s]])) for u in range(100, 200)}, len(P)
tk, nk = pstar_traj('painkept'); tf, nf = pstar_traj('painoff'); tz, nz = pstar_traj('frozen')
print(f'median p* over seeds ({nk} seeds with a non-empty set): kept, minimum over updates 100-199 {min(tk.values()):.4f}; '
      f'off, update 199 {tf[199]:.3f}; frozen, minimum over updates 100-199 {min(tz.values()):.4f}')
live = {u: [] for u in (100, 199)}
for s in allS:
    for h in hooks(f'fork/hooks/painkept_s{s}.jsonl'):
        if h['u'] in live: live[h['u']].append(h['aux_live_rows'])
print(f'live memory of the kept arm, median stored states: update 100 {st.median(live[100])}, update 199 {st.median(live[199])}')

head('Fork on the confirmation block 220-259 (Appendix maze-retention)')
S = [s for s in BLOCKS['220-259'] if ok5(PAIN(s)['cvar'], 99)]
rc_ = lambda f, s: not ok5(load(f'fork_confirm/{f}_s{s}.csv')['cvar'], 199)
x = sum(rc_('painoff', s) and not rc_('painkept', s) for s in S); y = sum(rc_('painkept', s) and not rc_('painoff', s) for s in S)
print(f"converged parents {len(S)}; relapse off {sum(rc_('painoff', s) for s in S)}, kept {sum(rc_('painkept', s) for s in S)}; "
      f'McNemar {x}:{y}, p={sign(x, y):.2g}')

# ------------------------------------------------------------------------------------------------ components
head('Table ablation-map and Table config-tiers: component controls on seeds 0-19 (converged at 2M, of 20)')
conv = lambda pre: sum(ok5(load(f'{pre}_s{s}.csv')['cvar'], 199) for s in COMP)
for name, pre in (('n_min = 1', 'components/nmin1'), ('n_min = 2 (default)', 'components/default'), ('n_min = 3', 'components/nmin3'),
                  ('n_min = 4', 'components/nmin4'), ('no tail condition (q_tail 1.0)', 'components/no_tail'),
                  ('epsilon_noise = 1.5', 'components/eps1.5'), ('epsilon_noise = 3', 'components/eps3'),
                  ('Return Capping', 'components/rc')):
    print(f'{name:<32} {conv(pre)}/20')

head('Table config-tiers and Appendix text: agreement threshold (purity), 120 seeds, paired against the default (purity 0.6)')
base = [l5(PAIN(s)['cvar']) for s in ALL120]
print(f'default purity 0.6: {sum(ok5(PAIN(s)["cvar"], 199) for s in ALL120)}/120')
for p in ('0.5', '0.7', '0.4'):
    D = [load(f'purity/purity{p}_s{s}.csv') for s in ALL120]
    dif = [l5(d['cvar']) - b for d, b in zip(D, base)]
    lo, hi = boot_median(dif)
    print(f'purity {p}: {sum(ok5(d["cvar"], 199) for d in D)}/120 converge; paired tail change (last-5 CVaR, variant minus default) '
          f'median {np.median(dif):+.3f} [{lo:+.3f}, {hi:+.3f}]')

# ------------------------------------------------------------------------------------------------ rho_P
head('rho_P calibration (Appendix maze-retention text, Table crossarena), calibration seeds 320-339')
CAL = list(range(320, 340)); cand = []
for r in ('0.05', '0.1', '0.25', '0.5', '1'):
    t = [l5(load(f'rho_calibration/rho{r}_s{s}.csv')['cvar']) for s in CAL]
    cand.append(dict(rho=float(r), feasible=sum(x >= -10 for x in t), med=float(np.median(t))))
    print(f'rho_P {r:<5} converged {cand[-1]["feasible"]}/20, median last-5 CVaR {cand[-1]["med"]:.3f}')
ok = [c for c in cand if c['feasible'] >= 18]
best = sorted(ok, key=lambda c: (-round(c['med'], 2), c['rho']))[0]
print(f"rule (feasible = at least 18/20; largest median tail, ties to the smaller rho_P): feasible {[c['rho'] for c in ok]}, selected rho_P = {best['rho']:g}")
CF = list(range(340, 360))
print(f"confirmation seeds 340-359: PAIN-PPO rho_P = 1 {sum(ok5(load(f'rho_calibration/confirm_rho1_s{s}.csv')['cvar'], 199) for s in CF)}/20, "
      f"Return Capping {sum(ok5(load(f'rho_calibration/confirm_rc_s{s}.csv')['cvar'], 199) for s in CF)}/20")

# ------------------------------------------------------------------------------------------------ cost-to-budget telemetry
head('Table cost-budget, Table theory-checks: telemetry of the main arm (120 seeds, thirds of the 200 updates)')
pr = []
for s in ALL120:
    for h in hooks(f'telemetry/painppo_s{s}.jsonl'):
        assert h['veto_fire'] == 0
        pr.append(h)
calls = np.array([h['veto_calls'] for h in pr], float)          # calls of the capped correction (minibatches with a teaching set)
nz = np.array([h['e17_nz_calls'] for h in pr], float)            # calls with g_P != 0 (some taught action below eta)
bind = np.array([h['teach_cap_bind'] for h in pr], float)        # calls on which the cap binds
ksum = np.array([h['teach_over_gA_mean'] for h in pr], float) * calls   # summed ||g_corr|| / ||g_A||
cosm = np.array([np.nan if h['e20_cos_mean'] is None else h['e20_cos_mean'] for h in pr], float)   # None: no call with g_P != 0
U = np.array([h['u'] for h in pr])
nU = int(U.max()) + 1
for i, (a, b) in enumerate([(0, nU // 3), (nU // 3, 2 * nU // 3), (2 * nU // 3, nU)]):
    m = (U >= a) & (U < b); cm = m & (nz > 0)
    print(f'third {i + 1} (updates {a}-{b - 1}): cap binds on {bind[m].sum() / nz[m].sum():.4f} of active calls; '
          f'teaching share over all calls {ksum[m].sum() / calls[m].sum():.4f}; '
          f'measured rho* = -cos(g_A, g_P) weighted by active calls {-(cosm[cm] * nz[cm]).sum() / nz[m].sum():+.4f}')
m = U >= 100
print(f'teaching share over all calls, updates 100-199: {ksum[m].sum() / calls[m].sum():.4f}')
