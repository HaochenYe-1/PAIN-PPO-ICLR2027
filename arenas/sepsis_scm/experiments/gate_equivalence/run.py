# -*- coding: utf-8 -*-
"""The sepsis cross-realization admission gate written as an agreement degree.

The gate admits a direction when n >= 40 and the one-sided 95% lower confidence bound of the mean paired gain is
positive (mean - z * se > 0, z = 1.645). With d_i the paired return difference on verification realization i,
A = sum(d) / sum(|d|) and m_eff = (sum |d|)^2 / sum d^2, the same condition reads
    A > 0  and  A^2 * m_eff * (n - 1 + z^2) > z^2 * n,   i.e.  A * sqrt(m_eff) > z * c_n,  c_n = sqrt(n / (n - 1 + z^2)).
This script checks the rewrite on the stored formation runs (seeds 51000-51023, lambda 0.25, warm start of 400 updates,
100,000-tape verification pool, n_max 1,500, z 1.645, min_n 40).

The formation outputs store only per-call summaries (n, mean, se) of the verifier, not the per-tape paired gains d. This
script re-runs only the consolidation step of protocol.build_lessons (the warm policy is read from warm_<seed>.npz and
the candidate list from formation_<seed>.json, both written by the independent_q formation stage):
  1. rebuild the verification pool exactly as build_lessons does (make_tapes(100000, seed=[seed, 13]),
     s0 ~ pA with default_rng([seed, 14]), rollouts under the warm policy, first-visit index by projected key);
  2. call arms.consolidate_verified_v2(cand, ..., n_max=1500, z=1.645, seed=seed, min_n=40) with a read-only recorder
     wrapped around arms.verify_cross_tape and env.rollout (each wrapper calls the original with the same arguments;
     the rng is deep-copied before the call only to replicate the hit subsample afterwards); the per-tape paired gain d
     of every hit is reconstructed from the recorded forced replays and the factual returns, and the recomputed
     mean / se are asserted bit-equal to what the verifier returned;
  3. consistency checks (must pass before anything is used): every recorded call summary equals the formation's stored
     ver_calls field by field, the pool statistics equal the stored pool record, and the returned memory equals the
     stored memory on every field produced by consolidate_verified_v2 (the formation stage checks that memory against
     the retention fork checkpoint).
  4. exact DP (exact_gain: q_tables / first_visit_all / exact_override, warm continuation) for every admitted
     (key, target) under both gates below; the current lessons' D is compared with exact_<seed>.json.
  5. re-simulates the consolidation logic (direction choice, multi-axis joint re-test, single-axis fallback) under:
       'cur'     the gate as run: n >= 40 and mean - z*se > 0        (must reproduce the stored memory)
       'exactA'  n >= 40 and A > 0 and A^2 * m_eff * (n - 1 + z^2) > z^2 * n
     m = number of tapes with d != 0 (outcome-changing realizations). Joint re-tests and fallbacks under a new gate
     may need verifier calls that the original run never made; they are run with the real verify_cross_tape on the same
     pool, starting from the rng state the original run had right after the single-axis loop (the single-axis loop
     consumes the rng independently of any gate decision). The fallback rule (keep the single axis with the largest
     re-verified mean, drop the key if it is <= 0) is kept unchanged.

Usage (repository root):
  python -m arenas.sepsis_scm.experiments.gate_equivalence.run --inputs <independent_q run dir> --seeds 51000-51023 \
      --workers 4 --out <out dir>
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

Z = 1.645
MIN_N = 40
N_MAX = 1500
N_VER = 100000
CONS_FIELDS = ('ax_target', 'k_ax', 'r_dir', 'eff_ax', 'k_tapes', 'raw_states', 'rel_calc', 'clarity', 'eff')
CALL_FIELDS = ('key', 'ax_target', 'paired', 'mean', 'se', 'n', 'n_fire', 'mean_fire', 'n_replays')


def seeds_of(s):
    a, b = (s.split('-') + [None])[:2]
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(',')]


def feq(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ────────────────────────────── d statistics and gates ──────────────────────────────
def dstats(d):
    d = np.asarray(d, float)
    n = int(len(d))
    cnt = Counter(float(x) for x in d)
    S1 = float(d.sum())
    S2 = float((d * d).sum())
    SA = float(np.abs(d).sum())
    npos = int((d > 0).sum())
    nneg = int((d < 0).sum())
    m = npos + nneg
    return {'n': n, 'counts': {repr(k): v for k, v in sorted(cnt.items())}, 'S1': S1, 'S2': S2, 'SA': SA,
            'npos': npos, 'nneg': nneg, 'm': m,
            'mean': float(d.mean()) if n else float('nan'),
            'se': float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan'),
            'A_w': (S1 / SA) if SA > 0 else float('nan'),
            'A_c': ((npos - nneg) / m) if m > 0 else float('nan'),
            'm_eff': (SA * SA / S2) if S2 > 0 else 0.0}


def g_cur(s):
    if not np.isfinite(s['mean']) or s['n'] < MIN_N:
        return False, None
    lcb = s['mean'] - Z * (s['se'] if np.isfinite(s['se']) else 0.0)
    return bool(lcb > 0), lcb


def _lcb(s):
    return s['mean'] - Z * (s['se'] if np.isfinite(s['se']) else 0.0)


def g_exactA(s):
    if s['n'] < MIN_N or s['m'] == 0:
        return False, None
    A, me, n = s['A_w'], s['m_eff'], s['n']
    ok = bool(A > 0 and A * A * me * (n - 1 + Z * Z) > Z * Z * n)
    return ok, _lcb(s)                   # tie-break between two passing directions unchanged (larger lcb)


# ────────────────────────────── verifier recorder ──────────────────────────────
class Recorder:
    def __init__(self, A, env, vtapes, vtrajs, vindex, pol):
        self.A, self.env = A, env
        self.vtapes, self.vtrajs, self.vindex, self.pol = vtapes, vtrajs, vindex, pol
        self.orig_v = A.verify_cross_tape
        self.orig_roll = env.rollout
        self.on = False
        self.buf = []

    def roll(self, tape, policy, force_t=-1, force_a=-1, c_override=None, start=None):
        r = self.orig_roll(tape, policy, force_t=force_t, force_a=force_a, c_override=c_override, start=start)
        if self.on:
            self.buf.append((tape, int(force_t), int(force_a), float(r['reward'])))
        return r

    def call(self, env_, vtapes, vtrajs, vindex, pol, key, ax_target, n_max=64, rng=None, paired=True):
        """Call verify_cross_tape; return (out, d-stats) with d reconstructed and checked bit for bit."""
        assert paired, 'only the paired verifier is recorded'
        A = self.A
        rng_copy = copy.deepcopy(rng) if rng is not None else None
        self.on, self.buf = True, []
        out = self.orig_v(env_, vtapes, vtrajs, vindex, pol, key, ax_target, n_max=n_max, rng=rng, paired=paired)
        self.on = False
        calls, self.buf = self.buf, []
        hits = vindex.get(key, [])
        d = []
        if hits:
            r2 = rng_copy or np.random.default_rng(0)
            if len(hits) > n_max:
                sel = r2.choice(len(hits), size=n_max, replace=False)
                hits = [hits[i] for i in sel]
            j = 0
            for (i, t, _s) in hits:
                a_pol = int(vtrajs[i]['actions'][t])
                a_mem = A.bits_to_action(np.where(ax_target >= 0, ax_target, A.BITS[a_pol]))
                if a_mem == a_pol:
                    d.append(0.0)
                    continue
                tp, ft, fa, rw = calls[j]
                j += 1
                assert tp is vtapes[i] and ft == int(t) and fa == int(a_mem), 'replay / hit mismatch'
                d.append(rw - vtrajs[i]['reward'])
            assert j == len(calls), 'extra replays'
        s = dstats(d)
        assert feq(s['mean'], out['mean']) and feq(s['se'], out['se']) and s['n'] == out['n'], \
            ('recomputed mean/se differ', s['mean'], out['mean'], s['se'], out['se'])
        return out, s


# ────────────────────────────── consolidation re-simulation ──────────────────────────────
def simulate(gate, cand, single, rec, rng_after_single, cache):
    """Re-run consolidate_verified_v2's decision logic under `gate`.
    single[i] = (stats v=0, stats v=1) of candidate i (recorded in the original run, gate independent).
    Joint re-tests / fallbacks call the real verifier from the original post-single-loop rng state (cached)."""
    A = rec.A
    by_key = defaultdict(dict)
    for i, (k, j) in enumerate(cand):
        best = None
        for v in (0, 1):
            ok, sc = gate(single[i][v])
            if ok and (best is None or sc > best[0]):
                best = (sc, v)
        if best is not None:
            by_key[k][j] = best[1]
    rng = copy.deepcopy(rng_after_single)
    final, info = {}, {'n_joint': 0, 'joint_fail': 0, 'fallback_drop': 0, 'joint_stats': []}

    def vcall(k, tgt):
        st = json.dumps(rng.bit_generator.state, sort_keys=True, default=int)
        ck = (int(k), tuple(int(x) for x in tgt), st)
        if ck in cache:
            s, post = cache[ck]
            rng.bit_generator.state = copy.deepcopy(post)
            return s
        _, s = rec.call(rec.env, rec.vtapes, rec.vtrajs, rec.vindex, rec.pol, k, np.asarray(tgt, dtype=np.int8),
                        n_max=N_MAX, rng=rng)
        cache[ck] = (s, copy.deepcopy(rng.bit_generator.state))
        return s

    for k, axes in by_key.items():
        tgt = np.full(3, -1, dtype=np.int8)
        for j, v in axes.items():
            tgt[j] = v
        if len(axes) > 1:
            info['n_joint'] += 1
            s = vcall(k, tgt)
            ok, _ = gate(s)
            info['joint_stats'].append({'key': int(k), 'T': tgt.tolist(), 'ok': ok,
                                        **{f: s[f] for f in ('n', 'm', 'A_w', 'A_c', 'm_eff', 'mean', 'se')}})
            if not ok:
                info['joint_fail'] += 1
                bj, bv = None, -np.inf
                for j, v in axes.items():
                    solo = np.full(3, -1, dtype=np.int8)
                    solo[j] = v
                    ss = vcall(k, solo)
                    if np.isfinite(ss['mean']) and ss['mean'] > bv:
                        bj, bv = j, ss['mean']
                if bj is None or bv <= 0:
                    info['fallback_drop'] += 1
                    continue
                tgt = np.full(3, -1, dtype=np.int8)
                tgt[bj] = axes[bj]
        if len(rec.vindex.get(k, [])) == 0:
            continue
        final[int(k)] = [int(x) for x in tgt]
    return final, info


# ────────────────────────────── one seed ──────────────────────────────
def one_seed(args):
    seed, inputs, out = args
    t0 = time.time()
    import torch
    torch.set_num_threads(1)
    from arenas.sepsis_scm import arms as A
    from arenas.sepsis_scm import protocol as RR
    from arenas.sepsis_scm.scm import SepsisSCM, N_STATES
    from arenas.sepsis_scm.neural import PROJ
    from arenas.sepsis_scm.experiments.independent_q import exact_gain as L

    F = json.load(open(os.path.join(inputs, f'formation_{seed}.json')))
    X = json.load(open(os.path.join(inputs, f'exact_{seed}.json')))
    assert F['warm_eval_match'] and F['mem_check']['keys_equal'] and not F['mem_check']['field_mismatch']
    pm = np.load(os.path.join(inputs, f'warm_{seed}.npz'))['pm_warm']
    assert pm.dtype == np.float32
    pol = pm[PROJ]
    env = SepsisSCM(lam=L.LAM)
    pA, _pB, _ = RR.init_dists()

    # 1. verification pool, exactly as build_lessons (salt 0)
    ver = env.make_tapes(N_VER, seed=[seed, 13], lazy=True)
    rng2 = np.random.default_rng([seed, 14])
    s0v = rng2.choice(N_STATES, size=N_VER, p=pA)
    vtrajs = [env.rollout(t, pol, start=(0, int(s))) for t, s in zip(ver, s0v)]
    vindex = defaultdict(list)
    for i, tr in enumerate(vtrajs):
        seen = set()
        for t in range(len(tr['actions'])):
            s = int(tr['states'][t])
            k = A.state_key(s, 'proj')
            if k in seen:
                continue
            seen.add(k)
            vindex[k].append((i, t, s))
    rew = np.array([tr['reward'] for tr in vtrajs])
    pool_rec = {'n': int(len(vtrajs)), 'mean_return': float(rew.mean()), 'sd_return': float(rew.std(ddof=1)),
                'visits': {str(int(k)): len(v) for k, v in vindex.items()}}
    chk = {}
    chk['pool_equal'] = (pool_rec['n'] == F['pool']['n'] and pool_rec['mean_return'] == F['pool']['mean_return']
                         and pool_rec['sd_return'] == F['pool']['sd_return']
                         and pool_rec['visits'] == {str(k): v for k, v in F['pool']['visits'].items()})
    t_pool = time.time() - t0

    # 2. consolidation with the recorder
    cand = [tuple(int(x) for x in c) for c in F['cand']]
    rec = Recorder(A, env, ver, vtrajs, vindex, pol)
    calls, state = [], {'rng_after_single': None}
    n_single = 2 * len(cand)

    def vwrap(env_, vtapes, vtrajs_, vindex_, pol_, key, ax_target, n_max=64, rng=None, paired=True):
        out, s = rec.call(env_, vtapes, vtrajs_, vindex_, pol_, key, ax_target, n_max=n_max, rng=rng, paired=paired)
        calls.append({'key': int(key), 'ax_target': [int(x) for x in ax_target], 'paired': bool(paired),
                      **{f: (float(out[f]) if isinstance(out[f], float) else int(out[f]))
                         for f in ('mean', 'se', 'n', 'n_fire', 'mean_fire', 'n_replays')}, 'd': s})
        if len(calls) == n_single:
            state['rng_after_single'] = copy.deepcopy(rng)
        return out

    A.verify_cross_tape, env.rollout = vwrap, rec.roll
    try:
        mem, st = A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol, n_max=N_MAX, z=Z, seed=seed,
                                            min_n=MIN_N)
    finally:
        A.verify_cross_tape = rec.orig_v
    # keep env.rollout = rec.roll (recording is off unless rec.call is active)
    if state['rng_after_single'] is None:        # no candidates at all
        state['rng_after_single'] = A._rng(seed, 8123)
    t_cons = time.time() - t0 - t_pool

    # 3. consistency checks
    fc = F['ver_calls']
    chk['n_calls_equal'] = len(calls) == len(fc)
    chk['calls_equal'] = chk['n_calls_equal'] and all(
        all(feq(c[f], g[f]) for f in CALL_FIELDS) for c, g in zip(calls, fc))
    fm = {int(k): v for k, v in F['mem'].items()}
    mm = {int(k): v for k, v in mem.items()}
    mis, ulp = [], []
    if sorted(fm) != sorted(mm):
        mis.append('keys')
    else:
        for k in fm:
            for f in CONS_FIELDS:
                a = mm[k][f]
                b = fm[k][f]
                a = a.tolist() if isinstance(a, np.ndarray) else a
                if not (a == b):
                    # rel_calc = mean(1 - exp(-k_ax / 40)) is a teaching weight computed from k_ax only (k_ax is
                    # compared exactly); macOS and Linux libm exp differ in the last ulp for some k_ax (e.g. 87).
                    # Accept a <= 2-ulp difference there ONLY, and record it. Every other field must be bit-equal.
                    if f == 'rel_calc' and abs(a - b) <= 2 * np.spacing(max(abs(a), abs(b))):
                        ulp.append([k, f, a, b])
                    else:
                        mis.append([k, f])
    chk['mem_equal'] = not mis
    chk['mem_mismatch'] = mis[:10]
    chk['mem_rel_calc_ulp_diff'] = ulp
    chk['single_calls_cover_cand'] = all(calls[2 * i + v]['key'] == cand[i][0] and
                                         calls[2 * i + v]['ax_target'][cand[i][1]] == v for i in range(len(cand))
                                         for v in (0, 1))
    ok_all = chk['pool_equal'] and chk['calls_equal'] and chk['mem_equal'] and chk['single_calls_cover_cand']
    stored = {k: [int(x) for x in m['ax_target']] for k, m in fm.items()}

    # 4. exact DP (warm continuation; same definition as exact_<seed>.json)
    pe = L.peff(pol)
    Qw, _Vw = L.q_tables(env, pe)
    rho = L.first_visit_all(env, pe, L.init_joint(pA))
    Dc = {}

    def Dof(k, T):
        key = (int(k), tuple(T))
        if key not in Dc:
            Dc[key] = L.exact_override(Qw, rho[:, k], pe, np.asarray(T))[0] if rho[:, k].sum() > 0 else float('nan')
        return Dc[key]

    exactD = {(int(l['key']), tuple(int(x) for x in l['T'])): float(l['D']) for l in X['lessons']}
    myD = {kT: Dof(*kT) for kT in exactD}
    chk['D_vs_exact_json_maxabs'] = float(max([abs(myD[kT] - exactD[kT]) for kT in exactD] or [0.0]))
    chk['D_vs_exact_json_sign_equal'] = all((myD[kT] > 0) == (exactD[kT] > 0) for kT in exactD)

    out_seed = {'seed': seed, 'checks': chk, 'all_checks_pass': ok_all, 'cand': cand, 'stored': {str(k): v for k, v in stored.items()},
                'calls': calls, 'n_single': n_single}
    if not ok_all:
        out_seed['secs'] = time.time() - t0
        json.dump(L.jsonable(out_seed), open(os.path.join(out, f'gate_{seed}.json'), 'w'))
        return f'[gate] seed={seed} CHECKS FAILED {chk}'

    # 5. re-simulation under the gates
    single = [(calls[2 * i]['d'], calls[2 * i + 1]['d']) for i in range(len(cand))]
    cache = {}
    sims = {}
    for name, g in (('cur', g_cur), ('exactA', g_exactA)):
        fin, info = simulate(g, cand, single, rec, state['rng_after_single'], cache)
        sims[name] = {'final': {str(k): v for k, v in fin.items()}, 'info': info}
    chk['sim_cur_equals_stored'] = {int(k): v for k, v in sims['cur']['final'].items()} == stored
    # exact D of every admitted (key, target) and of every single direction
    for sname, sm in sims.items():
        for k, T in sm['final'].items():
            Dof(int(k), T)
    for (k, j) in cand:
        for v in (0, 1):
            T = [-1, -1, -1]
            T[j] = v
            Dof(k, T)
    out_seed['sims'] = sims
    out_seed['D'] = [[k, list(T), D] for (k, T), D in Dc.items()]
    out_seed['pvis_keys_with_hits'] = {str(k): len(v) for k, v in vindex.items()}
    out_seed['secs'] = {'pool': t_pool, 'cons': t_cons, 'total': time.time() - t0}
    json.dump(L.jsonable(out_seed), open(os.path.join(out, f'gate_{seed}.json'), 'w'))
    return (f"[gate] seed={seed} pool_eq={chk['pool_equal']} calls_eq={chk['calls_equal']} mem_eq={chk['mem_equal']} "
            f"sim_cur==stored={chk['sim_cur_equals_stored']} D_maxabs={chk['D_vs_exact_json_maxabs']:.2e} "
            f"lessons={len(stored)} joint_cache={len(cache)} ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='51000-51023')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--inputs', default=os.path.join(HERE, '..', '..', 'results', 'independent_q'),
                    help='independent_q run dir (formation_<seed>.json, warm_<seed>.npz, exact_<seed>.json)')
    ap.add_argument('--out', default=os.path.join(HERE, '..', '..', 'results', 'gate_equivalence'))
    a = ap.parse_args()
    assert a.workers <= 4
    os.makedirs(a.out, exist_ok=True)
    seeds = seeds_of(a.seeds)
    print(f'[gate] seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) workers={a.workers} {time.strftime("%F %T")}', flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(one_seed, [(s, a.inputs, a.out) for s in seeds])):
            print(f'  [{i + 1}/{len(seeds)}] {msg}', flush=True)
    print(f'[gate done] {time.time() - t0:.0f}s {time.strftime("%F %T")}', flush=True)

if __name__ == '__main__':
    main()
