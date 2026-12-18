"""The sepsis admission gate as an agreement degree: recompute the paper numbers.

Reads results/gate_equivalence/gate_<seed>.json (experiments/gate_equivalence/run.py). Numpy only.
Per verifier call, d = paired gain per hit (0 when the override does not change the action), n = hits used (<= 1,500),
m = #{d != 0} (outcome-changing realizations), A = sum d / sum |d|, m_eff = (sum |d|)^2 / sum d^2.
    python3 recompute/gate_equivalence.py
"""
import glob
import json
import math
import os

import numpy as np

Z = 1.645
MIN_N = 40
N_MAX = 1500


def _lcb(s):
    return s['mean'] - Z * (s['se'] if np.isfinite(s['se']) else 0.0)


def g_cur(s):
    """The gate as run: n >= 40 and mean - z * se > 0."""
    if not np.isfinite(s['mean']) or s['n'] < MIN_N:
        return False, None
    lcb = _lcb(s)
    return bool(lcb > 0), lcb


def g_exactA(s):
    """The same gate written in A and m_eff: A > 0 and A^2 m_eff (n - 1 + z^2) > z^2 n."""
    if s['n'] < MIN_N or s['m'] == 0:
        return False, None
    A, me, n = s['A_w'], s['m_eff'], s['n']
    ok = bool(A > 0 and A * A * me * (n - 1 + Z * Z) > Z * Z * n)
    return ok, _lcb(s)


def cand_decision(gate, s0, s1):
    best = None
    for v, s in ((0, s0), (1, s1)):
        ok, sc = gate(s)
        if ok and (best is None or sc > best[0]):
            best = (sc, v)
    return None if best is None else best[1]


def c_n(n):
    return math.sqrt(n / (n - 1 + Z * Z))


def compute(results_root):
    files = sorted(glob.glob(os.path.join(results_root, 'gate_equivalence', 'gate_*.json')))
    S = [json.load(open(f)) for f in files]
    out = {'n_seeds': len(S)}
    for s in S:
        s['single'] = {}
        for i, (k, j) in enumerate(s['cand']):
            for v in (0, 1):
                s['single'][(k, j, v)] = s['calls'][2 * i + v]['d']
        s['stored_set'] = {(int(k), tuple(T)) for k, T in s['stored'].items()}
        s['Dmap'] = {(int(k), tuple(T)): D for k, T, D in s['D']}

    def final_set(s, name):
        return {(int(k), tuple(T)) for k, T in s['sims'][name]['final'].items()}
    out['checks_pass'] = sum(bool(s['all_checks_pass'] and s['checks'].get('sim_cur_equals_stored')) for s in S)
    out['D_vs_exact_json_maxabs'] = max(s['checks']['D_vs_exact_json_maxabs'] for s in S)
    # the rewrite against the gate as run: every verifier call, every candidate decision, every final memory
    all_calls = [c['d'] for s in S for c in s['calls']]
    dis = sum(g_cur(d)[0] != g_exactA(d)[0] for d in all_calls)
    cdis = sum(cand_decision(g_cur, s['single'][(k, j, 0)], s['single'][(k, j, 1)]) !=
               cand_decision(g_exactA, s['single'][(k, j, 0)], s['single'][(k, j, 1)]) for s in S for (k, j) in s['cand'])
    out.update(n_calls=len(all_calls), call_disagree=int(dis), n_candidates=sum(len(s['cand']) for s in S),
               candidate_disagree=int(cdis), final_equal_seeds=sum(final_set(s, 'exactA') == s['stored_set'] for s in S))
    # admitted corrections: outcome-changing realizations m of every authorized axis
    rows = []
    for s in S:
        for (k, T) in sorted(s['stored_set']):
            for j, v in enumerate(T):
                if v >= 0:
                    rows.append(s['single'][(k, j, v)])
    out['n_lessons'] = sum(len(s['stored_set']) for s in S)
    out['n_lesson_axes'] = len(rows)
    out['m_min'] = int(min(r['m'] for r in rows))
    out['m_max'] = int(max(r['m'] for r in rows))
    out['n_max_calls'] = int(max(d['n'] for d in all_calls))
    out['n_min_passing'] = int(min(d['n'] for d in all_calls if g_cur(d)[0]))
    out['c_n_range'] = (c_n(MIN_N), c_n(N_MAX))
    return out


def _row(id_, where, quantity, paper, value):
    return dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=(paper == value))


def numbers(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    o = compute(results_root)
    w = 'app:gates, sepsis admission gate'
    lo, hi = o['c_n_range']
    hi_s = '1' if round(hi, 2) == 1.0 else f'{hi:.2f}'
    return [
        _row('gate_m_min', w, 'fewest outcome-changing realizations among admitted corrections', '3', f"{o['m_min']}"),
        _row('gate_m_max', w, 'most outcome-changing realizations among admitted corrections', '520', f"{o['m_max']}"),
        _row('gate_n_cap', w, 'largest number of fresh realizations per verifier call', '1,500', f"{o['n_max_calls']:,}"),
        _row('gate_c_n', w, 'c_n = sqrt(n / (n - 1 + 1.645^2)) for n from 40 to 1,500', '0.98 and 1', f'{lo:.2f} and {hi_s}'),
    ]


def checks(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    o = compute(results_root)
    return [('formation reproduced (pool, verifier calls, memory) and the gate as run re-simulates the stored memory',
             o['checks_pass'] == o['n_seeds'], f"{o['checks_pass']}/{o['n_seeds']} seeds"),
            ('exact D agrees with exact_<seed>.json', o['D_vs_exact_json_maxabs'] < 1e-12, f"{o['D_vs_exact_json_maxabs']:.1e}"),
            ('A sqrt(m_eff) > 1.645 c_n decides every verifier call as the lower-confidence-bound gate',
             o['call_disagree'] == 0, f"{o['call_disagree']} of {o['n_calls']} differ"),
            ('... and every candidate decision', o['candidate_disagree'] == 0,
             f"{o['candidate_disagree']} of {o['n_candidates']} differ"),
            ('... and the final memory', o['final_equal_seeds'] == o['n_seeds'],
             f"{o['final_equal_seeds']}/{o['n_seeds']} seeds identical, {o['n_lessons']} corrections"),
            ('every passing direction has n >= 40', o['n_min_passing'] >= MIN_N, f"smallest n {o['n_min_passing']}")]


def _print(rows, chks):
    print(f"{'id':<12} {'paper':>14} {'value':>14}  match  quantity")
    for r in rows:
        print(f"{r['id']:<12} {r['paper']:>14} {r['value']:>14}  {'yes' if r['match'] else 'NO ':<5}  {r['quantity']}")
    print(f"{sum(r['match'] for r in rows)}/{len(rows)} match")
    for name, ok, det in chks:
        print(('  OK    ' if ok else '  FAIL  ') + name + '  ' + det)


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    _print(numbers(root), checks(root))
