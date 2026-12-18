"""Entrywise memory-loss bound on the sepsis retention fork: recompute the paper numbers.

Reads results/theorem_check/seed_<seed>.json (written by experiments/theorem_check/compute.py). Numpy only.
    python3 recompute/theorem_check.py
"""
import json
import os

import numpy as np

SEEDS = list(range(51000, 51024))
FS = ('1.0', '0.1', '0.02', '0.0')


def _row(id_, where, quantity, paper, value):
    return dict(id=id_, where=where, quantity=quantity, paper=paper, value=value, match=(paper == value))


def compute(results_root):
    d = os.path.join(results_root, 'theorem_check')
    R = {s: json.load(open(os.path.join(d, f'seed_{s}.json'))) for s in SEEDS}
    L = [(s, f, e) for s in SEEDS for f in FS for e in R[s]['cells'][f]['entries']]
    out = dict(
        n_seeds=len(R), n_fractions=len(FS),
        n_entries=sum(R[s]['n_valid'] for s in SEEDS),
        n_records=len(L),
        n_violated=int(sum(e['viol'] > 0 for *_, e in L)),
        max_viol=float(max(e['viol'] for *_, e in L)),
        bound_holds=int(sum(e['bound_holds'] for *_, e in L)),
        inputs_pass=int(sum(R[s]['checks']['inputs']['pass_'] for s in SEEDS)),
        end_eval_equal=int(sum(R[s]['cells'][f]['end_check']['equal'] for s in SEEDS for f in FS)),
        end_pS_ok=int(sum(R[s]['cells'][f]['end_check']['pS_ok'] for s in SEEDS for f in FS)),
        u_end=sorted({R[s]['cells'][f]['end_check']['u_end'] for s in SEEDS for f in FS}))
    return out


def numbers(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    o = compute(results_root)
    w = 'tab:theory-checks / Sepsis: entrywise check'
    return [
        _row('thm_entries', w, 'stored entries of the fixed fork memory (24 seeds)', '287', f"{o['n_entries']}"),
        _row('thm_records', w, 'entry-fork records (entries x four fractions)', '1,148', f"{o['n_records']:,}"),
        _row('thm_violated', w, 'records whose terminal verified-action-set probability falls short of the target',
             '87', f"{o['n_violated']}"),
        _row('thm_max_viol', w, 'largest shortfall [psi_j]_+ at the end of the fork', '0.032', f"{o['max_viol']:.3f}"),
    ]


def checks(results_root=None):
    if results_root is None:
        results_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    o = compute(results_root)
    n_cells = o['n_seeds'] * o['n_fractions']
    return [('bound [psi_j]_+ <= sqrt(L_P / a_j) holds on every record', o['bound_holds'] == o['n_records'],
             f"{o['bound_holds']}/{o['n_records']}"),
            ('fork memory equals the re-formed memory; targets equal the stored fork probabilities (seeds)',
             o['inputs_pass'] == o['n_seeds'], f"{o['inputs_pass']}/{o['n_seeds']}"),
            ('terminal policy reproduces the stored curve end (1,500 evaluation episodes)', o['end_eval_equal'] == n_cells,
             f"{o['end_eval_equal']}/{n_cells}"),
            ('terminal policy reproduces the stored mean verified-action-set probability', o['end_pS_ok'] == n_cells,
             f"{o['end_pS_ok']}/{n_cells}"),
            ('updates after the fork', o['u_end'] == [1600], str(o['u_end']))]


def _print(rows, chks):
    print(f"{'id':<16} {'paper':>22} {'value':>22}  match  quantity")
    for r in rows:
        print(f"{r['id']:<16} {r['paper']:>22} {r['value']:>22}  {'yes' if r['match'] else 'NO ':<5}  {r['quantity']}")
    print(f"{sum(r['match'] for r in rows)}/{len(rows)} match")
    for name, ok, det in chks:
        print(('  OK    ' if ok else '  FAIL  ') + name + '  ' + det)


if __name__ == '__main__':
    _print(numbers(), checks())
