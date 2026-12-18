# -*- coding: utf-8 -*-
"""Recompute every sepsis number reported in the paper from the result files in ../results.

Only numpy, scipy and the standard library are used. Each module in this directory exposes
numbers(results_root) -> list of dicts (id, where, quantity, paper, value, match).

    python arenas/sepsis_scm/recompute/recompute_all.py            # all modules
    python arenas/sepsis_scm/recompute/recompute_all.py main_results retention   # selected modules
    python arenas/sepsis_scm/recompute/recompute_all.py --json out.json
    python arenas/sepsis_scm/recompute/recompute_all.py --results runs/sepsis_scm learned_verifier equal_budget   # a rerun
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, '..', 'results'))
ORDER = ['main_results', 'seed_blocks', 'policy_class_ceiling', 'memory_controls', 'drift', 'retention',
         'learned_verifier', 'equal_budget', 'independent_validation', 'independent_q', 'gate_equivalence',
         'theorem_check']


def modules():
    names = sorted(f[:-3] for f in os.listdir(HERE)
                   if f.endswith('.py') and f not in ('recompute_all.py', '__init__.py') and not f.startswith('_'))
    names = [n for n in names if _has_numbers(n)]
    return sorted(names, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))


def _load(name):
    spec = importlib.util.spec_from_file_location('recompute_' + name, os.path.join(HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, HERE)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(HERE)
    return mod


def _has_numbers(name):
    with open(os.path.join(HERE, name + '.py')) as fh:
        return 'def numbers(' in fh.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('only', nargs='*')
    ap.add_argument('--json', default='')
    ap.add_argument('--results', default=RESULTS, help='results root (default: the shipped results/)')
    a = ap.parse_args()
    rows, n_bad = [], 0
    for name in modules():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        res = _load(name).numbers(os.path.abspath(a.results))
        print('\n## %s  (%d numbers, %.1f s)' % (name, len(res), time.time() - t0))
        print('%-4s %-28s %-58s %-34s %-34s' % ('ok', 'where', 'quantity', 'paper', 'recomputed'))
        for r in res:
            ok = bool(r['match'])
            n_bad += not ok
            print('%-4s %-28s %-58s %-34s %-34s' % ('yes' if ok else 'NO', str(r['where'])[:28], str(r['quantity'])[:58],
                                                    str(r['paper']), str(r['value'])))
            rows.append(dict(module=name, **r))
    print('\n%d numbers, %d match the paper, %d differ' % (len(rows), len(rows) - n_bad, n_bad))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(rows, fh, indent=1, default=str)


if __name__ == '__main__':
    main()
