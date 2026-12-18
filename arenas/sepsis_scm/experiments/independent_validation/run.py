# -*- coding: utf-8 -*-
"""Driver of the paired-against-independent verification runs (spawn pool, one task per process,
single-threaded torch / BLAS).

Tasks:
  seg:<seed>:<arm+arm+...>   lib.one_seed -> <out>/seg/S3_<seed>.json (+ S3_<seed>_warm_pol.npz)
usage: python run.py --tasks seg:14000:none+pain_final+cf_indep_final,... --workers 5 --out <dir>
       (--tasks @file reads one task per line)
Any exception in a task propagates (non-zero exit of the driver).
"""
import argparse
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def run_task(t):
    from arenas.sepsis_scm.experiments.independent_validation import lib as L
    kind, rest, out = t
    seed, arms = int(rest[0]), rest[1].split('+')
    fp = os.path.join(out, 'seg', f'{L.TAG}_{seed}.json')
    if os.path.exists(fp):
        return f'[seg] {seed} exists'
    res = L.one_seed(seed, arms, out)
    L.dump(fp, res)
    a = res['arms']
    return (f"[seg] seed={seed} lessons cf={res['n_lesson_cf']} ind={res['n_lesson_ind']} | "
            + ' '.join(f"{k}:{a[k]['eval']['mean_return']:+.4f}" for k in arms)
            + f" | form {res['secs_form']:.0f}s total {res['secs']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='comma list, or @file with one task per line')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for d in ('seg', 'logs'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    items = open(a.tasks[1:]).read().split() if a.tasks.startswith('@') else a.tasks.split(',')
    tasks = []
    for t in items:
        if not t:
            continue
        parts = t.split(':')
        assert parts[0] == 'seg' and len(parts) == 3, t
        tasks.append((parts[0], parts[1:], a.out))
    W = min(a.workers, len(tasks))
    print(f'[start] {len(tasks)} tasks workers={W} {time.strftime("%F %T")}', flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(W, maxtasksperchild=1) as p:
        for msg in p.imap_unordered(run_task, tasks):
            print(msg, f'[{time.time() - t0:.0f}s]', flush=True)
    print(f'[done] {time.time() - t0:.0f}s {time.strftime("%F %T")}', flush=True)


if __name__ == '__main__':
    main()
