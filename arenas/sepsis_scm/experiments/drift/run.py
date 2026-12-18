# -*- coding: utf-8 -*-
"""Driver for the distribution-shift experiment.

CPU, single-threaded torch / BLAS, spawn pool, one task per process. Task strings (one per line in @file, or comma-separated):
  <seed>:<arm+arm+...>        -> <out>/d_<seed>.json
usage: python -m arenas.sepsis_scm.experiments.drift.run --tasks @file --workers 8 --out <dir>
"""
import argparse
import os
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
MAX_W = 16


def run_task(t):
    from arenas.sepsis_scm.experiments.drift import lib as L
    from arenas.sepsis_scm.experiments.main_results.lib import dump
    s, out = t
    p = s.split(':')
    seed, arms = int(p[0]), p[1].split('+')
    fp = os.path.join(out, f'd_{seed}.json')
    if os.path.exists(fp):
        return f'[drift] {seed} exists'
    r = L.drift_seed(seed, arms)
    dump(fp, r)
    return (f"[drift] seed={seed} lessons={r['n_lesson']} p1A={r['phase1_A']:+.4f} | "
            + ' '.join(f"{k}:A{r['arms'][k]['A']:+.4f}" for k in arms) + f" | form {r['secs_form']:.0f}s total {r['secs']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = open(a.tasks[1:]).read().split() if a.tasks.startswith('@') else a.tasks.split(',')
    tasks = [(t, a.out) for t in items if t]
    W = min(a.workers, len(tasks), MAX_W)
    print(f'[start] {len(tasks)} tasks workers={W}', flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(W, maxtasksperchild=1) as p:
        for msg in p.imap_unordered(run_task, tasks):
            print(msg, f'[{time.time() - t0:.0f}s]', flush=True)
    print(f'[done] {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
