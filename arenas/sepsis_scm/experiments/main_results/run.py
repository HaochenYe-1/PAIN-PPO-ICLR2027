# -*- coding: utf-8 -*-
"""Driver for the main sepsis runs (lib.py).

Task (CPU, single-threaded torch / BLAS, spawn pool, ONE task per process so each task's MED_* env applies at import):
  seg:<tag>:<seed>:<arm+arm+...>      lib.one_seed -> <out>/seg/<tag>_<seed>.json
usage: python run.py --tasks seg:S2:13000:none+pain_final+obs_assoc_final,... --workers 9 --out <dir>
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
MAX_W = 40


def run_task(t):
    from arenas.sepsis_scm.experiments.main_results import lib as L
    kind, rest, out = t
    tag, seed, arms = rest[0], int(rest[1]), rest[2].split('+')
    fp = os.path.join(out, 'seg', f'{tag}_{seed}.json')
    if os.path.exists(fp):
        return f'[seg] {tag} {seed} exists'
    res = L.one_seed(tag, seed, arms)
    L.dump(fp, res)
    a = res['arms']
    return (f"[seg] {tag} seed={seed} lessons={res['n_lesson_cf']} | "
            + ' '.join(f"{k}:{a[k]['eval']['mean_return']:+.4f}" for k in arms)
            + f" | form {res['secs_form']:.0f}s total {res['secs']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='comma list, or @file with one task per line')
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'seg'), exist_ok=True)
    items = open(a.tasks[1:]).read().split() if a.tasks.startswith('@') else a.tasks.split(',')
    tasks = []
    for t in items:
        if not t:
            continue
        parts = t.split(':')
        assert parts[0] == 'seg', t
        assert len(parts) == 4, t
        tasks.append((parts[0], parts[1:], a.out))
    W = min(a.workers, len(tasks), MAX_W)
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
