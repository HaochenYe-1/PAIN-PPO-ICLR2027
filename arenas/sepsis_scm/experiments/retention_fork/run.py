# -*- coding: utf-8 -*-
"""Driver for the retention fork.

CPU, single-threaded torch / BLAS, spawn pool, one task per process. Task strings (one per line in @file, or comma-separated):
  forkA:<seed>                   -> <out>/fork_points/fork_<seed>.pt and .json
  forkB:<seed>:<f>:<grp>:<rho>   -> <out>/stage_b/B_<seed>_f<f>_<grp>_r<rho>.json        (grp: none | pain1 | replay | replay2)
  forkcl:<seed>:<f>:<grp>:<hp>   -> <out>/<cl-dir>/B_<seed>_f<f>_<grp>_r<hp>.json       (grp: ewc (hp = lambda) | agem (hp = memory size))
stage B and the continual-learning baselines start from --fork-dir (default <out>/fork_points).
usage: python -m arenas.sepsis_scm.experiments.retention_fork.run --tasks @file --workers 8 --out <dir> [--fork-dir <dir>] [--cl-dir continual]
"""
import argparse
import os
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
MAX_W = 16


def run_task(t):
    from arenas.sepsis_scm.experiments.retention_fork import lib as L
    from arenas.sepsis_scm.experiments.main_results.lib import dump
    s, out, fdir, cld = t
    p = s.split(':')
    kind = p[0]
    if kind == 'forkA':
        seed = int(p[1])
        od = os.path.join(out, 'fork_points')
        if os.path.exists(os.path.join(od, f'fork_{seed}.json')):
            return f'[forkA] {seed} exists'
        m = L.fork_A(seed, od)
        return (f"[forkA] s{seed} lessons={m['n_lesson']} valid={m['n_valid']} p_S {m['ps_warm_median']}->{m['ps_fork_median']} "
                f"A {m['warm_A']:+.3f}->{m['fork_A']:+.3f} ({m['secs']:.0f}s)")
    if kind == 'forkB':
        seed, f, grp, rho = int(p[1]), float(p[2]), p[3], float(p[4])
        fp = os.path.join(out, 'stage_b', f'B_{seed}_f{f}_{grp}_r{rho}.json')
        if os.path.exists(fp):
            return f'[forkB] {seed} f={f} {grp} exists'
        r = L.fork_B(seed, f, grp, rho, fdir)
        dump(fp, r)
        cu = r['curve']
        return (f"[forkB] s{seed} f={f} {grp} r={rho}: B {cu[0]['B']:+.3f}->{cu[-1]['B']:+.3f} "
                f"p_S {cu[0]['pS']:.3f}->{cu[-1]['pS']:.3f} teach_fire={r['teach_fire']:.3f} ({r['secs']:.0f}s)")
    if kind == 'forkcl':
        seed, f, grp, hp = int(p[1]), float(p[2]), p[3], p[4]
        hpv = float(hp) if grp == 'ewc' else int(hp)
        r = L.fork_B_cl(seed, f, grp, hpv, os.path.join(out, cld), fdir)
        cu = r['curve']
        return (f"[forkcl] s{seed} f={f} {grp} hp={hp}: B {cu[0]['B']:+.3f}->{cu[-1]['B']:+.3f} "
                f"p_S {cu[0]['pS']:.3f}->{cu[-1]['pS']:.3f} ({r['secs']:.0f}s)")
    raise ValueError(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fork-dir', default='')
    ap.add_argument('--cl-dir', default='continual')
    a = ap.parse_args()
    fdir = a.fork_dir or os.path.join(a.out, 'fork_points')
    for d in ('fork_points', 'stage_b', a.cl_dir):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    items = open(a.tasks[1:]).read().split() if a.tasks.startswith('@') else a.tasks.split(',')
    tasks = [(t, a.out, fdir, a.cl_dir) for t in items if t]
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
