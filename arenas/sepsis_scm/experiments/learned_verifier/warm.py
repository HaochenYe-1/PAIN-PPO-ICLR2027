# -*- coding: utf-8 -*-
"""Warm start and shared settings of the learned-verifier experiment (seeds 40000-40015, lambda 0.25).

Stage `prefix`, per seed: 400 PPO updates of the backbone from scratch, saved to <out>/warm/warm_<seed>.pt with the
policy hash in warm_<seed>.json. Every later stage (run.py, and the equal-budget backbone) starts from this file.
The environment variables SEPSIS_WARM / SEPSIS_N2 / SEPSIS_NPROP / SEPSIS_NVER shorten the protocol for quick checks.

usage: python warm.py prefix --seeds 40000-40015 --workers 16 --out <dir>
"""
import argparse
import hashlib
import json
import os
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

LAM, NEPS, RHO, SPILL, LR, ARCH = 0.25, 256, 0.05, 5.0, 3e-3, 'mlp64'
# protocol of the evidence-budget segment (seeds 40000+); the environment overrides only shorten quick checks
WARM = int(os.environ.get('SEPSIS_WARM', 400))
N2 = int(os.environ.get('SEPSIS_N2', 1600))
NPROP = int(os.environ.get('SEPSIS_NPROP', 12000))
NVER = int(os.environ.get('SEPSIS_NVER', 100000))


def seeds_of(s):
    a, b = (s.split('-') + [None])[:2]
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(',')]


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def _setup():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from arenas.sepsis_scm.experiments.learned_verifier import replay as L
    from arenas.sepsis_scm import protocol as R
    return torch, L, R


# ════════════════════════════════════════════════════════════════════════════════════════════════
def task_prefix(args):
    seed, out = args
    torch, L, R = _setup()
    from arenas.sepsis_scm.neural import NeuralPPOPain
    t0 = time.time()
    env = L.SepsisSCM(lam=LAM)
    pA, pB, pAll = R.init_dists()
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH)
    for u in range(WARM):
        base.update(u, NEPS, p_init=pAll)
    torch.save({'net': base.net.state_dict(), 'opt': base.opt.state_dict()},
               os.path.join(out, 'warm', f'warm_{seed}.pt'))
    _, pol = base.policy_mat()
    we = R.eval_family(env, base, pAll, seed)
    res = dict(seed=seed, pol_hash=_h(pol), warm_eval=we, secs=time.time() - t0)
    json.dump(jsonable(res), open(os.path.join(out, 'warm', f'warm_{seed}.json'), 'w'))
    return f"[prefix] seed={seed} pol={res['pol_hash']} warm_eval={we['mean_return']:+.4f} ({res['secs']:.0f}s)"


def _load_warm(L, R, seed, out, lam=LAM):
    import torch
    from arenas.sepsis_scm.neural import NeuralPPOPain
    env = L.SepsisSCM(lam=lam)
    pA, pB, pAll = R.init_dists()
    ck = torch.load(os.path.join(out, 'warm', f'warm_{seed}.pt'), weights_only=False)
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH)
    base.net.load_state_dict(ck['net'])
    base.opt.load_state_dict(ck['opt'])
    meta = json.load(open(os.path.join(out, 'warm', f'warm_{seed}.json')))
    _, pol = base.policy_mat()
    assert _h(pol) == meta['pol_hash'], 'warm policy hash mismatch'
    return env, pAll, base, pol, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['prefix'])
    ap.add_argument('--seeds', default='40000-40015')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for d in ('warm', 'logs'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    seeds = seeds_of(a.seeds)
    tasks, fn = [(s, a.out) for s in seeds], task_prefix
    print(f'[start] {a.stage} {len(tasks)} tasks workers={a.workers} {time.strftime("%F %T")}', flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as p:
        for msg in p.imap_unordered(fn, tasks):
            print(msg, f'[{time.time() - t0:.0f}s]', flush=True)
    print(f'[done] {a.stage} {time.time() - t0:.0f}s {time.strftime("%F %T")}', flush=True)


if __name__ == '__main__':
    main()
