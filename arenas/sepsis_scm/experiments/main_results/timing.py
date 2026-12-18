# -*- coding: utf-8 -*-
"""Wall-clock cost of PAIN-PPO in the sepsis simulator, on one CPU thread.

For each seed: warm start (400 PPO updates), building the PAIN memory once (tail proposals on 12,000 tapes,
replays of the alternatives, cross-tape verification on up to 1,500 tapes per candidate), then 1,600 updates of
the backbone and 1,600 updates of PAIN-PPO from the same warm start.  The memory built here is checked against
protocol.build_lessons (same entries and targets).  Reported: seconds per phase, number of replays, and the
training-time ratio PAIN-PPO / backbone.

    PYTHONPATH=. python arenas/sepsis_scm/experiments/main_results/timing.py --seeds 34000 --out timing.json
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from collections import defaultdict

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np


def build_pain_memory(R, A, env, agent, pA, seed, n_prop, n_ver, z=1.645, min_n=40):
    """The PAIN memory part of protocol.build_lessons (same calls, same random streams), without the control memories."""
    _, pol720 = agent.policy_mat()
    prop = env.make_tapes(n_prop, seed=[seed, 11], lazy=True)
    rng = np.random.default_rng([seed, 12])
    s0 = rng.choice(R.N_STATES, size=n_prop, p=pA)
    trajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(prop, s0)]
    c = A.collect_events(env, prop, pol720, trajs, 'pain', n_probe=4, seed=seed)
    ver = env.make_tapes(n_ver, seed=[seed, 13], lazy=True)
    rng2 = np.random.default_rng([seed, 14])
    s0v = rng2.choice(R.N_STATES, size=n_ver, p=pA)
    vtrajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(ver, s0v)]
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
    cand = A.propose_from_tail(c['events'])
    mem, st = A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol720,
                                        n_max=1500, z=z, seed=seed, min_n=min_n)
    return mem, int(c['n_cf_replays'] + st['n_replays'])


def one_seed(seed, n2=1600, warm=400, n_eps=256, n_prop=12000, n_ver=100000, lam=0.25):
    import torch
    torch.set_num_threads(1)
    import arenas.sepsis_scm.protocol as R
    import arenas.sepsis_scm.arms as A
    env = R.SepsisSCM(lam=lam)
    pA, pB, pAll = R.init_dists()
    out = dict(seed=seed)
    t = time.perf_counter()
    base = R.NeuralPPOPain(env, seed=seed, arm='none')
    for u in range(warm):
        base.update(u, n_eps, p_init=pAll)
    out['secs_warm'] = time.perf_counter() - t
    w_state = copy.deepcopy(base.net.state_dict())
    o_state = copy.deepcopy(base.opt.state_dict())
    t = time.perf_counter()
    mem, n_replays = build_pain_memory(R, A, env, base, pAll, seed, n_prop, n_ver)
    out['secs_memory'] = time.perf_counter() - t
    out['n_replays'] = n_replays
    t = time.perf_counter()
    mem_ref = R.build_lessons(env, base, pAll, seed, n_prop, n_ver)[0]
    out['secs_build_lessons_with_controls'] = time.perf_counter() - t
    out['memory_matches_build_lessons'] = (sorted(mem) == sorted(mem_ref) and all(
        np.array_equal(mem[k]['ax_target'], mem_ref[k]['ax_target']) for k in mem))
    out['n_entries'] = len(mem)
    for arm in ('none', 'pain'):
        ag = R.NeuralPPOPain(env, seed=seed, arm=arm, spill_w=(5.0 if arm != 'none' else 0.0))
        ag.net.load_state_dict(copy.deepcopy(w_state))
        ag.opt.load_state_dict(copy.deepcopy(o_state))
        ag.mem = copy.deepcopy(mem_ref) if arm != 'none' else {}
        ag.snapshot()
        t = time.perf_counter()
        for u in range(n2):
            ag.update(1000 + u, n_eps, p_init=pAll)
        out['secs_train_' + arm] = time.perf_counter() - t
        out['return_' + arm] = R.eval_family(env, ag, pAll, seed)['mean_return']
    out['train_ratio_pain_over_backbone'] = out['secs_train_pain'] / out['secs_train_none']
    out['versions'] = dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                           machine=platform.machine())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='34000', help='comma-separated seeds')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rows = []
    for s in [int(x) for x in a.seeds.split(',')]:
        r = one_seed(s)
        rows.append(r)
        print(json.dumps(r), flush=True)
    summ = {k: float(np.median([r[k] for r in rows])) for k in
            ('secs_warm', 'secs_memory', 'secs_build_lessons_with_controls', 'secs_train_none', 'secs_train_pain',
             'train_ratio_pain_over_backbone', 'n_replays')}
    print('median over seeds:', json.dumps(summ))
    if a.out:
        json.dump(dict(runs=rows, median=summ), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    sys.path.insert(0, os.getcwd())
    main()
