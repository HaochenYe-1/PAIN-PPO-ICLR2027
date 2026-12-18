# -*- coding: utf-8 -*-
"""Entrywise check of the memory-loss bound on the sepsis retention fork.

For every seed, fork fraction f and valid stored entry j of the fixed fork memory:
  m_j      retention target (verified-action-set probability at the common fork policy, stored in the fork checkpoint)
  pS_j     verified-action-set probability of the PAIN-PPO fork run's terminal policy
  viol_j   [psi_j]_+ = max(m_j - pS_j, 0)
  a_j      w_j / sum_k w_k (all stored entries), the entry's coefficient in the memory loss
  L_P      sum_j a_j viol_j^2, and the bound viol_j <= sqrt(L_P / a_j)
Exact arithmetic on the stored policies; the single sampled check evaluates each terminal policy on the 1,500 evaluation
episodes and must reproduce the end of the stored training curve bit for bit.

Inputs (read only):
  --fork-points  fork_<seed>.pt (memory with targets m) and fork_<seed>.json (warm evaluations, ps_fork)
  --fork-runs    the retention fork runs after the fork (terminal policy and training curve per seed and fraction)
  --formation    formation_<seed>.json of the independent_q formation stage (memory re-formed before any teaching)

    python -m arenas.sepsis_scm.experiments.theorem_check.compute --fork-points <dir> --fork-runs <dir> \
        --formation <dir> --out <dir> --workers 4
"""
import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
SEEDS = list(range(51000, 51024))
FS = (1.0, 0.1, 0.02, 0.0)
USE_THRESH = 0.05       # NeuralPPOPain.use_thresh (default)
MEM_FIELDS = ('ax_target', 'k_ax', 'r_dir', 'eff_ax', 'k_tapes', 'raw_states', 'rel_calc', 'clarity', 'eff',
              'rel', 'weight_rel', 'weight_peff', 'weight')
RUN_NAME = 'B_{seed}_f{f}_pain1_r0.05.json'           # PAIN-PPO fork run (rho_P = 0.05) per seed and fraction
END_POLICY = ('run', 'pm_end')                       # field path of the terminal policy matrix in a fork run file


def _imports():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from arenas.sepsis_scm.experiments.independent_q import exact_gain as E
    return E


def mask_of(E, T):
    T = np.asarray(T)
    return np.array([np.all(E.BITS[a][T >= 0] == T[T >= 0]) for a in range(8)])


def valid_entries(E, mem):
    """Same filter as ForkPain._teach_grad: mask neither all-true nor all-false, rel > use_thresh."""
    out = {}
    for k, m in mem.items():
        ok = mask_of(E, m['ax_target'])
        if ok.all() or not ok.any():
            continue
        if float(m.get('rel', 1.0)) <= USE_THRESH:
            continue
        out[int(k)] = dict(ok=ok, T=np.asarray(m['ax_target']).astype(int), m=float(m['m']),
                           w=float(m.get('weight', m.get('rel', 1.0))))
    return out


def retention(pm_p, mem_v, a_all):
    """Entrywise violations of the terminal policy pm_p (144x8) against the stored targets, and the loss bound."""
    pmp64 = pm_p.astype(np.float64)
    keys = sorted(mem_v)
    viol, a_j, Sp = {}, {}, {}
    for k in keys:
        e = mem_v[k]
        Sp[k] = float(pmp64[k][e['ok']].sum())
        a_j[k] = e['w'] / a_all
        viol[k] = max(e['m'] - Sp[k], 0.0)
    LP = float(sum(a_j[k] * viol[k] ** 2 for k in keys))
    U = float(np.sqrt(LP))
    W_valid = sum(mem_v[k]['w'] for k in keys)
    LP_code = float(sum(mem_v[k]['w'] * viol[k] ** 2 for k in keys) / W_valid) if keys else 0.0
    rows = []
    for k in keys:
        e = mem_v[k]
        bound_ok = viol[k] <= U / np.sqrt(a_j[k]) + 1e-12
        rows.append(dict(key=int(k), T=e['T'].tolist(), S=np.flatnonzero(e['ok']).tolist(), m=e['m'], w=e['w'], a=a_j[k],
                         pS_p=Sp[k], viol=viol[k], bound=U / np.sqrt(a_j[k]), bound_holds=bool(bound_ok)))
    return dict(LP=LP, U=U, LP_code=LP_code, W_valid=W_valid, a_all=a_all, entries=rows)


def seed_task(args):
    seed, fork_points, fork_runs, formation, out = args
    import torch
    torch.set_num_threads(1)
    E = _imports()
    from arenas.sepsis_scm.protocol import init_dists, eval_pm
    t0 = time.time()
    env = E.SepsisSCM(lam=E.LAM)
    pA, pB, p0 = init_dists()
    checks = {}
    # ── inputs
    ck = torch.load(os.path.join(fork_points, f'fork_{seed}.pt'), weights_only=False)
    mem = {int(k): v for k, v in ck['mem'].items()}
    F = json.load(open(os.path.join(formation, f'formation_{seed}.json')))
    fmem = {int(k): v for k, v in F['mem'].items()}
    fj = json.load(open(os.path.join(fork_points, f'fork_{seed}.json')))
    # the fork memory is the memory re-formed before any teaching; its targets are the stored fork probabilities
    mism = []
    if sorted(mem) != sorted(fmem):
        mism.append('keys')
    else:
        for k in mem:
            for fld in MEM_FIELDS:
                a = np.asarray(mem[k].get(fld), dtype=float); b = np.asarray(fmem[k].get(fld), dtype=float)
                if a.shape != b.shape or not np.array_equal(a, b):
                    mism.append([k, fld])
    ps_fork = {int(k): float(v) for k, v in fj['ps_fork'].items()}
    m_eq = sorted(ps_fork) == sorted(k for k in mem if 'm' in mem[k]) and all(float(mem[k]['m']) == ps_fork[k] for k in ps_fork)
    warm_eq = (fj['warm_A'] == F['warm_A']) and (fj['warm_B'] == F['warm_B'])
    checks['inputs'] = dict(mem_field_mismatch=mism, m_equals_ps_fork=bool(m_eq), warm_equal=bool(warm_eq),
                            n_mem=len(mem), pass_=bool(not mism and m_eq and warm_eq))
    mem_v = valid_entries(E, mem)
    a_all = float(sum(float(m.get('weight', m.get('rel', 1.0))) for m in mem.values()))
    res = dict(seed=seed, checks=checks, n_mem=len(mem), n_valid=len(mem_v), a_all=a_all, cells={})
    for f in FS:
        bp = json.load(open(os.path.join(fork_runs, RUN_NAME.format(seed=seed, f=f))))
        pm_p = np.array(bp[END_POLICY[0]][END_POLICY[1]], dtype=np.float32)
        # terminal policy reproduces the end of the stored curve (sampled: 1,500 episodes, same tapes/starts as
        # eval_family) and the stored mean verified-action-set probability
        A_mc, _ = eval_pm(env, pm_p, pA, seed)
        end = dict(A_mc=A_mc, A_curve=bp['curve'][-1]['A'], equal=bool(A_mc == bp['curve'][-1]['A']),
                   u_end=int(bp['curve'][-1]['u']))
        ps_list = []
        for k in sorted(mem):                                          # same filter / float32 sum as lesson_ps
            okm = mask_of(E, mem[k]['ax_target'])
            if okm.all() or not okm.any():
                continue
            ps_list.append(float(pm_p[k][okm].sum()))
        end['pS_mean'] = float(np.mean(ps_list)); end['pS_curve'] = bp['curve'][-1]['pS']
        end['pS_ok'] = bool(abs(end['pS_mean'] - end['pS_curve']) <= 1e-6)
        cell = dict(end_check=end)
        cell.update(retention(pm_p, mem_v, a_all))
        res['cells'][str(f)] = cell
    res['secs'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(E.jsonable(res), open(os.path.join(out, f'seed_{seed}.json'), 'w'))
    return seed, res['secs']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fork-points', required=True)
    ap.add_argument('--fork-runs', required=True)
    ap.add_argument('--formation', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='51000-51023')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    import multiprocessing as mp
    lo, hi = a.seeds.split('-')
    seeds = list(range(int(lo), int(hi) + 1))
    print(f'[theorem_check] {len(seeds)} seeds, workers {min(a.workers, 4)}', flush=True)
    with mp.get_context('spawn').Pool(min(a.workers, 4), maxtasksperchild=1) as p:
        for s, secs in p.imap_unordered(seed_task, [(s, a.fork_points, a.fork_runs, a.formation, a.out) for s in seeds]):
            print(f'  seed {s} done ({secs:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
