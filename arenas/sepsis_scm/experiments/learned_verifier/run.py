# -*- coding: utf-8 -*-
"""A fitted model as the verifier: end-to-end runs under the final algorithm.

Sepsis evidence-budget segment (seeds 40000-40015, lambda 0.25, warm start from warm.py), three verifiers
  exact           exact replay on the recorded realization
  cov1_100000     fitted SCM on 100,000 episodes logged under uniformly random treatments
  paired_100000   fitted SCM on 100,000 episodes with paired random deviations from the warm policy's action
plus the backbone ('none'). Each verifier forms its memory (formation.py), then NeuralPPOPain trains 1,600 updates
from the warm start with that memory (rho_P = 0.05, anchor weight 5) and is evaluated on the true simulator.

usage: python run.py --seeds 40000-40015 --workers 8 --out <dir>      (<dir>/warm from warm.py)
"""
import argparse
import copy
import gc
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

from arenas.sepsis_scm.experiments.learned_verifier import formation as E

PLANS = {
    'full': [('none', ['none']), ('exact', ['final']), ('cov1_100000', ['final']), ('paired_100000', ['final'])],
}


def fpath(out, ver, mode, seed):
    return os.path.join(out, 'arms', f'{ver}_{seed}.json')


def _train2(RN, L, R, env, pAll, seed, ck, mode, mem, mem_exact):
    """Backbone ('none') or PAIN-PPO ('final') from the warm start, 1,600 updates, telemetry read through TelMixin."""
    from arenas.sepsis_scm.experiments.main_results import lib as T
    from arenas.sepsis_scm.neural import NeuralPPOPain
    full = mode != 'none'
    Cls = T.wrap(NeuralPPOPain)
    ag = Cls(env, seed=seed, arm=('pain' if full else 'none'), lr=RN.LR, arch=RN.ARCH,
             spill_w=(RN.SPILL if full else 0.0), rho_P=RN.RHO)
    ag._tel_init()
    ag.net.load_state_dict(copy.deepcopy(ck['net']))
    ag.opt.load_state_dict(copy.deepcopy(ck['opt']))
    if full:
        ag.mem = copy.deepcopy(mem)
    ag.snapshot()
    ckp = {}
    for u in range(RN.N2):
        ag.update(1000 + u, RN.NEPS, p_init=pAll)
        if (u + 1) in (400, 800, 1600):
            ckp[u + 1] = R.eval_family(env, ag, pAll, seed)['mean_return']
    e = R.eval_family(env, ag, pAll, seed, label=True)
    dg = ag.diag[-200:]
    first_teach = next((i for i, d in enumerate(ag.diag) if d.get('g_teach', 0) > 0), -1)
    last_teach = max([i for i, d in enumerate(ag.diag) if d.get('g_teach', 0) > 0] or [-1])
    out = {
        'eval': e, 'pS_own': R.pS_of(ag, mem) if mem else float('nan'),
        'pS_exact': R.pS_of(ag, mem_exact) if mem_exact else float('nan'), 'ckpt': ckp,
        'teach_batches': int(sum(1 for d in ag.diag if d.get('g_teach', 0) > 0)),
        'first_teach': first_teach, 'last_teach': last_teach,
        'teach_over_gA': float(np.median([d['g_teach'] / max(d['gA'], 1e-9) for d in dg])),
        'R_P': float(np.median([d.get('R_P', 0) for d in dg])),
        'F_P': float(np.median([d.get('F_P', 0) for d in dg])),
        'cos_med': float(np.median([d.get('cos', 0) for d in dg])),
        'cap_bind_frac': float(np.mean([1.0 if (d.get('gP_raw', 0) * ag.alpha_teach > d.get('g_teach', 0) * (1 + 1e-9)
                                                and d.get('g_teach', 0) > 0) else 0.0 for d in ag.diag]))}
    # read-only telemetry of the correction channel
    out['extra'] = dict(
        tel=ag.tel_summary(),
        fp_pos_frac_diag=float(np.mean([1.0 if d.get('F_P', 0) > 0 else 0.0 for d in ag.diag])) if ag.diag else float('nan'),
        n_diag=len(ag.diag),
        flags=dict(cls=type(ag).__name__, mro=[c.__name__ for c in type(ag).__mro__][:4], mode=mode,
                   rho_P=float(ag.rho_P), alpha_teach=float(ag.alpha_teach), spill_w=float(ag.spill_w),
                   eta_teach=float(ag.eta_teach), n_mem=len(ag.mem)))
    return out


def task(args):
    seed, out, plan = args
    RN, X, L, R = E._ctx(seed)
    T0 = time.time()
    env, pAll, base, pol, ck = RN._load_warm(L, R, seed, out)
    S = None
    msgs = []
    for ver, modes in plan:
        todo = [m for m in modes if not os.path.exists(fpath(out, ver, m, seed))]
        if not todo:
            continue
        t_ver = time.time()
        fo = None
        if ver == 'none':
            mem = {}
        else:
            if S is None:
                S = E.SeedState(L, X, env, pAll, seed, pol, RN.NPROP, RN.NVER)
            if ver == 'exact':
                mem = S.mem_e
                fo = dict(source='SeedState.mem_e (true law, exact replay)', tel=S.tel_e, secs=S.secs_exact,
                          secs_pools=S.secs_pools)
            else:
                mem, fo = E.formation_scored(S, ver)
        secs_form = time.time() - t_ver
        for mode in todo:
            t0 = time.time()
            res = dict(seed=seed, verifier=ver, mode=mode, lam=L.LAM,
                       protocol=dict(warm=RN.WARM, n2=RN.N2, n_prop=RN.NPROP, n_ver=RN.NVER, rho=RN.RHO, spill=RN.SPILL),
                       n_lesson=len(mem), mem=L.mem_summary(mem),
                       n_lesson_exact=(len(S.mem_e) if S is not None else None),
                       formation=fo, secs_form=secs_form)
            mex = S.mem_e if (S is not None and ver != 'none') else {}
            res['train'] = _train2(RN, L, R, env, pAll, seed, ck, mode, mem, mex)
            res['secs_train'] = time.time() - t0
            import torch as _t
            res['versions'] = dict(torch=_t.__version__, numpy=np.__version__, python=sys.version.split()[0])
            fp = fpath(out, ver, mode, seed)
            json.dump(RN.jsonable(res), open(fp + '.tmp', 'w'))
            os.replace(fp + '.tmp', fp)
            ev = res['train']['eval']
            tel = res['train']['extra']['tel']
            print(f"  [run] {ver:14s} {mode:6s} seed={seed} lessons={len(mem):3d} ret={ev['mean_return']:+.4f} "
                  f"teach={res['train']['teach_batches']} "
                  f"share_max/cap={tel.get('share_over_cap_max', 0):.7f} ({res['secs_train']:.0f}s)", flush=True)
            msgs.append(f'{ver}/{mode}')
        del mem
        gc.collect()
    return f'[task] seed={seed} done {len(msgs)}: {" ".join(msgs)} ({time.time() - T0:.0f}s)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='40000')
    ap.add_argument('--plan', choices=list(PLANS), default='full')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for d in ('arms', 'logs'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    seeds = E.seeds_of(a.seeds)
    tasks = [(s, a.out, PLANS[a.plan]) for s in seeds]
    print(f'[start] plan={a.plan} {len(tasks)} tasks workers={a.workers} {time.strftime("%F %T")} pid={os.getpid()}', flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('spawn').Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as p:
        for msg in p.imap_unordered(task, tasks):
            print(msg, f'[{time.time() - t0:.0f}s]', flush=True)
    print(f'[done] plan={a.plan} {time.time() - t0:.0f}s {time.strftime("%F %T")}', flush=True)


if __name__ == '__main__':
    main()
