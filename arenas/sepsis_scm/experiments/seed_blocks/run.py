# -*- coding: utf-8 -*-
"""Seed blocks of the sepsis simulator run with the final PAIN-PPO update (teaching gradient capped at rho * ||g_A||).

Blocks (one directory each under results/seed_blocks/):
  reference     seeds 40000-40015, rho 0.05: the standard-budget row of the evidence-budget follow-up
  calibration   seeds 60000-60019, rho in {0.05, 0.1, 0.25, 0.5, 1}: the rule that selects rho
  confirmation  seeds 60100-60119, rho 0.05 (the value the rule selects): fresh confirmation block

Tasks (CPU, single-threaded torch / BLAS, spawn pool, one process per task; outputs only under --out):
  warm:<seed>          warm start, 400 PPO updates from scratch      -> <out>/warm/warm_<seed>.{pt,json}
  backbone:<seed>      PPO for 1,600 further updates from the warm start -> <out>/none_<seed>.json
  pain:<seed>:<rho>    memory built once on the warm policy, then 1,600 PAIN-PPO updates with cap rho
                                                                      -> <out>/pain_r<rho>_<seed>.json
The warm start must exist before backbone / pain tasks of the same seed run (run.sh runs warm tasks first).

Per-call telemetry of the pain arm (key 'tel'): for every arbitration call with a correction gradient, the
teaching share ||g_teach|| / ||g_A|| and whether the cap bound (||alpha g_P|| > rho ||g_A||). Per-update
telemetry ('traj') is read from the last minibatch of each update, as the agent's diag stores it.

usage: python -m arenas.sepsis_scm.experiments.seed_blocks.run --tasks warm:60100,backbone:60100,pain:60100:0.05 \
           --workers 3 --out results/seed_blocks/confirmation
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LAM, NEPS, SPILL, LR, ARCH = 0.25, 256, 5.0, 3e-3, 'mlp64'
WARM, N2, NPROP, NVER = 400, 1600, 12000, 100000
TOL = 1e-5
MAX_W = 32


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _dump(fp, res):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(jsonable(res), open(fp + '.tmp', 'w'))
    os.replace(fp + '.tmp', fp)


def _setup():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from arenas.sepsis_scm import protocol as R
    return torch, R


class ShareMixin(object):
    """Read-only telemetry around _arbitrate: per call with g_P, the teaching share and whether the cap bound.
    Returns exactly what the wrapped _arbitrate returns."""

    def _share_init(self):
        self.tel = dict(n_arb=0, n_bound=0, n_teach=0, n_over=0, max_bound_dev=0.0, max_ratio=0.0)
        self.tel_share = []
        self.tel_bound = []

    def _arbitrate(self, gA, gP):
        out, d = super(ShareMixin, self)._arbitrate(gA, gP)
        if gP is None:
            return out, d
        if not hasattr(self, 'tel'):
            self._share_init()
        na = float(gA.norm())
        ngt = float((self.alpha_teach * gP).norm())
        cap = self.rho_P * na
        share = d['g_teach'] / na if na > 0 else 0.0
        bound = ngt > cap
        c = self.tel
        c['n_arb'] += 1
        c['n_bound'] += int(bound)
        c['n_teach'] += int(d['g_teach'] > 0)
        if self.rho_P > 0:
            r = share / self.rho_P
            c['max_ratio'] = max(c['max_ratio'], r)
            c['n_over'] += int(share > self.rho_P * (1 + TOL))
            if bound:
                c['max_bound_dev'] = max(c['max_bound_dev'], abs(r - 1.0))
        else:
            c['n_over'] += int(share > 0)
        self.tel_share.append(float(share))
        self.tel_bound.append(int(bound))
        return out, d


def task_warm(seed, out):
    torch, R = _setup()
    t0 = time.time()
    env = R.SepsisSCM(lam=LAM)
    pA, pB, pAll = R.init_dists()
    base = R.NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH)
    for u in range(WARM):
        base.update(u, NEPS, p_init=pAll)
    os.makedirs(os.path.join(out, 'warm'), exist_ok=True)
    torch.save({'net': base.net.state_dict(), 'opt': base.opt.state_dict()},
               os.path.join(out, 'warm', f'warm_{seed}.pt'))
    _, pol = base.policy_mat()
    we = R.eval_family(env, base, pAll, seed)
    res = dict(seed=seed, pol_hash=_h(pol), warm_eval=we, secs=time.time() - t0)
    json.dump(jsonable(res), open(os.path.join(out, 'warm', f'warm_{seed}.json'), 'w'))
    return f"[warm] seed={seed} pol={res['pol_hash']} warm_eval={we['mean_return']:+.4f} ({res['secs']:.0f}s)"


def _load_warm(R, seed, warm_dir):
    import torch
    env = R.SepsisSCM(lam=LAM)
    pA, pB, pAll = R.init_dists()
    ck = torch.load(os.path.join(warm_dir, 'warm', f'warm_{seed}.pt'), weights_only=False)
    base = R.NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH)
    base.net.load_state_dict(ck['net'])
    base.opt.load_state_dict(ck['opt'])
    meta = json.load(open(os.path.join(warm_dir, 'warm', f'warm_{seed}.json')))
    _, pol = base.policy_mat()
    assert _h(pol) == meta['pol_hash'], 'warm policy hash mismatch'
    return env, pAll, base, pol, ck


def _traj(diag, alpha):
    """per-update telemetry (last minibatch of each update, as ag.diag stores it)"""
    gA = np.array([d['gA'] for d in diag])
    gt = np.array([d.get('g_teach', 0.0) for d in diag])
    gP = np.array([d.get('gP_raw', 0.0) for d in diag])
    bind = (gP * alpha > gt * (1 + 1e-9)) & (gt > 0)
    return dict(R_P=[d.get('R_P', 0.0) for d in diag], F_P=[d.get('F_P', 0.0) for d in diag],
                share=(gt / np.maximum(gA, 1e-9)).tolist(), bind=bind.astype(int).tolist(),
                cos=[d.get('cos', 0.0) for d in diag])


def _make(R, env, seed, rho, arm):
    if arm == 'none':
        return R.NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH, spill_w=0.0, rho_P=rho)
    cls = type('ShareNeuralPPOPain', (ShareMixin, R.NeuralPPOPain), {})
    ag = cls(env, seed=seed, arm='pain', lr=LR, arch=ARCH, spill_w=SPILL, rho_P=rho)
    ag._share_init()
    return ag


def _train(R, env, pAll, seed, ck, rho, arm, mem):
    ag = _make(R, env, seed, rho, arm)
    ag.net.load_state_dict(copy.deepcopy(ck['net']))
    ag.opt.load_state_dict(copy.deepcopy(ck['opt']))
    ag.mem = copy.deepcopy(mem)
    ag.snapshot()
    ckp = {}
    for u in range(N2):
        ag.update(1000 + u, NEPS, p_init=pAll)
        if (u + 1) in (400, 800, 1600):
            ckp[u + 1] = R.eval_family(env, ag, pAll, seed)['mean_return']
    e = R.eval_family(env, ag, pAll, seed, label=True)
    dg = ag.diag[-200:]
    first_teach = next((i for i, d in enumerate(ag.diag) if d.get('g_teach', 0) > 0), -1)
    last_teach = max([i for i, d in enumerate(ag.diag) if d.get('g_teach', 0) > 0] or [-1])
    train = {
        'eval': e, 'pS_own': R.pS_of(ag, mem) if mem else float('nan'),
        'pS_exact': R.pS_of(ag, mem) if mem else float('nan'), 'ckpt': ckp,
        'teach_batches': int(sum(1 for d in ag.diag if d.get('g_teach', 0) > 0)),
        'first_teach': first_teach, 'last_teach': last_teach,
        'teach_over_gA': float(np.median([d['g_teach'] / max(d['gA'], 1e-9) for d in dg])),
        'R_P': float(np.median([d.get('R_P', 0) for d in dg])),
        'F_P': float(np.median([d.get('F_P', 0) for d in dg])),
        'cos_med': float(np.median([d.get('cos', 0) for d in dg])),
        'cap_bind_frac': float(np.mean([1.0 if (d.get('gP_raw', 0) * ag.alpha_teach > d.get('g_teach', 0) * (1 + 1e-9)
                                                and d.get('g_teach', 0) > 0) else 0.0 for d in ag.diag]))}
    flags = dict(rho_P=float(ag.rho_P), alpha_teach=float(ag.alpha_teach), spill_w=float(ag.spill_w),
                 eta_teach=float(ag.eta_teach))
    tel = dict(counters=dict(getattr(ag, 'tel', {})), share=list(getattr(ag, 'tel_share', [])),
               bound=list(getattr(ag, 'tel_bound', [])))
    return train, _traj(ag.diag, ag.alpha_teach), flags, tel


def task_backbone(seed, out):
    torch, R = _setup()
    fp = os.path.join(out, f'none_{seed}.json')
    if os.path.exists(fp):
        return f'[backbone] {seed} exists'
    T0 = time.time()
    env, pAll, base, pol, ck = _load_warm(R, seed, out)
    res = dict(seed=seed, arm='none', lam=LAM, protocol=dict(warm=WARM, n2=N2, n_prop=NPROP, n_ver=NVER))
    res['n_lesson'] = 0
    t0 = time.time()
    res['train'] = _train(R, env, pAll, seed, ck, 0.05, 'none', {})[0]
    res['secs_train'] = time.time() - t0
    res['secs'] = time.time() - T0
    _dump(fp, res)
    return f"[backbone] seed={seed} ret={res['train']['eval']['mean_return']:+.4f} ({res['secs']:.0f}s)"


def task_pain(seed, rho, out):
    torch, R = _setup()
    fp = os.path.join(out, f'pain_r{rho:g}_{seed}.json')
    if os.path.exists(fp):
        return f'[pain] {os.path.basename(fp)} exists'
    T0 = time.time()
    env, pAll, base, pol, ck = _load_warm(R, seed, out)
    t0 = time.time()
    mem = R.build_lessons(env, base, pAll, seed, NPROP, NVER)[0]
    t_form = time.time() - t0
    t0 = time.time()
    train, traj, flags, tel = _train(R, env, pAll, seed, ck, rho, 'pain', mem)
    from arenas.sepsis_scm.experiments.main_results.lib import mem_summary
    res = dict(seed=seed, arm='pain', rho=rho, flags=flags, lam=LAM,
               protocol=dict(warm=WARM, n2=N2, n_prop=NPROP, n_ver=NVER),
               mem=mem_summary(mem), n_lesson=len(mem),
               R_mem=(float(np.mean([m.get('rel', 1.0) for m in mem.values()])) if mem else 0.0),
               warm_pol_hash=json.load(open(os.path.join(out, 'warm', f'warm_{seed}.json')))['pol_hash'],
               train=train, traj=traj, tel=tel, secs_form=t_form, secs_train=time.time() - t0, secs=time.time() - T0)
    _dump(fp, res)
    c = tel['counters']
    return (f"[pain] r{rho:g} seed={seed} lessons={len(mem):3d} ret={train['eval']['mean_return']:+.4f} "
            f"teach={train['teach_batches']} bound={c.get('n_bound', 0)}/{c.get('n_arb', 0)} ({res['secs']:.0f}s)")


def run_task(t):
    kind, rest, out = t
    if kind == 'warm':
        return task_warm(int(rest[0]), out)
    if kind == 'backbone':
        return task_backbone(int(rest[0]), out)
    return task_pain(int(rest[0]), float(rest[1]), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='comma list, or @file with one task per line')
    ap.add_argument('--workers', type=int, default=MAX_W)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = open(a.tasks[1:]).read().split() if a.tasks.startswith('@') else a.tasks.split(',')
    tasks = []
    for t in items:
        if not t:
            continue
        parts = t.split(':')
        assert len(parts) == {'warm': 2, 'backbone': 2, 'pain': 3}[parts[0]], t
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
