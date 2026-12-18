# -*- coding: utf-8 -*-
"""Retention fork (one task per process).

stage A (fork_A, once per seed): warm start on family A, build the verified memory on family A, learn the corrections
  jointly with PPO for n_co updates (PAIN-PPO, one-sided margin, cap rho_co), then save the fork point: weights,
  optimiser state, memory with m_j = p_S of each entry at the fork.
stage B (fork_B, one task per seed, share f, group, rho): from the fork point, train on family B only for n2 updates;
  samples at the stored states are kept in the PPO batch with probability f; every 100 updates the returns on
  families A and B and the probability of the verified side at the stored states are measured.
  Groups: arenas.sepsis_scm.fork.ARM_CFG (none, pain1, replay, replay2).
Continual-learning baselines (fork_B_cl): EWC and A-GEM on the none group, arenas.sepsis_scm.fork_cl.stage_B_cl.
Telemetry = main_results.lib.TelMixin (read-only wrapper around _arbitrate).
"""
import copy
import os
import time

import numpy as np

from arenas.sepsis_scm.experiments.main_results.lib import jsonable, wrap, sha, setup_torch

FORK_C = dict(lam=0.25, warm=400, n_co=400, rho_co=0.05, eta_co=0.5, n2=1600, every=100, n_eps=256,
              n_prop=12000, n_ver=100000, lr=3e-3)


def fork_A(seed, out):
    """stage A: build and save the fork point of one seed (fork_<seed>.pt and fork_<seed>.json in `out`)."""
    torch = setup_torch()
    import json
    from arenas.sepsis_scm.scm import SepsisSCM
    from arenas.sepsis_scm.protocol import init_dists, build_lessons, eval_family
    from arenas.sepsis_scm.neural import NeuralPPOPain
    from arenas.sepsis_scm.fork import ForkPain, lesson_ps
    c = FORK_C
    t0 = time.time()
    env = SepsisSCM(lam=c['lam']); pA, pB, _ = init_dists()
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=c['lr'])
    for u in range(c['warm']):
        base.update(u, c['n_eps'], p_init=pA)
    warm_A = eval_family(env, base, pA, seed)['mean_return']; warm_B = eval_family(env, base, pB, seed)['mean_return']
    mem = build_lessons(env, base, pA, seed, c['n_prop'], c['n_ver'])[0]
    for m in mem.values():
        m['rel'] = float(m.get('rel_calc', 1.0)); m['weight'] = m['rel']
    co = wrap(ForkPain)(env, seed=seed, arm='pain', lr=c['lr'], rho_P=c['rho_co'], spill_w=0.0,
                        teach_on=True, eta_teach=c['eta_co'])
    co._tel_init()
    co.margin_mode = 'one'
    co.net.load_state_dict(copy.deepcopy(base.net.state_dict())); co.opt.load_state_dict(copy.deepcopy(base.opt.state_dict()))
    co.mem = copy.deepcopy(mem); co.mem_frozen = True; co.snapshot()
    ps_warm, _ = lesson_ps(co, co.mem)
    for u in range(c['n_co']):
        co.update(5000 + u, c['n_eps'], p_init=pA)
    ps_fork, viol_fork = lesson_ps(co, co.mem)
    for k, v in ps_fork.items():
        co.mem[k]['m'] = v
    fork_A_ = eval_family(env, co, pA, seed)['mean_return']; fork_B = eval_family(env, co, pB, seed)['mean_return']
    os.makedirs(out, exist_ok=True)
    torch.save({'net': co.net.state_dict(), 'opt': co.opt.state_dict(), 'mem': co.mem, 'cfg': dict(c)},
               os.path.join(out, f'fork_{seed}.pt'))
    dg = co.diag
    gt = np.array([d['g_teach'] for d in dg])
    meta = dict(seed=seed, n_lesson=len(mem), n_valid=len(ps_fork), warm_A=warm_A, warm_B=warm_B,
                fork_A=fork_A_, fork_B=fork_B,
                ps_warm_median=float(np.median(list(ps_warm.values()))) if ps_warm else None,
                ps_fork_median=float(np.median(list(ps_fork.values()))) if ps_fork else None,
                ps_warm_mean=float(np.mean(list(ps_warm.values()))) if ps_warm else None,
                ps_fork_mean=float(np.mean(list(ps_fork.values()))) if ps_fork else None,
                viol_fork=viol_fork, ps_fork=ps_fork, teach_fire=float((gt > 0).mean()) if len(gt) else 0.0,
                R_P=float(dg[-1].get('R_P', 0.0)) if dg else 0.0, tel=co.tel_summary(),
                net_sha=sha([v.detach().numpy() for v in co.net.state_dict().values()]),
                flags=dict(rho_P=float(co.rho_P)),
                secs=time.time() - t0, versions=dict(torch=torch.__version__, numpy=np.__version__))
    json.dump(jsonable(meta), open(os.path.join(out, f'fork_{seed}.json'), 'w'), indent=1)
    return meta


def fork_B(seed, f, grp, rho, fork_dir):
    """stage B of one (seed, f, group, rho) from fork_dir/fork_<seed>.pt."""
    torch = setup_torch()
    from arenas.sepsis_scm.scm import SepsisSCM
    from arenas.sepsis_scm.protocol import init_dists, eval_family
    from arenas.sepsis_scm.fork import lesson_ps, ForkPain, ARM_CFG
    c = FORK_C
    t0 = time.time()
    env = SepsisSCM(lam=c['lam']); pA, pB, _ = init_dists()
    ck = torch.load(os.path.join(fork_dir, f'fork_{seed}.pt'), weights_only=False)
    arm, mmode, teach = ARM_CFG[grp]
    use_mem = grp != 'none'
    ag = wrap(ForkPain)(env, seed=seed, arm=arm, lr=c['lr'], rho_P=rho, spill_w=0.0,
                        teach_on=teach)
    ag._tel_init()
    ag.margin_mode = mmode or 'one'
    ag.net.load_state_dict(ck['net']); ag.opt.load_state_dict(ck['opt'])
    ag.mem = copy.deepcopy(ck['mem']) if use_mem else {}
    ag.mem_frozen = True; ag.snapshot()
    ref = ck['mem']
    keyset = {int(k) for k in lesson_ps(ag, ref)[0]}
    ag.drop_keys = frozenset(keyset); ag.keep_frac = float(f)
    p = pB
    curve = []

    def point(u):
        ps, vr = lesson_ps(ag, ref)
        v = list(ps.values())
        curve.append(dict(u=u, A=eval_family(env, ag, pA, seed)['mean_return'], B=eval_family(env, ag, pB, seed)['mean_return'],
                          pS=float(np.mean(v)) if v else float('nan'), pS_med=float(np.median(v)) if v else float('nan'),
                          viol=vr, visits_raw=int(ag.n_lesson_raw), visits_kept=int(ag.n_lesson_kept)))
    point(0)
    for u in range(c['n2']):
        ag.update(10000 + u, c['n_eps'], p_init=p)
        if (u + 1) % c['every'] == 0:
            point(u + 1)
    dg = ag.diag
    gA = np.array([d['gA'] for d in dg]); gt = np.array([d['g_teach'] for d in dg])
    res = dict(seed=seed, f=f, grp=grp, rho=rho, curve=curve,
               teach_fire=float((gt > 0).mean()),
               teach_over_gA=float(np.median(gt / np.maximum(gA, 1e-9))), secs=time.time() - t0)
    pm_end, _ = ag.policy_mat()
    res['run'] = dict(fork_dir=os.path.basename(os.path.normpath(fork_dir)),
                      flags=dict(cls=type(ag).__name__, teach_on=bool(ag.teach_on), rho_P=float(ag.rho_P),
                                 spill_w=float(ag.spill_w), margin_mode=ag.margin_mode, n_mem=len(ag.mem)),
                      tel=ag.tel_summary(), R_P_last=float(dg[-1].get('R_P', 0.0)) if dg else 0.0,
                      pm_end=pm_end.astype(float).tolist() if grp in ('none', 'pain1') else None,
                      versions=dict(torch=torch.__version__, numpy=np.__version__))
    return res


def fork_B_cl(seed, f, grp, hp, out, fork_dir):
    """EWC (grp 'ewc', hp = lambda) or A-GEM (grp 'agem', hp = memory size) on the none group of stage B."""
    setup_torch()
    from arenas.sepsis_scm.fork_cl import stage_B_cl
    c = dict(lam=FORK_C['lam'], n2=FORK_C['n2'], every=FORK_C['every'], n_eps=FORK_C['n_eps'], lr=FORK_C['lr'],
             out=out, fork_dir=fork_dir, data_eps=1024, mem_size=2048, mem_batch=256)
    os.makedirs(out, exist_ok=True)
    return stage_B_cl((seed, f, grp, hp, c))
