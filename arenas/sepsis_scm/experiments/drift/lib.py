# -*- coding: utf-8 -*-
"""Distribution-shift experiment (one seed per task).

Phase 1: warm start on family A (low-oxygen admissions) and build the verified memory on family A.
Phase 2: every arm continues from the same phase-1 weights and optimiser state and trains on family B
(normal-oxygen admissions) only for n2 updates; the outcome is the return on family A afterwards.
The memory is kept constant during phase 2 (mem_frozen), so the arms compare what each memory teaches across the shift.

Arms (DRIFT_ARMS): arm -> (teach_on, snapshot anchor (spill_w) on, memory source)
  none              PPO backbone
  pain_final        PAIN-PPO with the verified memory
  reh16_final       same update, memory = 16 rehearsal entries (states visited by the phase-1 policy, target = its own action)
  reh512_final      same update, up to 512 rehearsal entries
  anchor_final      same keys, axes and counts as the verified memory, target replaced by the phase-1 policy's modal action
  pain_final_empty  PAIN-PPO with an empty memory (control)
Telemetry = main_results.lib.TelMixin (read-only wrapper around _arbitrate).
Nothing from arenas.sepsis_scm is imported at module import time (spawn workers, one task per process).
"""
import copy
import time

import numpy as np

from arenas.sepsis_scm.experiments.main_results.lib import wrap, mem_summary, setup_torch

# arm -> (teach_on, spill, memory)
DRIFT_ARMS = {
    'none': (False, False, None),
    'pain_final': (True, True, 'cf'),
    'reh16_final': (True, True, 'reh16'),
    'reh512_final': (True, True, 'reh512'),
    'anchor_final': (True, True, 'anchor'),
    'pain_final_empty': (True, True, 'empty'),
}
OWN_U = (100, 300, 400, 800, 1600)


def drift_seed(seed, arms, lam=0.25, warm=400, n2=1600, n_eps=256, n_prop=12000, n_ver=100000, rho_P=0.05,
               spill_w=5.0, lr=3e-3):
    torch = setup_torch()
    from arenas.sepsis_scm.scm import SepsisSCM
    from arenas.sepsis_scm.protocol import init_dists, build_lessons, eval_family, pS_of
    from arenas.sepsis_scm.neural import NeuralPPOPain
    from arenas.sepsis_scm import arms as A_
    t0 = time.time()
    env = SepsisSCM(lam=lam)
    pA, pB, pAll = init_dists()
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=lr)
    for u in range(warm):
        base.update(u, n_eps, p_init=pA)
    w_state = copy.deepcopy(base.net.state_dict())
    o_state = copy.deepcopy(base.opt.state_dict())
    t_form0 = time.time()
    mem_cf = build_lessons(env, base, pA, seed, n_prop, n_ver)[0]
    for m in mem_cf.values():
        m['rel'] = float(m.get('rel_calc', 1.0))
        m['weight'] = m['rel']
    t_form = time.time() - t_form0

    def build_rehearsal(n_items):
        _, pol720 = base.policy_mat()
        tp = env.make_tapes(2000, seed=[seed, 31], lazy=True)
        rg = np.random.default_rng([seed, 32])
        s0 = rg.choice(len(pA), size=2000, p=pA)
        seen = {}
        for t, st in zip(tp, s0):
            tr = env.rollout(t, pol720, start=(0, int(st)))
            for i in range(len(tr['actions'])):
                k = int(A_.state_key(int(tr['states'][i]), 'proj'))
                if k not in seen:
                    seen[k] = int(tr['actions'][i])
        ks = sorted(seen)
        if len(ks) > n_items:
            ks = sorted(rg.choice(np.array(ks), n_items, replace=False).tolist())
        m = {}
        for k in ks:
            m[k] = {'ax_target': A_.BITS[seen[k]].astype(np.int8), 'k_ax': np.full(3, 999, dtype=np.int32),
                    'r_dir': np.ones(3), 'k_tapes': 1, 'raw_states': np.array([k], dtype=np.int64),
                    'rel': 1.0, 'weight': 1.0}
        return m
    need = sorted({{'reh16': 16, 'reh512': 512}[DRIFT_ARMS[a][2]] for a in arms if DRIFT_ARMS[a][2] in ('reh16', 'reh512')})
    mem_reh = {n: build_rehearsal(n) for n in need}

    def build_anchor_cfkeys():
        _, pol720 = base.policy_mat()
        m = {}
        for k, v in mem_cf.items():
            w = copy.deepcopy(v)
            ax = np.asarray(v['ax_target'], dtype=np.int8).copy()
            raws = np.asarray(v['raw_states'], dtype=np.int64)
            P = pol720[raws].mean(0)
            bit1 = np.array([float((P * A_.BITS[:, j]).sum()) for j in range(3)])
            modal = (bit1 > 0.5).astype(np.int8)
            on = ax >= 0
            ax[on] = modal[on]
            w['ax_target'] = ax
            m[k] = w
        return m

    res = {'seed': seed, 'n_lesson': len(mem_cf), 'n_rehearsal': {str(k): len(v) for k, v in mem_reh.items()},
           'phase1_A': eval_family(env, base, pA, seed)['mean_return'],
           'phase1_B': eval_family(env, base, pB, seed)['mean_return'],
           'phase1_pS_A': pS_of(base, mem_cf), 'arms': {}, 'mem_cf': mem_summary(mem_cf), 'secs_form': t_form}
    for arm in arms:
        teach, spill, msrc = DRIFT_ARMS[arm]
        Cls = wrap(NeuralPPOPain)
        ag = Cls(env, seed=seed, arm=('pain' if arm != 'none' else 'none'), lr=lr, rho_P=rho_P,
                 spill_w=(spill_w if spill else 0.0), teach_on=teach)
        ag._tel_init()
        ag.net.load_state_dict(copy.deepcopy(w_state))
        ag.opt.load_state_dict(copy.deepcopy(o_state))
        if msrc == 'anchor':
            ag.mem = build_anchor_cfkeys()
        elif msrc in ('reh16', 'reh512'):
            ag.mem = copy.deepcopy(mem_reh[{'reh16': 16, 'reh512': 512}[msrc]])
        elif msrc == 'cf':
            ag.mem = copy.deepcopy(mem_cf)
        else:
            ag.mem = {}
        ag.mem_frozen = True
        ag.snapshot()
        own_pS0 = pS_of(ag, ag.mem) if ag.mem else 0.0
        _anch = build_anchor_cfkeys() if mem_cf else {}
        pS_anch0 = pS_of(ag, _anch) if _anch else float('nan')
        ck, own_ck = {}, {}
        t1 = time.time()
        for u in range(n2):
            ag.update(1000 + u, n_eps, p_init=pB)
            if (u + 1) in (400, 800, 1600):
                ck[u + 1] = eval_family(env, ag, pA, seed)['mean_return']
            if (u + 1) in OWN_U:
                own_ck[u + 1] = float(pS_of(ag, ag.mem)) if ag.mem else float('nan')
        dg = ag.diag
        gA = np.array([d['gA'] for d in dg])
        gt = np.array([d['g_teach'] for d in dg])
        teach_idx = np.flatnonzero(gt > 0)
        res['arms'][arm] = {
            'A': eval_family(env, ag, pA, seed)['mean_return'],
            'B': eval_family(env, ag, pB, seed)['mean_return'],
            'All': eval_family(env, ag, pAll, seed)['mean_return'],
            'pS_A': pS_of(ag, mem_cf), 'ckptA': ck,
            'teach_over_gA': float(np.median(gt / np.maximum(gA, 1e-9))),
            'n_mem': len(ag.mem),
            'teach_fire': float((gt > 0).mean()),
            'teach_over_gA_fire': (float(np.median((gt / np.maximum(gA, 1e-9))[gt > 0])) if (gt > 0).any() else 0.0),
            'own_pS_before': float(own_pS0), 'own_pS_after': float(pS_of(ag, ag.mem)) if ag.mem else float('nan'),
            'own_pS_ckpt': own_ck,
            'pS_anchor_before': float(pS_anch0),
            'pS_anchor_after': (float(pS_of(ag, _anch)) if _anch else float('nan')),
            'n_teach_calls': int(len(teach_idx)), 'first_teach_call': int(teach_idx[0]) if len(teach_idx) else -1,
            'last_teach_call': int(teach_idx[-1]) if len(teach_idx) else -1,
            'flags': dict(cls=type(ag).__name__, teach_on=bool(ag.teach_on), rho_P=float(ag.rho_P),
                          alpha_teach=float(ag.alpha_teach), spill_w=float(ag.spill_w), eta_teach=float(ag.eta_teach)),
            'tel': ag.tel_summary(), 'secs': time.time() - t1}
    res['secs'] = time.time() - t0
    import torch as _t
    res['versions'] = dict(torch=_t.__version__, numpy=np.__version__)
    return res
