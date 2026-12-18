# -*- coding: utf-8 -*-
"""Memory controls on the main sepsis protocol (one seed per task).

Same seed protocol as main_results.lib.one_seed (warm start on all admissions, memory construction, then n2 updates
per arm from the same weights), with two additions:
  severity_final  the PAIN-PPO update with a severity-only memory (every terminal failure admitted, no verification)
  other backbones the tags relu256 (136,969-parameter ReLU network) and onehot (144-dimensional one-hot input,
                  three times as many updates)
Arms: none (backbone), pain_final (verified memory), severity_final (severity-only memory).
Telemetry = main_results.lib.TelMixin (read-only wrapper around _arbitrate).
"""
import copy
import os
import time

import numpy as np

from arenas.sepsis_scm.experiments.main_results.lib import wrap, mem_summary, setup_torch

_STD = dict(warm=400, n2=1600, n_eps=256, n_prop=12000, n_ver=100000, rho_P=0.05, spill_w=5.0, lr=3e-3, arch='mlp64')
SEG_TAGS = {
    'S1_lam0.25': dict(_STD, lam=0.25, seed0=11000, n=16),
    'S1_lam0.57': dict(_STD, lam=0.57, seed0=11000, n=16),
    'S1_lam0.81': dict(_STD, lam=0.81, seed0=11000, n=16),
    'S2': dict(_STD, lam=0.25, seed0=13000, n=16),
    'relu256': dict(_STD, lam=0.25, seed0=16000, n=12, arch='relu256'),
    'onehot': dict(_STD, lam=0.25, seed0=16000, n=12, arch='onehot', warm=1200, n2=4800),
}
SEG_MEM = {'none': None, 'pain_final': 'cf', 'severity_final': 'sev'}


def _import_seg():
    for k in ('MED_N_MAX', 'MED_OBS', 'MED_SAVE_POLICY'):
        os.environ.pop(k, None)
    torch = setup_torch()
    import arenas.sepsis_scm.protocol as R
    return torch, R


def seg_seed(tag, seed, arms):
    """main_results.lib.one_seed restricted to `arms`, plus the severity-only memory."""
    cfg = SEG_TAGS[tag]
    torch, R = _import_seg()
    t0 = time.time()
    lam, warm, n2, n_eps = cfg['lam'], cfg['warm'], cfg['n2'], cfg['n_eps']
    n_prop, n_ver, rho_P, spill_w, lr, arch = cfg['n_prop'], cfg['n_ver'], cfg['rho_P'], cfg['spill_w'], cfg['lr'], cfg['arch']
    env = R.SepsisSCM(lam=lam)
    pA, pB, pAll = R.init_dists()
    base = R.NeuralPPOPain(env, seed=seed, arm='none', lr=lr, arch=arch)
    for u in range(warm):
        base.update(u, n_eps, p_init=pAll)
    w_state = copy.deepcopy(base.net.state_dict())
    o_state = copy.deepcopy(base.opt.state_dict())
    t_form0 = time.time()
    mem_cf, mem_sev, mem_ng, mem_obs, mem_ind, n_cf = R.build_lessons(env, base, pAll, seed, n_prop, n_ver)
    t_form = time.time() - t_form0
    res = {'tag': tag, 'seed': seed, 'lam': lam, 'arch': arch, 'n_lesson_cf': len(mem_cf), 'n_lesson_sev': len(mem_sev),
           'n_lesson_ng': len(mem_ng), 'n_lesson_obs': len(mem_obs), 'n_lesson_ind': len(mem_ind), 'n_cf': int(n_cf),
           'warm_eval': R.eval_family(env, base, pAll, seed), 'arms': {}}
    res['warm_pS'] = R.pS_of(base, mem_cf)
    _rl = [float(m.get('rel', 1.0)) for m in mem_cf.values()]
    res['rel_mean'] = float(np.mean(_rl)) if _rl else float('nan')
    res['rel_sd'] = float(np.std(_rl)) if len(_rl) > 1 else 0.0
    res['mem_cf'] = mem_summary(mem_cf)
    res['sev_rel'] = sorted({float(m['rel']) for m in mem_sev.values()})
    mems = {'cf': mem_cf, 'sev': mem_sev}
    assert arms[0] == 'none'
    for arm in arms:
        _full = arm != 'none'
        Cls = wrap(R.NeuralPPOPain)
        ag = Cls(env, seed=seed, arm=('pain' if arm != 'none' else 'none'), lr=lr, arch=arch,
                 spill_w=(spill_w if _full else 0.0), rho_P=rho_P)
        ag._tel_init()
        ag.net.load_state_dict(copy.deepcopy(w_state))
        ag.opt.load_state_dict(copy.deepcopy(o_state))
        msrc = SEG_MEM[arm]
        ag.mem = copy.deepcopy(mems[msrc]) if msrc is not None else {}
        own = mems[msrc] if msrc is not None else {}
        ag.snapshot()
        ck, pck = {}, {}
        t1 = time.time()
        for u in range(n2):
            ag.update(1000 + u, n_eps, p_init=pAll)
            if (u + 1) in (400, 800, 1600):
                ck[u + 1] = R.eval_family(env, ag, pAll, seed)['mean_return']
                pck[u + 1] = R.pS_of(ag, own) if own else float('nan')
        e = R.eval_family(env, ag, pAll, seed, label=True)
        dg = ag.diag[-200:]
        teach_idx = [i for i, d in enumerate(ag.diag) if d.get('g_teach', 0) > 0]
        res['arms'][arm] = {
            'eval': e, 'pS': R.pS_of(ag, mem_cf), 'ckpt': ck,
            'teach_batches': int(sum(1 for d in ag.diag if d.get('g_teach', 0) > 0)),
            'teach_over_gA': float(np.median([d['g_teach'] / max(d['gA'], 1e-9) for d in dg])),
            'R_P': float(np.median([d.get('R_P', 0) for d in dg])),
            'F_P': float(np.median([d.get('F_P', 0) for d in dg])),
            'pS_own': R.pS_of(ag, own) if own else float('nan'), 'pS_ckpt': pck,
            'first_teach': teach_idx[0] if teach_idx else -1, 'last_teach': teach_idx[-1] if teach_idx else -1,
            'flags': dict(cls=type(ag).__name__, rho_P=float(ag.rho_P), alpha_teach=float(ag.alpha_teach),
                          spill_w=float(ag.spill_w), eta_teach=float(ag.eta_teach), n_mem=len(ag.mem), arch=ag.arch),
            'tel': ag.tel_summary(), 'secs': time.time() - t1}
    res['secs_form'] = t_form
    res['secs'] = time.time() - t0
    res['env'] = {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith('MED_')}
    import torch as _t
    res['versions'] = dict(torch=_t.__version__, numpy=np.__version__)
    return res
