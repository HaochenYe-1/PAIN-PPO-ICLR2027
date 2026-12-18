# -*- coding: utf-8 -*-
"""Main sepsis experiment: one seed = warm start, memory construction, then 1,600 updates per arm.

Arms (keys of the result file):
  none              PPO backbone
  pain_final        PAIN-PPO (NeuralPPOPain with the paper configuration and the verified memory)
  pain_final_empty  PAIN-PPO with an empty memory (control)
  oracle_final      same entries as pain_final, targets replaced by the optimal action of value iteration
  obs_assoc_final   same candidates, admitted on observational association instead of verified replays

Seed segments (TAGS): S1 at three values of lambda, S2 to S7 at lambda = 0.25, lam1 = the lambda = 1 control
(no avoidable failure), and the follow-ups on the evidence budget (budget_*) and the observation (obs_*).
Classes and functions are looked up on the protocol module at call time, so the variants selected
through MED_* environment variables (arenas/sepsis_scm/variants.py) apply. Each task runs in its own
process (spawn), which sets the tag's environment variables before importing arenas.
"""
import copy
import hashlib
import json
import os
import time

import numpy as np

_STD = dict(warm=400, n2=1600, n_eps=256, n_prop=12000, n_ver=100000, rho_P=0.05, spill_w=5.0, lr=3e-3, arch='mlp64')
TAGS = {
    'S1_lam0.25': dict(_STD, lam=0.25, seed0=11000, n=16, cov=False, env={}),
    'S1_lam0.57': dict(_STD, lam=0.57, seed0=11000, n=16, cov=False, env={}),
    'S1_lam0.81': dict(_STD, lam=0.81, seed0=11000, n=16, cov=False, env={}),
    'S2': dict(_STD, lam=0.25, seed0=13000, n=16, cov=False, env={}),
    'S3': dict(_STD, lam=0.25, seed0=14000, n=16, cov=False, env={}),
    'S4': dict(_STD, lam=0.25, seed0=21000, n=12, cov=False, env={}),
    'S5': dict(_STD, lam=0.25, seed0=28000, n=12, cov=False, env={}),
    'S6': dict(_STD, lam=0.25, seed0=29000, n=12, cov=False, env={}),
    'S7': dict(_STD, lam=0.25, seed0=34000, n=12, cov=False, env={}),
    'lam1': dict(_STD, lam=1.0, seed0=18000, n=12, cov=False, env={}),
    'budget_1500': dict(_STD, lam=0.25, seed0=40000, n=16, cov=True, env=dict(MED_N_MAX='1500')),
    'budget_6000': dict(_STD, lam=0.25, seed0=40000, n=16, cov=True, n_prop=48000, n_ver=400000,
                        env=dict(MED_N_MAX='6000')),
    'obs_proj': dict(_STD, lam=0.25, seed0=41000, n=16, cov=True,
                     env=dict(MED_N_MAX='1500', MED_OBS='proj', MED_SAVE_POLICY='1')),
    'obs_full': dict(_STD, lam=0.25, seed0=41000, n=16, cov=True, n_ver=200000,
                     env=dict(MED_N_MAX='1500', MED_OBS='full', MED_SAVE_POLICY='1')),
}
# arm -> memory source
ARM_MEM = {'none': None, 'pain_final': 'cf', 'pain_final_empty': 'empty', 'oracle_final': 'ora',
           'obs_assoc_final': 'obs'}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def dump(fp, res):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(jsonable(res), open(fp + '.tmp', 'w'))
    os.replace(fp + '.tmp', fp)


def sha(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def mem_summary(mem):
    """Compact view of a memory: target per action axis, evidence per axis, effect, reliability, tapes."""
    return {int(k): dict(tgt=[int(x) for x in m['ax_target']], k_ax=[int(x) for x in m['k_ax']],
                         eff=float(m['eff']), rel=float(m['rel']), k_tapes=int(m['k_tapes']))
            for k, m in sorted(mem.items())}


class TelMixin(object):
    """Read-only telemetry around _arbitrate: per call the share g_teach/|g_A|, whether the cap binds,
    F_P > 0, and cos(g_A, g_P). Returns exactly what the wrapped _arbitrate returns."""

    def _tel_init(self):
        self.tel_counts = dict(n_arb=0, n_gp=0, n_teach=0, n_bound=0, n_fp_pos=0,
                        share_over_cap_max=0.0, bound_dev_max=0.0)
        self._tel_share = []
        self._tel_cos = []
        self._tel_bound_first_epoch = 0

    def _arbitrate(self, gA, gP):
        o, d = super()._arbitrate(gA, gP)
        if not hasattr(self, 'tel_counts'):
            self._tel_init()
        c = self.tel_counts
        c['n_arb'] += 1
        if gP is not None:
            c['n_gp'] += 1
            gAn = float(d['gA'])
            capshare = self.rho_P
            raw = self.alpha_teach * float(d['gP_raw'])
            share = float(d['g_teach']) / max(gAn, 1e-30)
            if d['g_teach'] > 0:
                c['n_teach'] += 1
            bound = bool(self.teach_on) and d['g_teach'] < raw * (1.0 - 1e-5)
            if bound:
                c['n_bound'] += 1
                c['bound_dev_max'] = max(c['bound_dev_max'], abs(share / max(capshare, 1e-30) - 1.0))
            c['share_over_cap_max'] = max(c['share_over_cap_max'], share / max(capshare, 1e-30))
            if d['F_P'] > 0:
                c['n_fp_pos'] += 1
            self._tel_share.append(share)
            self._tel_cos.append(float(d['cos']))
        return o, d

    def tel_summary(self):
        if not hasattr(self, 'tel_counts'):
            self._tel_init()
        s = np.asarray(self._tel_share, float)
        cs = np.asarray(self._tel_cos, float)
        out = dict(self.tel_counts)
        if s.size:
            out.update(share_median=float(np.median(s)), share_mean=float(s.mean()),
                       share_p10=float(np.percentile(s, 10)), share_p90=float(np.percentile(s, 90)),
                       cos_median=float(np.median(cs)), bound_frac=out['n_bound'] / out['n_gp'])
        return out


def wrap(cls):
    return type('Tel' + cls.__name__, (TelMixin, cls), {})


def setup_torch():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch


def import_for_tag(tag):
    """Set the tag's environment variables, then import (variants.py applies them at import)."""
    cfg = TAGS[tag]
    for k in ('MED_N_MAX', 'MED_OBS', 'MED_SAVE_POLICY'):
        os.environ.pop(k, None)
    for k, v in cfg['env'].items():
        os.environ[k] = v
    torch = setup_torch()
    import arenas.sepsis_scm.protocol as R
    if cfg['cov']:
        import arenas.sepsis_scm.variants as RC  # noqa: F401  (applies the variant at import)
        assert RC.N_MAX == int(cfg['env']['MED_N_MAX'])
    import arenas.sepsis_scm.arms as A
    return torch, R, A


def one_seed(tag, seed, arms):
    """One seed of segment `tag`: warm start, memory construction, then n2 updates for each arm in `arms`."""
    cfg = TAGS[tag]
    torch, R, A = import_for_tag(tag)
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
    _, pol_w = base.policy_mat()
    t_form0 = time.time()
    mem_cf, mem_sev, mem_ng, mem_obs, mem_ind, n_cf = R.build_lessons(env, base, pAll, seed, n_prop, n_ver)
    t_form = time.time() - t_form0
    res = {'tag': tag, 'seed': seed, 'lam': lam, 'arch': arch, 'n_lesson_cf': len(mem_cf), 'n_lesson_sev': len(mem_sev),
           'n_lesson_ng': len(mem_ng), 'n_lesson_obs': len(mem_obs),
           'n_lesson_ind': len(mem_ind), 'n_cf': int(n_cf),
           'warm_eval': R.eval_family(env, base, pAll, seed), 'arms': {}}
    res['warm_pS'] = R.pS_of(base, mem_cf)
    _rl = [float(m.get('rel', 1.0)) for m in mem_cf.values()]
    res['rel_mean'] = float(np.mean(_rl)) if _rl else float('nan')
    res['rel_sd'] = float(np.std(_rl)) if len(_rl) > 1 else 0.0
    res['warm_pol_sha'] = sha([pol_w])
    mem_ora = {}
    if any(ARM_MEM[a] == 'ora' for a in arms):
        from arenas.sepsis_scm.policy import value_iteration
        _, _Q = value_iteration(env)
        _astar = _Q.argmax(1)
        for k, m in mem_cf.items():
            m2 = copy.deepcopy(m)
            m2['ax_target'] = A.BITS[int(_astar[int(m['raw_states'][0])])].astype(np.int8)
            mem_ora[k] = m2
    res['n_lesson_ora'] = len(mem_ora)
    res['mem_cf'] = mem_summary(mem_cf)
    mems = {'cf': mem_cf, 'ora': mem_ora, 'obs': mem_obs, 'empty': {}}
    assert arms[0] == 'none', 'the backbone arm runs first'
    for arm in arms:
        _full = arm != 'none'
        Cls = wrap(R.NeuralPPOPain)
        ag = Cls(env, seed=seed, arm=('pain' if arm != 'none' else 'none'), lr=lr, arch=arch,
                 spill_w=(spill_w if _full else 0.0), rho_P=rho_P)
        ag._tel_init()
        ag.net.load_state_dict(copy.deepcopy(w_state))
        ag.opt.load_state_dict(copy.deepcopy(o_state))
        msrc = ARM_MEM[arm]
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
            'flags': dict(cls=type(ag).__name__, mro=[c.__name__ for c in type(ag).__mro__][:5],
                          rho_P=float(ag.rho_P), alpha_teach=float(ag.alpha_teach), spill_w=float(ag.spill_w),
                          eta_teach=float(ag.eta_teach), n_mem=len(ag.mem)),
            'tel': ag.tel_summary(), 'secs': time.time() - t1}
    res['secs_form'] = t_form
    res['secs'] = time.time() - t0
    res['env'] = {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith('MED_')}
    import torch as _t
    res['versions'] = dict(torch=_t.__version__, numpy=np.__version__)
    return res
