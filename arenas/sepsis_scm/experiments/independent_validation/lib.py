# -*- coding: utf-8 -*-
"""Paired against independent verification in the sepsis simulator.

Segment S3 (lambda 0.25, seeds 14000-14015, warm 400, 12,000 proposal / 100,000 verification tapes, n_max 1,500,
rho 0.05, anchor weight 5.0, lr 3e-3, mlp64). Arm `cf_indep_final` = the memory `mem_ind` that
protocol.build_lessons builds with evidence='cf_indep' (unpaired / independent sampling in arms.verify_cross_tape:
the alternative action and the factual action are evaluated on disjoint halves of the same verification hits, the
same number of verification realizations as pairing) trained by PAIN-PPO exactly like `pain_final` (paired memory
`mem_cf`), every constructor argument and the whole training loop identical.

`one_seed` is main_results/lib.py `one_seed` with the extra memory source and one READ-ONLY recorder: it wraps
arms.consolidate_verified_v2, calls the original with the same arguments and returns its result unchanged; it keeps
the returned stats (n_cand, rej_sign, rej_joint, n_replays) and the number of authorized axes per admitted key, per
(evidence, no_gate) call.
"""
import copy
import os
import time

import numpy as np

from arenas.sepsis_scm.experiments.main_results import lib as L32

TAG = 'S3'
SEEDS = list(range(14000, 14016))
ARM_MEM = {'none': None, 'pain_final': 'cf', 'pain_final_empty': 'empty', 'cf_indep_final': 'ind'}

dump = L32.dump
sha = L32.sha
mem_summary = L32.mem_summary
jsonable = L32.jsonable


# ───────────────────────────── formation recorder (read-only) ─────────────────────────────
def install_formation_recorder(A, rec):
    orig = A.consolidate_verified_v2

    def wrapped(*args, **kw):
        mem, st = orig(*args, **kw)
        rec.append(dict(evidence=str(kw.get('evidence', 'cf')), no_gate=bool(kw.get('no_gate', False)),
                        stats={k: int(v) for k, v in st.items()}, n_mem=len(mem),
                        n_axes={int(k): int((np.asarray(m['ax_target']) >= 0).sum()) for k, m in mem.items()}))
        return mem, st

    A.consolidate_verified_v2 = wrapped
    return orig


# ───────────────────────────── one seed (main_results one_seed + cf_indep_final) ─────────────────────────────
def one_seed(seed, arms, out_dir):
    cfg = L32.TAGS[TAG]
    torch, R, A = L32.import_for_tag(TAG)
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
    np.savez(os.path.join(out_dir, 'seg', f'{TAG}_{seed}_warm_pol.npz'), pol720=pol_w)
    frec = []
    orig = install_formation_recorder(A, frec)
    t_form0 = time.time()
    mem_cf, mem_sev, mem_ng, mem_obs, mem_ind, n_cf = R.build_lessons(env, base, pAll, seed, n_prop, n_ver)
    t_form = time.time() - t_form0
    A.consolidate_verified_v2 = orig
    res = {'tag': TAG, 'seed': seed, 'lam': lam, 'arch': arch, 'n_lesson_cf': len(mem_cf), 'n_lesson_sev': len(mem_sev),
           'n_lesson_ng': len(mem_ng), 'n_lesson_obs': len(mem_obs),
           'n_lesson_ind': len(mem_ind), 'n_cf': int(n_cf),
           'warm_eval': R.eval_family(env, base, pAll, seed), 'arms': {}}
    res['warm_pS'] = R.pS_of(base, mem_cf)
    _rl = [float(m.get('rel', 1.0)) for m in mem_cf.values()]
    res['rel_mean'] = float(np.mean(_rl)) if _rl else float('nan')
    res['rel_sd'] = float(np.std(_rl)) if len(_rl) > 1 else 0.0
    res['warm_pol_sha'] = sha([pol_w])
    res['n_lesson_ora'] = 0
    res['mem_cf'] = mem_summary(mem_cf)
    # read-only additions for the independent memory
    res['mem_ind'] = mem_summary(mem_ind)
    res['warm_pS_ind'] = R.pS_of(base, mem_ind)
    _ri = [float(m.get('rel', 1.0)) for m in mem_ind.values()]
    res['rel_ind_mean'] = float(np.mean(_ri)) if _ri else float('nan')
    res['weight_ind_eq_rel'] = bool(all(float(m['weight']) == float(m['rel']) for m in mem_ind.values()))
    res['weight_cf_eq_rel'] = bool(all(float(m['weight']) == float(m['rel']) for m in mem_cf.values()))
    res['formation'] = frec
    mems = {'cf': mem_cf, 'ind': mem_ind, 'empty': {}}
    assert arms[0] == 'none', 'the backbone arm runs first'
    for arm in arms:
        _full = arm != 'none'
        Cls = L32.wrap(R.NeuralPPOPain)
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
        # read-only: the resolved constructor state relevant to the update rule
        res['arms'][arm]['resolved'] = dict(
            teach_on=bool(ag.teach_on), use_thresh=float(ag.use_thresh),
            clip=float(ag.clip), epochs=int(ag.epochs), ent=float(ag.ent), arch=str(ag.arch), arm=str(ag.arm),
            lr=float(ag.opt.param_groups[0]['lr']), mem_frozen=bool(ag.mem_frozen), fast_collect=bool(ag.fast_collect))
    res['secs_form'] = t_form
    res['secs'] = time.time() - t0
    res['env'] = {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith('MED_')}
    import torch as _t
    res['versions'] = dict(torch=_t.__version__, numpy=np.__version__)
    return res
