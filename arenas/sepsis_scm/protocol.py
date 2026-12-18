"""Shared protocol for the retention experiments on the sepsis SCM.

Protocol: warm start (shared by all arms) -> phase 1, initial learning on family A (low-oxygen onset)
-> phase 2, interference training on family B (normal-oxygen onset; family A almost never appears).
All arms share the same lesson set and differ only in how it is used.

Provides: init_dists (start-state distributions of the two families), build_lessons (the shared lesson
sets: counterfactually verified memory and its controls), pS_of and lesson_violation (retention on the
constant reference set), eval_family and eval_pm (return, death rate, visit fractions on a family).
Retention is measured on the constant reference set and reported together with visit frequencies, so an
arm cannot look retained merely by no longer visiting the hard states.
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..','..')))  # repo root
from arenas.sepsis_scm.scm import SepsisSCM, N_STATES, _load_raw
from arenas.sepsis_scm.gt import label_trajectory
from arenas.sepsis_scm import arms as A
from arenas.sepsis_scm.neural import (NeuralPPOPain, FEAT, FEAT_T, PROJ, N_PROJ,
                                LOW_OX_KEY, LOW_OX_STATE)


def init_dists():
    """Family A = low-oxygen onset; family B = normal-oxygen onset (interference phase)."""
    raw = _load_raw()
    pm = np.array([0.8, 0.2])
    p0 = (raw['p0'] * pm[:, None]).sum(0)
    p0 = p0 / p0.sum()
    a = np.where(LOW_OX_STATE, p0, 0.0)
    b = np.where(~LOW_OX_STATE, p0, 0.0)
    return a / a.sum(), b / b.sum(), p0


def build_lessons(env, agent, pA, seed, n_prop, n_ver, z=1.645, min_n=40, salt=0):
    """Lesson sets shared by all arms: proposals from the tail of the outcome distribution plus unconditional cross-tape verification."""
    _, pol720 = agent.policy_mat()
    prop = env.make_tapes(n_prop, seed=[seed, 11 + 97 * salt], lazy=True)
    rng = np.random.default_rng([seed, 12 + 97 * salt])
    s0 = rng.choice(N_STATES, size=n_prop, p=pA)
    trajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(prop, s0)]
    c = A.collect_events(env, prop, pol720, trajs, 'pain', n_probe=4, seed=seed)
    ver = env.make_tapes(n_ver, seed=[seed, 13 + 97 * salt], lazy=True)
    rng2 = np.random.default_rng([seed, 14 + 97 * salt])
    s0v = rng2.choice(N_STATES, size=n_ver, p=pA)
    vtrajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(ver, s0v)]
    vindex = {}
    from collections import defaultdict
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
    # Control: same candidates, same verification data, no selective admission gate
    mem_ng, _ = A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol720,
                                          n_max=1500, z=z, seed=seed, min_n=min_n,
                                          no_gate=True)
    for k, m in mem_ng.items():
        m['rel'] = 1.0
        m['weight'] = 1.0
    # Control without counterfactual verification: same candidates, same z gate, evidence = observational association
    mem_obs, _ = A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol720,
                                           n_max=1500, z=z, seed=seed, min_n=min_n,
                                           evidence='obs')
    # Paired vs independent sampling: same total sample size; the only difference is common random numbers
    mem_ind, _ = A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol720,
                                           n_max=1500, z=z, seed=seed, min_n=min_n,
                                           evidence='cf_indep')
    for k, m in mem_ind.items():
        m['rel'] = float(m.get('rel_calc', 1.0)); m['weight'] = m['rel']
    for k, m in mem_obs.items():
        m['rel'] = float(m.get('rel_calc', 1.0))
        m['weight'] = m['rel']
    # Reliability is derived from the verification statistics:
    #   sufficiency = 1 - exp(-n / min_n); clarity = lcb / mean (share of the effect that survives the interval).
    # 'weight' (used by the teaching loss) = 'weight_rel' = rel (evidence amount only).
    # 'weight_peff' is an alternative weight that also scales with effect size:
    #   (1 - exp(-H / s_P)) * clarity * rel, with H the effect and s_P the seed's median positive effect.
    _H = np.array([float(m.get('eff', 0.0)) for m in mem.values()]) if mem else np.array([])
    _sP = float(np.median(_H[_H > 0])) if (_H > 0).any() else 1.0   # this seed's median effect (dimensionless scale)
    for k, m in mem.items():
        m['rel'] = float(m.get('rel_calc', 1.0))          # evidence amount only (use_thresh filter, R_P telemetry)
        _h = float(m.get('eff', 0.0)); _c = float(m.get('clarity', 1.0))
        m['weight_rel'] = m['rel']                         # weight used by the teaching loss
        m['weight_peff'] = float((1.0 - np.exp(-max(_h, 0.0) / max(_sP, 1e-12)))
                                 * _c * m['rel'])          # effect-scaled alternative
        m['weight'] = m['weight_rel']
    # Severity lesson set (same consolidation gate, no counterfactual verification)
    cs = A.collect_events(env, prop, pol720, trajs, 'severity', n_probe=4, seed=seed)
    msev, _ = A.consolidate(cs['events'], k_min=2, tau_dir=0.6, seed=seed)
    # Severity has no counterfactual verification, hence no rel. It gets the median rel of the
    #   counterfactual memory so that the teaching strength is comparable and the arms differ only in
    #   content (otherwise use_thresh would filter all severity entries and the arm would equal none).
    _r = float(np.median([m.get('rel_calc', 1.0) for m in mem.values()])) if mem else 1.0
    for k, m in msev.items():
        m['rel'] = _r
        m['weight'] = _r
    return mem, msev, mem_ng, mem_obs, mem_ind, c['n_cf_replays'] + st['n_replays']


def pS_of(agent, mem):
    """Probability mass on lesson-consistent actions (continuous; more sensitive than the argmax violation rate)."""
    if not mem:
        return float('nan')
    pm, _ = agent.policy_mat()
    v = []
    for k, m in mem.items():
        t = m['ax_target']
        ok = np.array([np.all(A.BITS[a][t >= 0] == t[t >= 0]) for a in range(8)])
        if ok.all() or not ok.any():
            continue
        v.append(float(pm[k][ok].sum()))
    return float(np.mean(v)) if v else float('nan')


def lesson_violation(agent, mem):
    """Retention violation on the constant reference set: whether the policy argmax still agrees with each lesson."""
    if not mem:
        return float('nan'), 0
    pm, _ = agent.policy_mat()
    bad = n = 0
    for k, m in mem.items():
        t = m['ax_target']
        ok = np.array([np.all(A.BITS[a][t >= 0] == t[t >= 0]) for a in range(8)])
        if ok.all() or not ok.any():
            continue
        n += 1
        bad += int(not ok[int(pm[k].argmax())])
    return (bad / n if n else float('nan')), n


def eval_family(env, agent, p_init, seed, n=1500, label=False, max_label=250):
    _, pol720 = agent.policy_mat()
    tapes = env.make_tapes(n, seed=[seed, 424242], lazy=True)
    rng = np.random.default_rng([seed, 4243])
    s0 = rng.choice(N_STATES, size=n, p=p_init)
    trajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(tapes, s0)]
    ret = np.mean([t['reward'] for t in trajs])
    deaths = [i for i, t in enumerate(trajs) if t['outcome'] == 'death']
    vis = np.zeros(N_STATES)
    for t in trajs:
        for s in t['states'][:-1]:
            vis[int(s)] += 1
    out = {'mean_return': float(ret), 'death_rate': len(deaths) / n,
           'low_ox_visit_frac': float(vis[LOW_OX_STATE].sum() / max(vis.sum(), 1))}
    if label and deaths:
        r2 = np.random.default_rng([seed, 4244])
        sel = deaths if len(deaths) <= max_label else r2.choice(deaths, max_label, replace=False).tolist()
        av = sum(int(label_trajectory(env, tapes[i], pol720, trajs[i])['avoidable']) for i in sel)
        out['avoidable_frac'] = av / len(sel)
        out['avoidable_death_rate'] = (av / len(sel)) * (len(deaths) / n)
    return out


def eval_pm(env, pm, p_init, seed, n=1500, salt=(424242, 4243)):
    """Same as eval_family (same tapes, same start states) for a given policy matrix pm (N_PROJ x 8).
    Also returns the visit counts per projected state."""
    pol720 = pm[PROJ]
    tapes = env.make_tapes(n, seed=[seed, salt[0]], lazy=True)
    rng = np.random.default_rng([seed, salt[1]])
    s0 = rng.choice(N_STATES, size=n, p=p_init)
    trajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(tapes, s0)]
    vis = np.zeros(pm.shape[0])
    for t in trajs:
        for s in t['states'][:-1]:
            vis[int(PROJ[int(s)])] += 1
    return float(np.mean([t['reward'] for t in trajs])), vis
