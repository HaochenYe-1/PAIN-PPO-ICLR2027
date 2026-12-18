# -*- coding: utf-8 -*-
"""Memory construction with a given verifier, scored against the exact verifier on the same probes and hits.

Verifiers (names used by run.py)
  exact          true transition law, the tape's own noise (exact replay; the memory of protocol.build_lessons)
  cov{e}_{N}     fitted SCM on N logged episodes; e = 0: warm-policy logging (stream 7101);
                 e > 0: (1 - e) warm + e uniform logging (stream 7201)
  paired_{N}     fitted SCM on N episodes with paired randomized deviations (warm action w.p. 1/2, else one of the
                 other 7), stream 7201
"""
import os
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

NMAP = {10000: 10000, 100000: 100000}


def seeds_of(s):
    a, b = (s.split('-') + [None])[:2]
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(',')]


def parse(arm):
    """-> dict(kind, e, N)."""
    if arm == 'none':
        return dict(kind='none')
    if arm.startswith('cov'):
        e, n = arm[3:].split('_')
        return dict(kind='fit', log='warm' if float(e) == 0 else 'mix', e=float(e), N=int(n))
    if arm.startswith('paired_'):
        return dict(kind='fit', log='paired', e=float('nan'), N=int(arm[7:]))
    raise ValueError(arm)


class SeedState(object):
    """Per-seed shared objects: pools and the exact formation."""

    def __init__(self, L, X, env, pAll, seed, pol, nprop, nver):
        self.L, self.X, self.env, self.pAll, self.seed, self.pol = L, X, env, pAll, seed, pol
        t0 = time.time()
        self.P = L.pools(env, pol, pAll, seed, nprop, nver)
        self.secs_pools = time.time() - t0
        t0 = time.time()
        me = L.true_model(env); me.set_policy(pol)
        (self.mem_e, self.ev_e, self.probes, self.Ge, self.cand_e, self.tel_e,
         self.cp_e, self.cv_e) = L.build_vec(me, 'true', self.P, seed)
        self.secs_exact = time.time() - t0

    def warm_data(self, n):
        """fitting_data(n) of the warm policy on stream 7101 (a separate call per N)."""
        L = self.L
        return L.fitting_data(self.env, self.pol, self.pAll, self.seed, max(NMAP[10000], n))


def build_model(S, arm):
    L, X, env = S.L, S.X, S.env
    a = parse(arm)
    info = dict(arm=arm, **{k: v for k, v in a.items()})
    n = NMAP[a['N']]
    if a['log'] == 'warm':
        data = S.warm_data(n)
        stream = 7101
    else:
        pol_log = X.log_policy(S.pol, a['log'], a['e'])
        data = L.fitting_data(env, pol_log, S.pAll, S.seed, n, stream=7201)
        stream = 7201
    m, _ = X.fit_c(env, data, arm)
    info.update(stream=stream, N_used=n, data=X.data_summary(data))
    del data
    m.set_policy(S.pol)
    return m, info


def formation_scored(S, arm):
    """Formation with the arm's verifier (same probes, same hits as the exact formation) plus accuracy measures."""
    L, X, env, P, seed = S.L, S.X, S.env, S.P, S.seed
    t0 = time.time()
    m, info = build_model(S, arm)
    info['secs_model'] = time.time() - t0
    t0 = time.time()
    mem, ev, probes, Gm, cand, tel, cp, cv = L.build_vec(m, 'post', P, seed)
    tel['secs_formation'] = time.time() - t0
    _fin = Gm[np.isfinite(Gm)]
    tel['max_abs_probe_gain'] = float(np.abs(_fin).max()) if _fin.size else 0.0
    usage_form = m.usage.copy()
    fc = dict(prop=cp.factual_check(range(len(P[1]))),
              ver=cv.factual_check(np.random.default_rng([seed, 99]).choice(len(P[3]), min(2000, len(P[3])),
                                                                              replace=False)))
    cov = X.coverage_c(m, m.usage, np.flatnonzero(~env.is_term)) if hasattr(m, 'n_sa_pooled') else None
    t0 = time.time()
    sc = dict(probes=L.score_probes(Gm, S.Ge), events=L.score_events(ev, S.Ge),
              lessons=L.score_lessons(mem, S.cv_e, cv, P[4], seed),
              exact_lessons_under_model=L.score_lessons(S.mem_e, S.cv_e, cv, P[4], seed))
    sc['cand_overlap'] = dict(n_model=len(cand), n_exact=len(S.cand_e), n_both=len(set(cand) & set(S.cand_e)))
    same = [k for k in mem if k in S.mem_e and np.array_equal(mem[k]['ax_target'], S.mem_e[k]['ax_target'])]
    sc['mem_overlap'] = dict(n_model=len(mem), n_exact=len(S.mem_e), same_key=len(set(mem) & set(S.mem_e)),
                             same_key_and_target=len(same))
    sc['exact_events'] = L.score_events(S.ev_e, S.Ge)
    acc = dict(tv=X.tv_query(X.tv_rows(env, m), usage_form),
               exact_lessons_contrast=X.exact_lessons_contrast(sc['exact_lessons_under_model']))
    sc['secs_scoring'] = time.time() - t0
    out = dict(model=dict(name=m.name, counts_total=getattr(m, 'counts_total', None),
                          reward_check=getattr(m, 'reward_check', None), **info),
               tel=tel, factual_check=fc, coverage=cov, score=sc, accuracy=acc)
    del m, cp, cv, Gm, ev, probes, cand
    return mem, out


def _ctx(seed):
    import torch
    from arenas.sepsis_scm.experiments.learned_verifier import warm as RN
    from arenas.sepsis_scm.experiments.learned_verifier import fitted as X
    torch_, L, R = RN._setup()
    return RN, X, L, R
