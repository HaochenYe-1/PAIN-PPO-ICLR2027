# -*- coding: utf-8 -*-
"""Fitted verifiers of the learned-verifier experiment (built on replay.py).

  * logging policies of the fitting data: warm / (1 - e) warm + e uniform / paired randomized deviation;
  * the fitted estimator of replay.fit_pooled in a representation whose rows carry the hidden component c (rows
    duplicated, values identical), so that replay-row usage is c-aware and the TV distance to the true law can be
    computed per query;
  * accuracy measures (query-weighted TV distance) and coverage statistics for the c-duplicated representation.
"""
import numpy as np

from arenas.sepsis_scm.experiments.learned_verifier import replay as L

N_STATES, N_ACTIONS = L.N_STATES, L.N_ACTIONS


# ════════════════════════════════════════════════════════════════════════════════════════════════
def log_policy(pol, kind, e=0.0):
    """Logging policy of the fitting data. 'warm' returns the warm matrix itself; 'mix' = (1 - e) warm + e uniform;
    'paired' = warm action w.p. 1/2, else one of the other 7 uniformly, whose per-state action law is
    0.5 pi + (1 - pi) / 14 (the fitted SCM only sees (s, a, s') counts)."""
    if kind == 'warm':
        return pol
    p64 = np.asarray(pol, np.float64)
    if kind == 'mix':
        return ((1.0 - float(e)) * p64 + float(e) / 8.0).astype(np.float32)
    if kind == 'paired':
        return (0.5 * p64 + (1.0 - p64) / 14.0).astype(np.float32)
    raise ValueError(kind)


def data_summary(trajs):
    T = np.array([int(t['T']) for t in trajs])
    out = np.array([t['outcome'] for t in trajs])
    return dict(n_episodes=len(trajs), n_transitions=int(T.sum()), mean_T=float(T.mean()),
                death=float((out == 'death').mean()), discharge=float((out == 'discharge').mean()))


def fit_counts(trajs):
    n = np.zeros((N_ACTIONS, N_STATES, N_STATES), np.float64)
    for tr in trajs:
        st, ac = tr['states'], tr['actions']
        np.add.at(n, (ac.astype(np.int64), st[:-1].astype(np.int64), st[1:].astype(np.int64)), 1.0)
    return n


def fit_c(env, trajs, name):
    """replay.fit_pooled (same counts, same smoothing, same log) in the c-duplicated representation.
    Returns (model, p) with p (8, 720, 720) the smoothed law; asserts bit equality with replay.fit_pooled."""
    m0 = L.fit_pooled(env, trajs)
    n = fit_counts(trajs)
    p = L._smooth(n, 1.0, 1.0)
    lp = np.log(p).reshape(-1, N_STATES)
    assert np.array_equal(lp, m0.logp), 'replica of fit_pooled differs'
    lp2 = np.concatenate([lp, lp], axis=0)                      # rows (c * 8 + a) * 720 + s
    m = L.ReplayModel(name, lp2, True, N_STATES, np.arange(N_STATES), env.term_reward, env.is_term)
    m.n_sa_pooled = m0.n_sa
    m.counts_total = m0.counts_total
    m.reward_check = m0.reward_check
    m.prob = np.broadcast_to(p[None], (2,) + p.shape)
    return m, p


# ════════════════════════════════════════════════════════════════════════════════════════════════
def tv_rows(env, model):
    """Total-variation distance of every (c, a, s) row of the model to the true row, flattened like model rows."""
    return 0.5 * np.abs(np.asarray(model.prob) - env.tx).sum(-1).reshape(-1)


def tv_query(tv, usage):
    u = np.asarray(usage, np.float64)
    tot = u.sum()
    return dict(tv_q=float((u * tv).sum() / tot) if tot > 0 else float('nan'), n_steps=int(tot))


def coverage_c(model, usage, valid):
    """Coverage of the fitting data for the c-duplicated fitted model (usage summed over c): share of (s, a) pairs
    with zero / fewer than 5 fitting transitions, over all non-terminal from-states and over visited from-states,
    plus the query-weighted shares from replay row usage."""
    nsa = model.n_sa_pooled.reshape(N_ACTIONS, -1)[:, valid]
    vis = nsa.sum(0) > 0
    u = np.asarray(usage).reshape(2, N_ACTIONS, -1).sum(0)[:, valid]
    tot_u = max(int(u.sum()), 1)
    return dict(n_pairs=int(nsa.size), zero=float((nsa == 0).mean()), lt5=float((nsa < 5).mean()),
                n_pairs_visited_states=int(nsa[:, vis].size), n_states_visited=int(vis.sum()),
                zero_visited=float((nsa[:, vis] == 0).mean()) if vis.any() else float('nan'),
                lt5_visited=float((nsa[:, vis] < 5).mean()) if vis.any() else float('nan'),
                query_steps=int(u.sum()), query_zero=float(u[nsa == 0].sum() / tot_u),
                query_lt5=float(u[nsa < 5].sum() / tot_u))


# ════════════════════════════════════════════════════════════════════════════════════════════════
def exact_lessons_contrast(sc_exact_under_model):
    rows = [v for v in sc_exact_under_model.values() if v.get('model_mean') == v.get('model_mean')]
    if not rows:
        return dict(n=0)
    d = np.array([v['model_mean'] - v['exact_mean'] for v in rows])
    return dict(n=len(rows), err_mean=float(d.mean()), err_abs_mean=float(np.abs(d).mean()),
                model_pos_share=float(np.mean([v['model_mean'] > 0 for v in rows])),
                exact_mean=float(np.mean([v['exact_mean'] for v in rows])))
