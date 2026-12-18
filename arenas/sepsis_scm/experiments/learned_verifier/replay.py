# -*- coding: utf-8 -*-
"""Replay engine of the learned-verifier experiment.

A fitted Gumbel-max SCM replaces only the verifier's replay model; training rollouts and the final evaluation keep the
true simulator. The memory construction of the main experiment is
  protocol.build_lessons -> arms.collect_events (proposal: same-tape replay of the 7 alternative actions at 4 random
  steps of every death among 12,000 proposal tapes) -> arms.propose_from_tail -> arms.consolidate_verified_v2
  (cross-realization verification on 100,000 unconditional tapes, both directions, n >= 40, LCB > 0 at z = 1.645).
This module re-implements the two replay-dependent stages with a vectorized replay engine that takes a replay model
(true / fitted) and a noise source (the tape's own noise / a Gumbel posterior inferred from the observed trajectory,
Oberst & Sontag 2019 top-down sampling). With the true model and the true noise it reproduces the memory of
protocol.build_lessons bit for bit.

Replay models
  true      tx[c] of the simulator at lambda = 0.25, rows depend on the hidden component c (exact verifier)
  fitted    tabular MLE of p(s'|s,a) on the 720 observed states, hidden c pooled, with hierarchical Dirichlet back-off
            (beta = 1 pseudo-count toward the action-pooled row, which itself has beta0 = 1 pseudo-count toward the
            marginal next-state law, which has one pseudo-count spread uniformly), so every row has full support and
            every observed transition is possible under the model (see fitted.py for the logging policies)
Noise sources
  true      the tape's own Gumbel noise (only valid with the true model)
  post      one posterior draw per (tape, step) given the observed transition under the replay model; steps after
            the observed episode ended use prior noise; raw draws are seeded by (seed, stream, tape index) so every
            replay on the same tape uses the same inferred noise (the analogue of replaying one recorded realization)
"""
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from arenas.sepsis_scm.scm import SepsisSCM, N_STATES, N_ACTIONS
from arenas.sepsis_scm import arms as A

BITS = A.BITS
N_AX = 3
H = 20
LAM = 0.25


# ════════════════════════════════════════════════════════════════════════════════════════════════
class ReplayModel(object):
    """Tabular Gumbel-max replay model on n_cat categories.

    logp   (n_rows, n_cat) float64, row = (c * 8 + a) * n_cat + cat if uses_c else a * n_cat + cat
    cum    (n_cat, 8) float64 cumulative continuation-policy probabilities (float32 cumsum, then exact cast)
    """

    def __init__(self, name, logp, uses_c, n_cat, cat_of_raw, reward, is_term, n_sa=None):
        self.name = name
        self.logp = logp
        self.uses_c = bool(uses_c)
        self.n_cat = int(n_cat)
        self.cat_of_raw = np.asarray(cat_of_raw, np.int64)
        self.reward = np.asarray(reward, np.float64)
        self.is_term = np.asarray(is_term, bool)
        self.n_sa = n_sa                    # (n_rows,) fitting counts, None for the true model
        self.cum = None
        self.usage = np.zeros(logp.shape[0], np.int64)   # row lookups during replays (coverage telemetry)

    def set_policy(self, pol720):
        """Continuation policy = the warm policy (rows depend on the projected state only)."""
        cum720 = np.cumsum(np.asarray(pol720, np.float32), axis=1)        # same float32 cumsum as scm.rollout
        cum = np.ones((self.n_cat, N_ACTIONS), np.float64)
        if self.n_cat == N_STATES:
            cum[:] = cum720.astype(np.float64)
        else:
            proj = A._tables()['proj']
            for s in range(N_STATES):
                cum[int(proj[s])] = cum720[s].astype(np.float64)
        self.cum = cum

    def rows(self, c, a, cat):
        if self.uses_c:
            return (np.asarray(c, np.int64) * N_ACTIONS + a) * self.n_cat + cat
        return np.asarray(a, np.int64) * self.n_cat + cat


def true_model(env):
    with np.errstate(divide='ignore'):
        lp = np.log(env.tx)                                  # identical values to scm._lg (np.log(tx))
    return ReplayModel('true', lp.reshape(-1, N_STATES), True, N_STATES, np.arange(N_STATES),
                       env.term_reward, env.is_term)


def fitting_data(env, pol720, p_init, seed, n, stream=7101):
    """n observational episodes of the logging policy on fresh tapes (stream disjoint from the memory-construction streams)."""
    tapes = env.make_tapes(n, seed=[seed, stream], lazy=True)
    s0 = np.random.default_rng([seed, stream + 1]).choice(N_STATES, size=n, p=p_init)
    return [env.rollout(tp, pol720, start=(0, int(s))) for tp, s in zip(tapes, s0)]


def _smooth(n_ask, beta=1.0, beta0=1.0):
    """Hierarchical Dirichlet back-off; n_ask (A, S_from, n_cat) counts -> full-support rows."""
    n_cat = n_ask.shape[2]
    n_sk = n_ask.sum(0)
    m = (n_sk.sum(0) + 1.0 / n_cat) / (n_sk.sum() + 1.0)
    b = (n_sk + beta0 * m[None, :]) / (n_sk.sum(1, keepdims=True) + beta0)
    return (n_ask + beta * b[None]) / (n_ask.sum(2, keepdims=True) + beta)


def fit_pooled(env, trajs, beta=1.0, beta0=1.0):
    n = np.zeros((N_ACTIONS, N_STATES, N_STATES), np.float64)
    for tr in trajs:
        st, ac = tr['states'], tr['actions']
        np.add.at(n, (ac.astype(np.int64), st[:-1].astype(np.int64), st[1:].astype(np.int64)), 1.0)
    p = _smooth(n, beta, beta0)
    m = ReplayModel('fit%d' % len(trajs), np.log(p).reshape(-1, N_STATES), False, N_STATES,
                    np.arange(N_STATES), env.term_reward, env.is_term,
                    n_sa=n.sum(2).reshape(-1))
    m.counts_total = int(n.sum())
    # reward / terminal structure estimated from the data must equal the outcome rule on every observed state
    obs_r = {}
    for tr in trajs:
        s_last = int(tr['states'][-1])
        if tr['outcome'] != 'censored':
            obs_r.setdefault(s_last, set()).add(float(tr['reward']))
        for s in tr['states'][:-1]:
            obs_r.setdefault(int(s), set()).add(0.0)
    m.reward_check = dict(n_states_seen=len(obs_r),
                          n_mismatch=int(sum(1 for s, v in obs_r.items()
                                             if v != {float(env.term_reward[s])})))
    return m


# ════════════════════════════════════════════════════════════════════════════════════════════════
def topdown(l, k, gstar, g):
    """Gumbel posterior (Maddison top-down, as in upstream cf/gumbelTools.topdown), vectorized.
    l (m, n) normalized log-probs (may hold -inf), k (m,) observed argmax, gstar (m,), g (m, n) raw Gumbel(0,1).
    Returns the Gumbel noise G with argmax(l + G) == k."""
    fin = np.isfinite(l)
    with np.errstate(over='ignore', invalid='ignore'):
        tr = -np.logaddexp(-(g + l), -gstar[:, None]) - l
    G = np.where(fin, tr, g)
    r = np.arange(len(k))
    G[r, k] = gstar - l[r, k]
    return G


class NoiseSource(object):
    """Per-tape noise (H, n_cat) for a pool of tapes with their observed (factual) trajectories."""

    def __init__(self, kind, model, tapes, trajs, seed, stream, cache_max=3000):
        self.kind, self.model = kind, model
        self.tapes, self.trajs = tapes, trajs
        self.seed, self.stream = int(seed), int(stream)
        self.cache = {}
        self.cache_max = int(cache_max)
        self.n_post = 0

    def get(self, i):
        g = self.cache.get(i)
        if g is not None:
            return g
        tp = self.tapes[i]
        if self.kind == 'true':
            g = tp.G
        else:
            m = self.model
            rng = np.random.default_rng([self.seed, 1212, self.stream, int(i)])
            gstar = rng.gumbel(size=H)
            g = rng.gumbel(size=(H, m.n_cat))
            tr = self.trajs[i]
            T = int(tr['T'])
            if T > 0:
                st = tr['states']
                cf = m.cat_of_raw[st[:T]]
                cn = m.cat_of_raw[st[1:T + 1]]
                rows = m.rows(np.full(T, tp.c), tr['actions'][:T].astype(np.int64), cf)
                g[:T] = topdown(m.logp[rows], cn, gstar[:T], g[:T])
            self.n_post += 1
        if len(self.cache) >= self.cache_max:
            self.cache.pop(next(iter(self.cache)))
        self.cache[i] = g
        return g


def replay(model, noise, items_tape, t0, s0_raw, force_a, U_of, return_traj=False):
    """Vectorized CF replay. Item j starts on tape items_tape[j] at step t0[j] in raw state s0_raw[j], takes force_a[j]
    at t0[j], then follows the continuation policy (taped uniforms U) under the replay model and noise.
    Returns rewards (and category trajectories if requested)."""
    m = len(t0)
    rew = np.zeros(m)
    if m == 0:
        return (rew, []) if return_traj else rew
    t0 = np.asarray(t0, np.int64)
    fa = np.asarray(force_a, np.int64)
    ut = np.asarray(items_tape, np.int64)
    uniq, inv = np.unique(ut, return_inverse=True)
    NZ = np.stack([noise.get(int(i)) for i in uniq])                   # (n_tapes, H, n_cat)
    UU = np.stack([U_of(int(i)) for i in uniq])                         # (n_tapes, H)
    cc_tape = np.array([noise.tapes[int(i)].c for i in uniq], np.int64)
    cat = model.cat_of_raw[np.asarray(s0_raw, np.int64)].copy()
    alive = np.ones(m, bool)
    trajs = [[int(x)] for x in cat] if return_traj else None
    for tau in range(H):
        idx = np.flatnonzero(alive & (t0 <= tau))
        if idx.size == 0:
            if not (alive & (t0 > tau)).any():
                break
            continue
        cc = cat[idx]
        ti = inv[idx]
        u = UU[ti, tau]
        a = np.minimum((model.cum[cc] <= u[:, None]).sum(1), N_ACTIONS - 1)
        a = np.where(t0[idx] == tau, fa[idx], a)
        rows = model.rows(cc_tape[ti], a, cc)
        np.add.at(model.usage, rows, 1)
        z = model.logp[rows] + NZ[ti, tau]
        nxt = z.argmax(1)
        cat[idx] = nxt
        if return_traj:
            for j, x in zip(idx, nxt):
                trajs[j].append(int(x))
        term = model.is_term[nxt]
        if term.any():
            rew[idx[term]] = model.reward[nxt[term]]
            alive[idx[term]] = False
    return (rew, trajs) if return_traj else rew


class Ctx(object):
    """Replay context for one pool (proposal or verification): tapes, factual trajectories, model, noise."""

    def __init__(self, model, noise_kind, tapes, trajs, seed, stream, chunk=600):
        self.model = model
        self.tapes, self.trajs = tapes, trajs
        self.noise = NoiseSource(noise_kind, model, tapes, trajs, seed, stream)
        self.chunk = int(chunk)
        self.n_replays = 0

    def U_of(self, i):
        return self.tapes[i].U

    def run(self, items_tape, t0, s0_raw, force_a):
        items_tape = np.asarray(items_tape, np.int64)
        out = np.zeros(len(items_tape))
        order = np.argsort(items_tape, kind='stable')
        # chunk by tape so the stacked noise stays small
        start = 0
        n = len(order)
        while start < n:
            stop = min(n, start + self.chunk)
            while stop < n and items_tape[order[stop]] == items_tape[order[stop - 1]]:
                stop += 1
            sel = order[start:stop]
            out[sel] = replay(self.model, self.noise, items_tape[sel], np.asarray(t0)[sel],
                              np.asarray(s0_raw)[sel], np.asarray(force_a)[sel], self.U_of)
            start = stop
        self.n_replays += len(items_tape)
        return out

    def factual_check(self, idx_tapes):
        """Replaying the factual action from step 0 must reproduce every observed trajectory exactly."""
        bad = 0
        idx_tapes = [int(i) for i in idx_tapes if int(self.trajs[int(i)]['T']) > 0]
        for c0 in range(0, len(idx_tapes), self.chunk):
            sub = idx_tapes[c0:c0 + self.chunk]
            t0 = np.zeros(len(sub), np.int64)
            s0 = np.array([int(self.trajs[i]['states'][0]) for i in sub])
            fa = np.array([int(self.trajs[i]['actions'][0]) for i in sub])
            rew, tj = replay(self.model, self.noise, np.array(sub), t0, s0, fa, self.U_of, return_traj=True)
            for j, i in enumerate(sub):
                want = self.model.cat_of_raw[self.trajs[i]['states']].tolist()
                if tj[j] != want or rew[j] != float(self.trajs[i]['reward']):
                    bad += 1
        return dict(n=len(idx_tapes), mismatches=bad)


# ════════════════════════════════════════════════════════════════════════════════════════════════
def probes_of(trajs, seed, n_probe=4):
    """Exactly the probe sequence of arms.collect_events: death tapes, propose_steps with _rng(seed, 991)."""
    rng = A._rng(seed, 991)
    out = []
    for i, tr in enumerate(trajs):
        if tr['outcome'] != 'death':
            continue
        for t in A.propose_steps(int(tr['T']), n_probe, rng):
            t = int(t)
            out.append((i, t, int(tr['states'][t]), int(tr['actions'][t])))
    return out


def probe_gains(ctx, probes):
    """(n_probes, 8) gains r(a) - r0 of every alternative on the same tape, -inf at the factual action."""
    it, t0, s0, fa, pos = [], [], [], [], []
    for j, (i, t, s, ab) in enumerate(probes):
        for a in range(N_ACTIONS):
            if a == ab:
                continue
            it.append(i); t0.append(t); s0.append(s); fa.append(a); pos.append((j, a))
    r = ctx.run(it, t0, s0, fa)
    G = np.full((len(probes), N_ACTIONS), -np.inf)
    for (j, a), rr in zip(pos, r):
        G[j, a] = rr - ctx.trajs[probes[j][0]]['reward']
    return G


def events_from_gains(probes, G, tapes, key_mode='proj'):
    """Post-processing identical to arms.collect_events (arm 'pain'); also records which alternative
    supports each authorized axis (for event-level scoring)."""
    events = []
    for j, (i, t, s, a_bad) in enumerate(probes):
        gains = G[j]
        if not np.any(gains > 1e-12):
            continue
        a_best = int(np.argmax(gains))
        gain = float(gains[a_best])
        ax_t = np.full(N_AX, -1, dtype=np.int8)
        bb = BITS[a_bad]
        sup = [-1, -1, -1]
        for jj in range(N_AX):
            flip = bb.copy()
            flip[jj] = 1 - flip[jj]
            if gains[A.bits_to_action(flip)] > 1e-12:
                ax_t[jj] = 1 - bb[jj]
                sup[jj] = A.bits_to_action(flip)
        if not np.any(ax_t >= 0):
            bt = BITS[a_best]
            ax_t = np.where(bt != bb, bt, -1).astype(np.int8)
            sup = [a_best if ax_t[jj] >= 0 else -1 for jj in range(N_AX)]
        events.append({'tape_i': i, 't': t, 'raw': s, 'key': A.state_key(s, key_mode), 'a_bad': a_bad,
                       'a_best': int(a_best), 'ax_target': ax_t, 'gain': gain,
                       'tape_id': tapes[i].tape_id, 'probe_j': j, 'support_a': sup})
    return events


# ════════════════════════════════════════════════════════════════════════════════════════════════
def verify_vec(ctx, vindex, key, ax_target, n_max, rng, record=None):
    """arms.verify_cross_tape (paired) with the replay done by ctx."""
    hits = vindex.get(key, [])
    if not hits:
        return {'mean': float('nan'), 'se': float('nan'), 'n': 0, 'n_fire': 0,
                'mean_fire': float('nan'), 'n_replays': 0}
    if len(hits) > n_max:
        rng = rng or np.random.default_rng(0)
        sel = rng.choice(len(hits), size=n_max, replace=False)
        hits = [hits[i] for i in sel]
    tr_ = ctx.trajs
    fire = np.zeros(len(hits), bool)
    it, t0, s0, fa = [], [], [], []
    for h, (i, t, s) in enumerate(hits):
        a_pol = int(tr_[i]['actions'][t])
        a_mem = A.bits_to_action(np.where(ax_target >= 0, ax_target, BITS[a_pol]))
        if a_mem == a_pol:
            continue
        fire[h] = True
        it.append(i); t0.append(t); s0.append(s); fa.append(a_mem)
    d = np.zeros(len(hits))
    if fire.any():
        r1 = ctx.run(it, t0, s0, fa)
        r0 = np.array([tr_[hits[h][0]]['reward'] for h in np.flatnonzero(fire)])
        d[fire] = r1 - r0
    if record is not None:
        record.append(dict(key=int(key), tgt=[int(x) for x in ax_target], n=len(hits), n_fire=int(fire.sum())))
    return {'mean': float(d.mean()) if len(d) else float('nan'),
            'se': float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'),
            'n': int(len(d)), 'n_fire': int(fire.sum()),
            'mean_fire': float(d[fire].mean()) if fire.any() else float('nan'),
            'n_replays': int(fire.sum())}


def consolidate_v2_vec(cand_pairs, ctx, vindex, n_max=1500, z=1.645, seed=0, min_n=40):
    """Line-by-line copy of arms.consolidate_verified_v2 (evidence='cf', no_gate=False, joint_check=True,
    shuffle=False) with verify_cross_tape replaced by verify_vec."""
    rng = A._rng(seed, 8123)
    by_key = defaultdict(dict)
    stats = {'n_cand': len(cand_pairs), 'n_replays': 0, 'rej_power': 0, 'rej_sign': 0, 'rej_joint': 0}
    for (k, j) in cand_pairs:
        best = None
        for v in (0, 1):
            solo = np.full(N_AX, -1, dtype=np.int8)
            solo[j] = v
            r = verify_vec(ctx, vindex, k, solo, n_max, rng)
            stats['n_replays'] += r['n_replays']
            if not np.isfinite(r['mean']) or r['n'] < min_n:
                continue
            lcb = r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0)
            if lcb > 0 and (best is None or lcb > best[0]):
                best = (lcb, v, r)
        if best is None:
            stats['rej_sign'] += 1
            continue
        by_key[k][j] = (best[1], int(best[2]['n']),
                        float(np.clip(best[0] / max(best[2]['mean'], 1e-9), 0.0, 1.0)),
                        float(best[2]['mean']))
    mem = {}
    for k, axes in by_key.items():
        tgt = np.full(N_AX, -1, dtype=np.int8)
        kax = np.zeros(N_AX, dtype=np.int32)
        clar = np.zeros(N_AX)
        effax = np.zeros(N_AX)
        for j, (v, nn_, cl, ef) in axes.items():
            tgt[j] = v
            kax[j] = nn_
            clar[j] = cl
            effax[j] = ef
        if len(axes) > 1:
            r = verify_vec(ctx, vindex, k, tgt, n_max, rng)
            stats['n_replays'] += r['n_replays']
            ok = (r['n'] >= min_n and np.isfinite(r['mean']) and
                  r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0) > 0)
            if not ok:
                stats['rej_joint'] += 1
                bj, bv = None, -np.inf
                for j, (v, _n, _c, _e) in axes.items():
                    solo = np.full(N_AX, -1, dtype=np.int8)
                    solo[j] = v
                    rr = verify_vec(ctx, vindex, k, solo, n_max, rng)
                    stats['n_replays'] += rr['n_replays']
                    if np.isfinite(rr['mean']) and rr['mean'] > bv:
                        bj, bv = j, rr['mean']
                if bj is None or bv <= 0:
                    continue
                tgt = np.full(N_AX, -1, dtype=np.int8)
                tgt[bj] = axes[bj][0]
        raws = np.array([h[2] for h in vindex.get(k, [])[:512]], dtype=np.int64)
        if raws.size == 0:
            continue
        m_ = tgt >= 0
        rel = float(np.mean(1.0 - np.exp(-kax[m_] / max(min_n, 1)))) if m_.any() else 0.0
        mem[k] = {'ax_target': tgt, 'k_ax': kax, 'r_dir': clar, 'eff_ax': effax,
                  'k_tapes': len(vindex.get(k, [])), 'raw_states': raws,
                  'rel_calc': rel, 'clarity': float(np.mean(clar[m_])) if m_.any() else 0.0,
                  'eff': float(np.mean(effax[m_])) if m_.any() else 0.0}
    return mem, stats


def finalize_mem(mem):
    """Post-processing of protocol.build_lessons for mem_cf (entry weight = rel)."""
    _H = np.array([float(m.get('eff', 0.0)) for m in mem.values()]) if mem else np.array([])
    _sP = float(np.median(_H[_H > 0])) if (_H > 0).any() else 1.0
    for k, m in mem.items():
        m['rel'] = float(m.get('rel_calc', 1.0))
        _h = float(m.get('eff', 0.0)); _c = float(m.get('clarity', 1.0))
        m['weight_rel'] = m['rel']
        m['weight_peff'] = float((1.0 - np.exp(-max(_h, 0.0) / max(_sP, 1e-12))) * _c * m['rel'])
        m['weight'] = m['weight_rel']
    return mem


# ════════════════════════════════════════════════════════════════════════════════════════════════
def pools(env, pol720, p_init, seed, n_prop, n_ver, salt=0):
    """The proposal and verification pools of protocol.build_lessons (same seeds, same streams)."""
    prop = env.make_tapes(n_prop, seed=[seed, 11 + 97 * salt], lazy=True)
    rng = np.random.default_rng([seed, 12 + 97 * salt])
    s0 = rng.choice(N_STATES, size=n_prop, p=p_init)
    trajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(prop, s0)]
    ver = env.make_tapes(n_ver, seed=[seed, 13 + 97 * salt], lazy=True)
    rng2 = np.random.default_rng([seed, 14 + 97 * salt])
    s0v = rng2.choice(N_STATES, size=n_ver, p=p_init)
    vtrajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(ver, s0v)]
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
    return prop, trajs, ver, vtrajs, vindex


def build_vec(model, noise_kind, P, seed, n_max=1500, z=1.645, min_n=40, streams=(1, 2)):
    """Formation with the given replay model / noise. P = pools(...). Returns mem, events, probes, gains, telemetry."""
    prop, trajs, ver, vtrajs, vindex = P
    cp = Ctx(model, noise_kind, prop, trajs, seed, streams[0])
    probes = probes_of(trajs, seed)
    G = probe_gains(cp, probes)
    events = events_from_gains(probes, G, prop)
    cand = A.propose_from_tail(events)
    cv = Ctx(model, noise_kind, ver, vtrajs, seed, streams[1])
    mem, st = consolidate_v2_vec(cand, cv, vindex, n_max=n_max, z=z, seed=seed, min_n=min_n)
    finalize_mem(mem)
    tel = dict(n_probes=len(probes), n_events=len(events), n_cand=len(cand), n_lesson=len(mem),
               n_cf=int(cp.n_replays + st['n_replays']), n_prop_replays=int(cp.n_replays),
               n_ver_replays=int(st['n_replays']), consolidate=st,
               n_post_prop=cp.noise.n_post, n_post_ver=cv.noise.n_post)
    return mem, events, probes, G, cand, tel, cp, cv


# ════════════════════════════════════════════════════════════════════════════════════════════════
def mem_summary(mem):
    return {int(k): dict(tgt=[int(x) for x in m['ax_target']], k_ax=[int(x) for x in m['k_ax']],
                         eff=float(m['eff']), rel=float(m['rel']), k_tapes=int(m['k_tapes']))
            for k, m in sorted(mem.items())}


def score_probes(Gm, Ge):
    """Probe-level sign comparison over every (probe, alternative) pair."""
    msk = np.isfinite(Ge)
    gm, ge = Gm[msk], Ge[msk]
    mp, ep = gm > 1e-12, ge > 1e-12
    return dict(n=int(msk.sum()), model_pos=int(mp.sum()), exact_pos=int(ep.sum()),
                model_pos_exact_nonpos=int((mp & ~ep).sum()), model_nonpos_exact_pos=int((~mp & ep).sum()),
                sign_agree=float((np.sign(gm) == np.sign(ge)).mean()) if msk.any() else float('nan'),
                model_pos_exact_neg=int((mp & (ge < -1e-12)).sum()))


def score_events(events_m, Ge):
    """Event level (single realization, before the cross-realization gate): for every authorized axis of a
    model-verified event, is the exact same-tape gain of the supporting alternative positive?"""
    n_ax = n_dis = n_neg = 0
    n_ev_dis = 0
    for e in events_m:
        dis_any = False
        for jj in range(N_AX):
            a = e['support_a'][jj]
            if a < 0:
                continue
            g = Ge[e['probe_j'], a]
            n_ax += 1
            if not g > 1e-12:
                n_dis += 1
                dis_any = True
            if g < -1e-12:
                n_neg += 1
        n_ev_dis += int(dis_any)
    return dict(n_events=len(events_m), n_axis_claims=n_ax, axis_exact_nonpos=n_dis, axis_exact_neg=n_neg,
                events_with_a_nonpos_axis=n_ev_dis)


def score_lessons(mem, ctx_exact, ctx_model, vindex, seed, n_hits=4000, z=1.645):
    """Lesson level (after the cross-realization gate): exact paired mean gain of the stored target over a seeded
    subsample of first visits of its key (same hits for every arm: rng (seed, 5151, key)); model mean on the same
    hits when a model context is given."""
    out = {}
    for k in sorted(mem.keys()):
        tgt = np.asarray(mem[k]['ax_target'], np.int8)
        hits = vindex.get(k, [])
        rng = np.random.default_rng([int(seed), 5151, int(k)])
        re = verify_vec(ctx_exact, {k: hits}, k, tgt, n_hits, rng)
        row = dict(tgt=[int(x) for x in tgt], n=re['n'], n_fire=re['n_fire'], exact_mean=re['mean'],
                   exact_se=re['se'], exact_mean_fire=re['mean_fire'])
        if ctx_model is not None:
            rng = np.random.default_rng([int(seed), 5151, int(k)])
            rm = verify_vec(ctx_model, {k: hits}, k, tgt, n_hits, rng)
            row.update(model_mean=rm['mean'], model_se=rm['se'])
        out[int(k)] = row
    return out
