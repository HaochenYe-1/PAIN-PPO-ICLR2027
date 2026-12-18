"""Exact conditional gain of admitted sepsis corrections, independent of any recorded realization.

For a stored correction (projected key k, authorized target T) the gain D is the expected return when the policy's
sampled action at the first visit of k is overridden on the authorized axes, minus the expected return without the
override; the same policy continues, and the expectation runs over the hidden indicator, the visit and all later noise.
The simulator is tabular, so D is computed exactly by dynamic programming. A Monte Carlo estimator with fresh
exogenous noise (used by test_exact_gain.py) checks the dynamic program.

The memory formation is re-run through `protocol.build_lessons` unchanged, with call recorders wrapped around
`replay_intervention`, `collect_events`, `verify_cross_tape` and `consolidate_verified_v2` (each wrapper calls the
original with the same arguments, so every random stream is consumed exactly as in the original run).
"""
import copy
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from arenas.sepsis_scm.scm import SepsisSCM, N_STATES, N_ACTIONS  # noqa: E402
from arenas.sepsis_scm import arms as A  # noqa: E402
from arenas.sepsis_scm.neural import PROJ, N_PROJ  # noqa: E402

BITS = A.BITS
TAG = 1010          # entropy tag of every random stream drawn here (formation uses 11..14, 777, 991, 8123, 424242, ...)
LAM = 0.25
P_MIX = np.array([0.8, 0.2])


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def override(a, T):
    """Same rule as verify_cross_tape: authorized axes of a are overwritten by T (T = -1 keeps the bit)."""
    T = np.asarray(T)
    return int(A.bits_to_action(np.where(T >= 0, T, BITS[int(a)])))


def flip(a, j):
    b = BITS[int(a)].copy()
    b[j] = 1 - b[j]
    return int(A.bits_to_action(b))


# ════════════════════════════════════════════════════════════════════════════
# Exact dynamic programming
# ════════════════════════════════════════════════════════════════════════════
def peff(pol720):
    """Exact action probabilities of SepsisSCM.rollout's sampler:
    a = searchsorted(cumsum(probs) [float32], U, 'right'), clamped to 7, U ~ U[0,1)."""
    P = np.zeros((N_STATES, N_ACTIONS))
    for s in range(N_STATES):
        c = np.minimum(np.cumsum(pol720[s]).astype(np.float64), 1.0)
        prev = 0.0
        for a in range(N_ACTIONS - 1):
            P[s, a] = max(c[a] - prev, 0.0)
            prev = max(prev, c[a])
        P[s, N_ACTIONS - 1] = max(1.0 - prev, 0.0)
    return P


def q_tables(env, pe):
    """Q[t, c, a, s] = E[terminal reward | step t, component c, raw state s, first action a, then pe]."""
    H = env.horizon
    tx, term, r = env.tx, env.is_term, env.term_reward
    Q = np.zeros((H, 2, N_ACTIONS, N_STATES))
    V = np.zeros((H + 1, 2, N_STATES))
    # Accelerate BLAS on macOS raises spurious divide/overflow warnings in these matmuls (see policy.py);
    # results are asserted finite below.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        for t in range(H - 1, -1, -1):
            W = np.where(term[None, :], r[None, :], V[t + 1])              # value of entering s'
            Q[t] = np.matmul(tx, W[:, None, :, None])[..., 0]
            V[t] = np.einsum('sa,cas->cs', pe, Q[t])
    assert np.isfinite(Q).all() and np.isfinite(V).all()
    return Q, V


def q_tables_reward(env, pe, rvec):
    """As q_tables, with the terminal payoff vector rvec (indexed by the entered terminal state)."""
    H = env.horizon
    tx, term = env.tx, env.is_term
    Q = np.zeros((H, 2, N_ACTIONS, N_STATES))
    V = np.zeros((H + 1, 2, N_STATES))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        for t in range(H - 1, -1, -1):
            W = np.where(term[None, :], rvec[None, :], V[t + 1])
            Q[t] = np.matmul(tx, W[:, None, :, None])[..., 0]
            V[t] = np.einsum('sa,cas->cs', pe, Q[t])
    assert np.isfinite(Q).all()
    return Q, V


def policy_kernel(env, pe):
    return np.einsum('sa,casn->csn', pe, env.tx)                            # (2,720,720)


def init_joint(pA):
    return P_MIX[:, None] * pA[None, :]                                     # c independent of s0 (build_lessons)


def first_visit_all(env, pe, init):
    """rho[t, k, c, s] = P(first visit of projected key k happens at step t in (c, s)); decision steps only."""
    H = env.horizon
    term = env.is_term
    M = policy_kernel(env, pe)
    onehot = ((PROJ[None, :] == np.arange(N_PROJ)[:, None]) & (~term)[None, :]).astype(np.float64)
    a = np.broadcast_to(init, (N_PROJ, 2, N_STATES)).copy()
    rho = np.zeros((H, N_PROJ, 2, N_STATES))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        for t in range(H):
            hit = a * onehot[:, None, :]
            rho[t] = hit
            a = a - hit
            if t < H - 1:
                a = np.stack([a[:, c, :] @ M[c] for c in range(2)], axis=1)
                a[:, :, term] = 0.0
    assert np.isfinite(rho).all() and (rho >= 0).all()
    return rho


def forward_all(env, pe, init):
    """alpha[t, c, s] = P(at decision step t in (c, s)) (not first-visit restricted)."""
    H = env.horizon
    term = env.is_term
    M = policy_kernel(env, pe)
    al = np.zeros((H, 2, N_STATES))
    a = init.copy()
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        for t in range(H):
            al[t] = a
            if t < H - 1:
                a = np.stack([a[c] @ M[c] for c in range(2)], axis=0)
                a[:, term] = 0.0
    assert np.isfinite(al).all()
    return al


def exact_override(Q, rho_k, pe_a0, T):
    """D = E_rho E_{a0~pe_a0}[Q(ov(a0)) - Q(a0)]; also P(fire) and per-a0 contrasts."""
    w = rho_k.sum()
    ss = np.flatnonzero(rho_k.sum(axis=(0, 1)) > 0)
    num, pfire, per = 0.0, 0.0, {}
    k_rows = pe_a0[ss]
    for a0 in range(N_ACTIONS):
        a1 = override(a0, T)
        if a1 == a0:
            continue
        diff = Q[:, :, a1, :][:, :, ss] - Q[:, :, a0, :][:, :, ss]
        contrib = (rho_k[:, :, ss] * diff).sum() / w                        # contrast for this factual action
        pw = float((rho_k[:, :, ss].sum(axis=(0, 1)) * k_rows[:, a0]).sum() / w)   # P(a0) (same row within a key)
        num += pw * contrib
        pfire += pw
        per[a0] = (a1, float(contrib), pw)
    return float(num), float(pfire), per


def exact_fixed(Q, rho_k, pe_a0, a1):
    """Force action a1 regardless of the sampled a0: D = E_rho[Q(a1) - sum_a0 pe(a0) Q(a0)]."""
    w = rho_k.sum()
    ss = np.flatnonzero(rho_k.sum(axis=(0, 1)) > 0)
    base = np.einsum('tcas,sa->tcs', Q[:, :, :, ss], pe_a0[ss])
    return float((rho_k[:, :, ss] * (Q[:, :, a1, :][:, :, ss] - base)).sum() / w)


def exact_pair(Q, rho_k, a0, a1):
    """Fixed factual action a0 vs a1 (event contrasts)."""
    w = rho_k.sum()
    return float((rho_k * (Q[:, :, a1, :] - Q[:, :, a0, :])).sum() / w)


def exact_pair_local(Q, alpha, t, s, a0, a1, c=None):
    """Event's own (t, raw s); c integrated over its forward posterior (or fixed to the tape's c)."""
    if c is not None:
        return float(Q[t, c, a1, s] - Q[t, c, a0, s])
    w = alpha[t, :, s]
    return float((w * (Q[t, :, a1, s] - Q[t, :, a0, s])).sum() / w.sum())


# ════════════════════════════════════════════════════════════════════════════
# Monte Carlo with fresh exogenous noise (SepsisSCM.rollout on new tapes)
# ════════════════════════════════════════════════════════════════════════════
def sample_action(pol720, s, u):
    a = int(np.searchsorted(np.cumsum(pol720[s]), u, side='right'))
    return a if a < N_ACTIONS else N_ACTIONS - 1


def _forced_action(item, a_pol):
    if item['kind'] == 'ov':
        return override(a_pol, item['T'])
    if item['kind'] == 'fix':
        return int(item['a1'])
    raise ValueError(item['kind'])


def mc_arm(env, pol720, rho_k, item, n, ent, arm, chunk=10000, check_first=False):
    """arm 'F': n fresh tapes, forced action only. arm 'N': n other fresh tapes, natural run + paired forced run.
    Starts (t, c, s) ~ rho_k (normalized). Returns running sums."""
    p = rho_k.ravel() / rho_k.sum()
    rng = np.random.default_rng(np.random.SeedSequence(list(ent) + [0]))
    idx = rng.choice(p.size, size=int(n), p=p)
    tt, cc, ss = np.unravel_index(idx, rho_k.shape)
    o = dict(n=int(n), s1=0.0, q1=0.0, s0=0.0, q0=0.0, sd=0.0, qd=0.0, n_fire=0, n_replays=0, first_ok=True)
    for ci in range(0, int(n), chunk):
        m = min(chunk, int(n) - ci)
        tapes = env.make_tapes(m, seed=np.random.SeedSequence(list(ent) + [1, ci // chunk]), lazy=True)
        for i in range(m):
            tp = tapes[i]
            t, c, s = int(tt[ci + i]), int(cc[ci + i]), int(ss[ci + i])
            a_pol = sample_action(pol720, s, tp.U[t])
            a_f = _forced_action(item, a_pol)
            if arm == 'F':
                r = env.rollout(tp, pol720, force_t=t, force_a=a_f, c_override=c, start=(t, s))
                o['n_replays'] += 1
                if check_first and int(r['actions'][0]) != a_f:
                    o['first_ok'] = False
                x = r['reward']
                o['s1'] += x
                o['q1'] += x * x
            else:
                r0 = env.rollout(tp, pol720, c_override=c, start=(t, s))
                if check_first and int(r0['actions'][0]) != a_pol:
                    o['first_ok'] = False
                x0 = r0['reward']
                if a_f == a_pol:
                    x1 = x0
                else:
                    x1 = env.rollout(tp, pol720, force_t=t, force_a=a_f, c_override=c, start=(t, s))['reward']
                    o['n_fire'] += 1
                    o['n_replays'] += 1
                o['s0'] += x0
                o['q0'] += x0 * x0
                d = x1 - x0
                o['sd'] += d
                o['qd'] += d * d
    return o


def mc_summary(F, N):
    """Combine arm sums: independent two-arm estimate (Welch) and paired estimate (arm N)."""
    out = {}
    if F is not None and N is not None:
        m1, m0 = F['s1'] / F['n'], N['s0'] / N['n']
        v1 = (F['q1'] - F['n'] * m1 * m1) / (F['n'] - 1)
        v0 = (N['q0'] - N['n'] * m0 * m0) / (N['n'] - 1)
        se = float(np.sqrt(v1 / F['n'] + v0 / N['n']))
        out.update(ind=float(m1 - m0), ind_se=se, n_per_arm=int(F['n']), mean_forced=float(m1), mean_nat=float(m0))
    if N is not None:
        md = N['sd'] / N['n']
        vd = (N['qd'] - N['n'] * md * md) / (N['n'] - 1)
        out.update(pair=float(md), pair_se=float(np.sqrt(max(vd, 0.0) / N['n'])), n_fire=int(N['n_fire']))
    return out


# ════════════════════════════════════════════════════════════════════════════
# Formation re-run with call recorders (build_lessons unchanged)
# ════════════════════════════════════════════════════════════════════════════
MEM_FIELDS = ('ax_target', 'k_ax', 'r_dir', 'eff_ax', 'k_tapes', 'raw_states', 'rel_calc', 'clarity', 'eff',
              'rel', 'weight_rel', 'weight_peff', 'weight')


def mem_equal(m_new, m_old):
    """Field-by-field exact comparison (the fork memory additionally holds the retention target 'm')."""
    rep = {'keys_equal': sorted(map(int, m_new)) == sorted(map(int, m_old)), 'field_mismatch': []}
    if not rep['keys_equal']:
        return rep
    for k in m_old:
        for f in MEM_FIELDS:
            a, b = m_new[k].get(f), m_old[k].get(f)
            same = (np.array_equal(np.asarray(a), np.asarray(b)) if isinstance(b, np.ndarray) else a == b)
            if not same:
                rep['field_mismatch'].append([int(k), f])
    return rep


def formation_logged(seed, fork_json=None, fork_pt=None):
    import torch
    from arenas.sepsis_scm import protocol as RR
    from arenas.sepsis_scm.neural import NeuralPPOPain
    t0 = time.time()
    env = SepsisSCM(lam=LAM)
    pA, pB, _ = RR.init_dists()
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=3e-3)
    for u in range(400):
        base.update(u, 256, p_init=pA)
    warm_A = RR.eval_family(env, base, pA, seed)['mean_return']
    warm_B = RR.eval_family(env, base, pB, seed)['mean_return']
    pm_warm, pol_warm = base.policy_mat()
    t_warm = time.time() - t0

    rec = {'rep': [], 'ver': [], 'phase': None, 'events': None, 'probes': None, 'cand': None, 'pool': None}
    o_rep, o_ce, o_ver, o_cons, o_prop = (A.replay_intervention, A.collect_events, A.verify_cross_tape,
                                          A.consolidate_verified_v2, A.propose_from_tail)

    def rep_w(env_, tape, pol, traj, t, a_alt):
        r = o_rep(env_, tape, pol, traj, t, a_alt)
        if rec['phase'] == 'collect_pain':
            rec['rep'].append((int(tape.tape_id), int(t), int(a_alt), float(r['reward']), float(traj['reward']),
                               int(tape.c)))
        return r

    def ce_w(env_, tapes, pol, trajs, arm, **kw):
        rec['phase'] = 'collect_' + arm
        try:
            out = o_ce(env_, tapes, pol, trajs, arm, **kw)
        finally:
            rec['phase'] = None
        if arm == 'pain':
            rec['events'] = copy.deepcopy(out['events'])
            rec['probes'] = copy.deepcopy(out['probes'])
            rec['n_probe_steps'] = int(out['n_probe_steps'])
            rec['n_tail'] = len(out['tail_idx'])
            rec['n_prop'] = len(trajs)
        return out

    def prop_w(events):
        out = o_prop(events)
        if rec['cand'] is None:
            rec['cand'] = [tuple(map(int, x)) for x in out]
        return out

    def ver_w(env_, vtapes, vtrajs, vindex, pol, key, ax_target, n_max=64, rng=None, paired=True):
        r = o_ver(env_, vtapes, vtrajs, vindex, pol, key, ax_target, n_max=n_max, rng=rng, paired=paired)
        if rec['phase'] == 'cons_main':
            rec['ver'].append({'key': int(key), 'ax_target': [int(x) for x in ax_target], 'paired': bool(paired),
                               **{k: float(v) if isinstance(v, float) else int(v) for k, v in r.items()}})
        return r

    def cons_w(cand_pairs, env_, vtapes, vtrajs, vindex, pol, **kw):
        main = kw.get('evidence', 'cf') == 'cf' and not kw.get('no_gate', False) and rec['pool'] is None
        if main:
            rec['phase'] = 'cons_main'
            rew = np.array([tr['reward'] for tr in vtrajs])
            rec['pool'] = {'n': int(len(vtrajs)), 'mean_return': float(rew.mean()),
                           'sd_return': float(rew.std(ddof=1)),
                           'visits': {int(k): len(v) for k, v in vindex.items()},
                           'pol_is_warm': bool(np.array_equal(pol, pol_warm))}
        try:
            return o_cons(cand_pairs, env_, vtapes, vtrajs, vindex, pol, **kw)
        finally:
            rec['phase'] = None

    A.replay_intervention, A.collect_events, A.verify_cross_tape = rep_w, ce_w, ver_w
    A.consolidate_verified_v2, A.propose_from_tail = cons_w, prop_w
    try:
        mem = RR.build_lessons(env, base, pA, seed, 12000, 100000)[0]
    finally:
        A.replay_intervention, A.collect_events, A.verify_cross_tape = o_rep, o_ce, o_ver
        A.consolidate_verified_v2, A.propose_from_tail = o_cons, o_prop
    for m in mem.values():                                       # same post-processing as the retention fork
        m['rel'] = float(m.get('rel_calc', 1.0))
        m['weight'] = m['rel']

    out = {'seed': int(seed), 'warm_A': float(warm_A), 'warm_B': float(warm_B), 'secs_warm': t_warm,
           'pm_warm': pm_warm.astype(np.float32), 'n_lesson': len(mem)}
    if fork_json is not None:
        fj = json.load(open(fork_json))
        out['warm_eval_match'] = bool(fj['warm_A'] == warm_A and fj['warm_B'] == warm_B)
        out['fork_json_warm'] = [fj['warm_A'], fj['warm_B']]
    if fork_pt is not None:
        ck = torch.load(fork_pt, weights_only=False)
        out['mem_check'] = mem_equal(mem, ck['mem'])

    # probes -> per-action same-tape gains (7 replays per probe, a != a_bad in increasing order)
    probes, reps = rec['probes'], rec['rep']
    assert len(reps) == 7 * len(probes), (len(reps), len(probes))
    P = []
    for i, pr in enumerate(probes):
        g = np.full(N_ACTIONS, np.nan)
        blk = reps[7 * i: 7 * i + 7]
        alts = [a for a in range(N_ACTIONS) if a != pr['a_bad']]
        assert [b[2] for b in blk] == alts and all(b[0] == pr['tape_id'] and b[1] == pr['t'] for b in blk)
        for b in blk:
            g[b[2]] = b[3] - b[4]
        P.append({'tape_id': int(pr['tape_id']), 'tape_i': int(pr['tape_i']), 't': int(pr['t']), 'raw': int(pr['raw']),
                  'key': int(pr['key']), 'a_bad': int(pr['a_bad']), 'c': int(blk[0][5]), 'gains': g})
    ev = rec['events']
    helped = [p for p in P if np.nanmax(p['gains']) > 1e-12]
    assert len(helped) == len(ev)
    for p, e in zip(helped, ev):
        assert p['tape_id'] == e['tape_id'] and p['t'] == e['t'] and p['a_bad'] == e['a_bad']
        p['ax_target'] = np.asarray(e['ax_target']).astype(int)
        p['a_best'] = int(e['a_best'])
        p['gain'] = float(e['gain'])
    out['events'] = helped
    out['n_probes'] = len(P)
    out['n_tail'] = rec['n_tail']
    out['n_prop'] = rec['n_prop']
    out['cand'] = rec['cand']
    out['ver_calls'] = rec['ver']
    out['pool'] = rec['pool']
    out['mem'] = {int(k): {f: m[f] for f in MEM_FIELDS if f in m} for k, m in mem.items()}
    out['secs'] = time.time() - t0
    return out


def reconstruct_candidates(F, z=1.645, min_n=40):
    """Replay consolidate_verified_v2's decisions from the recorded verifier calls; label each candidate."""
    cand = [tuple(x) for x in F['cand']]
    calls = F['ver_calls']
    assert len(calls) >= 2 * len(cand)
    rows, by_key = [], defaultdict(dict)
    for i, (k, j) in enumerate(cand):
        best, row = None, {'key': int(k), 'axis': int(j), 'dir': {}}
        any_n = False
        for v in (0, 1):
            r = calls[2 * i + v]
            solo = [-1, -1, -1]
            solo[j] = v
            assert r['key'] == k and r['ax_target'] == solo and r['paired'], (r, k, j, v)
            fin = np.isfinite(r['mean'])
            lcb = r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0) if fin else float('nan')
            ok = bool(fin and r['n'] >= min_n and lcb > 0)
            any_n = any_n or bool(fin and r['n'] >= min_n)
            row['dir'][v] = {'n': int(r['n']), 'mean': float(r['mean']), 'se': float(r['se']), 'lcb': float(lcb),
                             'n_fire': int(r['n_fire']), 'pass': ok}
            if ok and (best is None or lcb > best[0]):
                best = (lcb, v)
        row['n'] = max(row['dir'][0]['n'], row['dir'][1]['n'])
        if best is None:
            row['status'] = 'P1' if any_n else 'P0'
        else:
            row['status'] = 'pass'
            row['pass_dir'] = int(best[1])
            by_key[k][j] = best[1]
        rows.append(row)
    # joint checks and fallbacks, in by_key insertion order
    pos = 2 * len(cand)
    final = {}
    for k, axes in by_key.items():
        tgt = [-1, -1, -1]
        for j, v in axes.items():
            tgt[j] = v
        if len(axes) > 1:
            r = calls[pos]
            pos += 1
            assert r['key'] == k and r['ax_target'] == tgt
            ok = (r['n'] >= min_n and np.isfinite(r['mean']) and
                  r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0) > 0)
            if not ok:
                bj, bv = None, -np.inf
                for j, v in axes.items():
                    rr = calls[pos]
                    pos += 1
                    assert rr['key'] == k
                    if np.isfinite(rr['mean']) and rr['mean'] > bv:
                        bj, bv = j, rr['mean']
                if bj is None or bv <= 0:
                    continue
                tgt = [-1, -1, -1]
                tgt[bj] = axes[bj]
        final[int(k)] = tgt
    assert pos == len(calls), (pos, len(calls))
    for row in rows:
        if row['status'] == 'pass':
            t = final.get(row['key'])
            row['status'] = 'A' if (t is not None and t[row['axis']] == row['pass_dir']) else 'J'
    return rows, final
