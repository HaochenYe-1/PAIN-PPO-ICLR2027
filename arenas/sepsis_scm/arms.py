"""Memory arms for the sepsis SCM.

Arms:
  severity      severity memory: bad outcome plus a clinical escalation heuristic, no counterfactual verification
  pain          tail conditioning + same-tape counterfactual verification + per-axis targets
                + cross-tape consolidation + admission gate
  pain_randact  event-level negative control: admission identical to pain, stored targets random
  pain_shuffle  memory-level negative control: the key -> per-axis target map is permuted after consolidation
  none          no memory

All arms share the same tapes, policy, tail set and candidate-step proposer; the consolidation gate
(k_min, tau_dir) is applied identically to severity and pain, so the arms differ only in admission and
content. The counterfactual query cost of pain is recorded (severity costs 0).

Actions are 8 categories = combinations of 3 binary treatments (antibiotics / ventilation /
vasopressors), so corrections are decomposed by treatment axis:

  1. Per-axis verified support: evidence for axis j comes from the single-axis counterfactual that
     flips only bit j (already among the 7 alternatives, so it costs nothing extra). Only axes with
     gain_j > 0 count as verified.
  2. Memory stores the target position, not a displacement. With displacements, two tapes in the same
     situation but with different base actions cancel after consolidation even when their targets
     agree; on binary axes, a_bad_j=0 saying "turn on" and a_bad_j=1 saying "turn off" are +1/-1 as
     displacements but 1/0 as targets, and two pieces of evidence with different a_bad and the same
     target would wrongly look conflicting as displacements.
  3. Per-axis direction agreement R_dir_ax = |sum_t (2 v_t - 1)| / n_t, with v_t in {0,1} the target of
     tape t; admitted iff n_t (number of independent tapes) >= k_min and R_dir_ax >= tau_dir.
  4. Using the memory rewrites the admitted axes to the stored targets and leaves the other axes to the
     policy, so the memory never acts where it has no verified leverage.

  label_mode='action' treats the 8 categories as unstructured labels (ablation of the decomposition).
"""
import os
import sys
import numpy as np
from collections import defaultdict
from .scm import N_ACTIONS, N_STATES
from .gt import replay_intervention

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extern'))

N_AX = 3                      # antibiotics / ventilation / vasopressors
# upstream Action.py: idx = 4*antibiotic + 2*ventilation + vasopressors
BITS = np.array([[(a >> 2) & 1, (a >> 1) & 1, a & 1] for a in range(N_ACTIONS)],
                dtype=np.int8)


def bits_to_action(b):
    return int(4 * int(b[0]) + 2 * int(b[1]) + int(b[2]))


_TBL = {}


def _tables():
    if not _TBL:
        from sepsisSimDiabetes.State import State
        proj = np.empty(N_STATES, dtype=np.int32)
        sev = np.empty((N_STATES, N_AX), dtype=np.int8)
        for s in range(N_STATES):
            st = State(state_idx=s, idx_type='obs', diabetic_idx=0)
            proj[s] = st.get_state_idx('proj_obs')
            sev[s] = (1 if (st.hr_state != 1 or st.sysbp_state == 2) else 0,
                      1 if st.percoxyg_state == 0 else 0,
                      1 if st.sysbp_state == 0 else 0)
        _TBL['proj'] = proj
        _TBL['sev'] = sev
    return _TBL


def _rng(seed, salt):
    """seed may be an int or a list (e.g. a compound seed [seed, batch] in the closed loop)."""
    base = [int(seed)] if np.isscalar(seed) else [int(x) for x in seed]
    return np.random.default_rng(base + [int(salt)])


def severity_target(s):
    """Target position of the clinical escalation heuristic: treat whichever vital sign is abnormal."""
    return _tables()['sev'][int(s)].copy()


def state_key(s, key_mode='proj'):
    return int(_tables()['proj'][int(s)]) if key_mode == 'proj' else int(s)


def propose_steps(T, n_probe, rng):
    k = min(int(n_probe), int(T))
    if k <= 0:
        return np.array([], dtype=int)
    return rng.choice(int(T), size=k, replace=False)


# =========================================================================
def collect_events(env, tapes, pol, trajs, arm, n_probe=4, seed=0,
                   verifier=None, key_mode='proj'):
    """Collect events on the tail (= death trajectories) under the admission rule of the arm.

    :param verifier: environment used for counterfactual verification; None means env itself (exact
                     verifier). A SepsisSCM with a finite-sample kernel gives an approximate verifier.
    Event fields:
      ax_target[3]  per-axis target position, -1 = axis not verified (no evidence)
      a_best        best alternative over whole actions (used by label_mode='action')
    """
    rng = _rng(seed, 991)
    ver = env if verifier is None else verifier
    base = 'pain' if arm.startswith('pain') else arm
    tail_idx = [i for i, tr in enumerate(trajs) if tr['outcome'] == 'death']
    events, n_cf, n_steps = [], 0, 0
    probes = []      # all probed steps, including unhelpful ones (denominator of the null baseline)
    for i in tail_idx:
        tp, tr = tapes[i], trajs[i]
        for t in propose_steps(int(tr['T']), n_probe, rng):
            t = int(t)
            s = int(tr['states'][t])
            a_bad = int(tr['actions'][t])
            n_steps += 1
            if base == 'none':
                continue
            if base == 'severity':
                # no verification: a bad outcome directly writes the heuristic target (all three axes)
                tgt = severity_target(s)
                if bits_to_action(tgt) == a_bad:
                    continue
                ax_t = tgt.astype(np.int8).copy()
                a_best, gain = bits_to_action(tgt), float('nan')
            else:
                r0 = tr['reward']
                gains = np.full(N_ACTIONS, -np.inf)
                for a in range(N_ACTIONS):
                    if a == a_bad:
                        continue
                    r = replay_intervention(ver, tp, pol, tr, t, a)
                    n_cf += 1
                    gains[a] = r['reward'] - r0
                bb0 = BITS[a_bad]
                ax_help = np.zeros(N_AX, dtype=np.int8)
                for j in range(N_AX):
                    fl = bb0.copy()
                    fl[j] = 1 - fl[j]
                    ax_help[j] = int(gains[bits_to_action(fl)] > 1e-12)
                probes.append({'tape_i': i, 't': t, 'raw': s,
                               'key': state_key(s, key_mode), 'a_bad': a_bad,
                               'ax_help': ax_help, 'tape_id': tp.tape_id})
                if not np.any(gains > 1e-12):
                    continue                      # no alternative action improves the outcome: not admitted
                a_best = int(np.argmax(gains))
                gain = float(gains[a_best])
                # per-axis verified support: the 3 single-bit flips (already among the 7 alternatives)
                ax_t = np.full(N_AX, -1, dtype=np.int8)
                bb = BITS[a_bad]
                for j in range(N_AX):
                    flip = bb.copy()
                    flip[j] = 1 - flip[j]
                    if gains[bits_to_action(flip)] > 1e-12:
                        ax_t[j] = 1 - bb[j]       # target position, not displacement
                if not np.any(ax_t >= 0):
                    # no single-axis flip helps, only a multi-axis combination: fall back to the bits of
                    # a_best, marking only the bits that differ from a_bad (the others are not evidence)
                    bt = BITS[a_best]
                    ax_t = np.where(bt != bb, bt, -1).astype(np.int8)
                if arm == 'pain_randact':
                    # event-level negative control: same admission, verified-axis targets set to random 0/1
                    m = ax_t >= 0
                    ax_t = np.where(m, rng.integers(0, 2, size=N_AX).astype(np.int8),
                                    -1).astype(np.int8)
                    a_best = int(rng.choice([a for a in range(N_ACTIONS) if a != a_bad]))
            events.append({'tape_i': i, 't': t, 'raw': s,
                           'key': state_key(s, key_mode), 'a_bad': a_bad,
                           'a_best': int(a_best), 'ax_target': ax_t,
                           'gain': gain, 'tape_id': tp.tape_id})
    return {'events': events, 'probes': probes, 'n_cf_replays': n_cf,
            'n_probe_steps': n_steps, 'tail_idx': tail_idx}


# =========================================================================
def consolidate(events, k_min=2, tau_dir=0.6, shuffle=False, seed=0,
                label_mode='axis'):
    """Cross-tape consolidation and admission gate.

    k counts independent tapes, not probes: several probes of one episode can land on the same key, and
    counting probes would let a single tape pass k_min.
    Multiple pieces of evidence from one tape on the same (key, axis) are first reduced to a within-tape
    majority, which then counts as one vote.
    """
    if label_mode == 'axis':
        # key -> axis -> tape_id -> list of target values
        acc = defaultdict(lambda: [defaultdict(list) for _ in range(N_AX)])
    else:
        acc = defaultdict(lambda: defaultdict(list))
    raws = defaultdict(list)
    tapes_seen = defaultdict(set)
    for e in events:
        raws[e['key']].append(e['raw'])
        tapes_seen[e['key']].add(e['tape_id'])
        if label_mode == 'axis':
            for j in range(N_AX):
                v = int(e['ax_target'][j])
                if v >= 0:
                    acc[e['key']][j][e['tape_id']].append(v)
        else:
            acc[e['key']][e['tape_id']].append(int(e['a_best']))

    mem, rej = {}, {'k': 0, 'dir': 0, 'no_axis': 0}
    for key, a in acc.items():
        if label_mode == 'axis':
            tgt = np.full(N_AX, -1, dtype=np.int8)
            kax = np.zeros(N_AX, dtype=np.int32)
            rdir = np.zeros(N_AX)
            for j in range(N_AX):
                per_tape = a[j]
                if not per_tape:
                    continue
                # within-tape majority -> one vote
                votes = np.array([1 if np.mean(v) > 0.5 else (0 if np.mean(v) < 0.5 else -1)
                                  for v in per_tape.values()])
                votes = votes[votes >= 0]          # a within-tape tie abstains
                n_t = len(votes)
                kax[j] = n_t
                if n_t == 0:
                    continue
                sgn = 2 * votes.astype(np.int64) - 1
                rdir[j] = abs(sgn.sum()) / n_t
                if n_t >= k_min and rdir[j] >= tau_dir:
                    tgt[j] = 1 if sgn.sum() > 0 else 0
            if not np.any(tgt >= 0):
                if kax.max() < k_min:
                    rej['k'] += 1
                else:
                    rej['dir'] += 1
                continue
            mem[key] = {'ax_target': tgt, 'k_ax': kax, 'r_dir': rdir,
                        'k_tapes': len(tapes_seen[key]),
                        'raw_states': np.array(raws[key], dtype=np.int64)}
        else:
            per_tape = a
            votes = []
            for v in per_tape.values():
                vals, cnt = np.unique(v, return_counts=True)
                votes.append(int(vals[cnt.argmax()]))
            votes = np.array(votes)
            n_t = len(votes)
            if n_t < k_min:
                rej['k'] += 1
                continue
            vals, cnt = np.unique(votes, return_counts=True)
            pur = cnt.max() / n_t
            if pur < tau_dir:
                rej['dir'] += 1
                continue
            ab = int(vals[cnt.argmax()])
            mem[key] = {'ax_target': BITS[ab].copy().astype(np.int8),
                        'k_ax': np.full(N_AX, n_t, dtype=np.int32),
                        'r_dir': np.full(N_AX, pur), 'k_tapes': n_t,
                        'raw_states': np.array(raws[key], dtype=np.int64)}
    if shuffle and len(mem) > 1:
        rng = _rng(seed, 4242)
        ks = list(mem.keys())
        perm = rng.permutation(len(ks))
        tg = [mem[k]['ax_target'].copy() for k in ks]
        for i, k in enumerate(ks):
            mem[k]['ax_target'] = tg[perm[i]]
    return mem, rej


# =========================================================================
# Proposal vs verification.
#
# Same-tape flips on death trajectories can, by construction, only produce evidence that points away
# from the action that was taken. The cross-tape direction gate cannot remove this artefact because all
# tapes share the same base action (the artefact is common-mode). Therefore:
#   1. the tail is used only as a proposer: it says where to look, not what is true;
#   2. a candidate correction is re-tested with same-tape counterfactuals on a batch of independent
#      tapes that are not selected by outcome, and is written to memory only if this unconditional
#      paired effect is positive.
# A bad outcome is a search cue, not evidence.
# =========================================================================


def verify_cross_tape(env, vtapes, vtrajs, vindex, pol, key, ax_target,
                      n_max=64, rng=None, paired=True):
    """Paired verification of one candidate correction on independent tapes not selected by outcome.

    For each verification tape that visited key: starting from the first visit, compare on the same tape
    the return of [rewrite the action with the candidate target] vs [the policy acting on its own].
    :returns: dict(mean, se, n, n_fire, mean_fire, n_replays)
    """
    hits = vindex.get(key, [])
    if not hits:
        return {'mean': float('nan'), 'se': float('nan'), 'n': 0, 'n_fire': 0,
                'mean_fire': float('nan'), 'n_replays': 0}
    if len(hits) > n_max:
        rng = rng or np.random.default_rng(0)
        sel = rng.choice(len(hits), size=n_max, replace=False)
        hits = [hits[i] for i in sel]
    if not paired:
        # Independent-sampling version: split the visits in half; one half gives only the rewritten
        #   outcome, the other only the unintervened outcome, and the unpaired difference of means is
        #   used. The total sample size is unchanged, so the only difference is common random numbers.
        rng = rng or np.random.default_rng(0)
        idx = rng.permutation(len(hits))
        ha = [hits[i] for i in idx[:len(idx) // 2]]
        hb = [hits[i] for i in idx[len(idx) // 2:]]
        A_, B_, nrep = [], [], 0
        for (i, t, s) in ha:
            tp, tr = vtapes[i], vtrajs[i]
            a_pol = int(tr['actions'][t])
            a_mem = bits_to_action(np.where(ax_target >= 0, ax_target, BITS[a_pol]))
            if a_mem == a_pol:
                A_.append(tr['reward'])
                continue
            A_.append(env.rollout(tp, pol, force_t=t, force_a=a_mem,
                                  start=(t, s))['reward'])
            nrep += 1
        for (i, t, s) in hb:
            B_.append(vtrajs[i]['reward'])
        if len(A_) < 2 or len(B_) < 2:
            return {'mean': float('nan'), 'se': float('nan'), 'n': 0, 'n_fire': 0,
                    'mean_fire': float('nan'), 'n_replays': nrep}
        A_ = np.asarray(A_, float); B_ = np.asarray(B_, float)
        return {'mean': float(A_.mean() - B_.mean()),
                'se': float(np.sqrt(A_.var(ddof=1) / len(A_) + B_.var(ddof=1) / len(B_))),
                'n': int(len(A_) + len(B_)), 'n_fire': int(len(A_)),
                'mean_fire': float('nan'), 'n_replays': nrep}
    d, fire = [], []
    nrep = 0
    for (i, t, s) in hits:
        tp, tr = vtapes[i], vtrajs[i]
        a_pol = int(tr['actions'][t])
        a_mem = bits_to_action(np.where(ax_target >= 0, ax_target, BITS[a_pol]))
        # baseline = the actual unintervened return of this tape from t on (no replay needed)
        r0 = tr['reward']
        if a_mem == a_pol:
            d.append(0.0)
            fire.append(False)
            continue
        r1 = env.rollout(tp, pol, force_t=t, force_a=a_mem, start=(t, s))
        nrep += 1
        d.append(r1['reward'] - r0)
        fire.append(True)
    d = np.asarray(d, float)
    f = np.asarray(fire, bool)
    return {'mean': float(d.mean()) if len(d) else float('nan'),
            'se': float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'),
            'n': int(len(d)), 'n_fire': int(f.sum()),
            'mean_fire': float(d[f].mean()) if f.any() else float('nan'),
            'n_replays': nrep}


# =========================================================================
# The tail is only a proposer; direction and admission come from unconditional cross-tape verification.
#
#   Direction: tail evidence can by construction only say "do the opposite of what was done", so both
#     target values are tested for each proposed (key, axis) and the unconditioned data choose the
#     direction, not the base action.
#   Power: true effects are around 0.03 while the verification SE at n=64 is about 0.066, so selecting
#     on point estimates at that size selects noise; the pool must be large (n around 400) for the
#     z=1.645 gate to select real effects.
#
# The tail is therefore a search heuristic, and its value can be tested on its own: propose_random
# draws the same candidate budget of (key, axis) pairs at random with an identical verification
# procedure, so the difference in hit rate is the net contribution of tail conditioning.
# =========================================================================

def propose_from_tail(events):
    """Tail proposal: which (key, axis) pairs are worth verifying. No direction."""
    cand = set()
    for e in events:
        for j in range(N_AX):
            if e['ax_target'][j] >= 0:
                cand.add((int(e['key']), int(j)))
    return sorted(cand)


def propose_random(vindex, n_cand, seed=0, min_visits=1):
    """Specificity control: the same candidate budget drawn at random among visited (key, axis) pairs."""
    rng = _rng(seed, 3131)
    pool = [(int(k), int(j)) for k in vindex if len(vindex[k]) >= min_visits
            for j in range(N_AX)]
    if not pool:
        return []
    idx = rng.choice(len(pool), size=min(int(n_cand), len(pool)), replace=False)
    return sorted(pool[i] for i in idx)


def verify_observational(vtrajs, vindex, key, j, v, min_n=40):
    """Observational association evidence (not counterfactual): among trajectories that visited key,
    group by the value of axis j of the action at that step and compare the mean returns. This is
    correlational evidence, confounded by policy and state.

    It is the fair control without counterfactual verification: it shares the candidate (key, axis)
    pairs, the teaching channel and the z gate with the main arm; only the type of evidence differs
    (association vs counterfactual).
    """
    g = {0: [], 1: []}
    for (i, t, s) in vindex.get(key, []):
        tr = vtrajs[i]
        b = int(BITS[int(tr['actions'][t])][j])
        g[b].append(tr['reward'])
    if len(g[0]) < min_n or len(g[1]) < min_n:
        return None
    a = np.asarray(g[v], float)
    b = np.asarray(g[1 - v], float)
    m = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {'mean': float(m), 'se': float(se), 'n': int(len(a) + len(b)),
            'n_replays': 0}


def consolidate_verified_v2(cand_pairs, env, vtapes, vtrajs, vindex, pol,
                            n_max=4000, z=1.645, seed=0, shuffle=False,
                            joint_check=True, min_n=40, no_gate=False,
                            evidence='cf'):
    """For each candidate (key, axis), test both directions on the unconditional verification pool,
    keep the better one and admit it with the z gate.

    :param no_gate: control without selective admission. Using the same counterfactual data, take for
        each (key, axis) the direction with the better point estimate, without the LCB, min_n or the
        joint re-check. This is fitting Q-hat and teaching argmax Q-hat, a naive baseline that differs
        from the main arm only in the admission gate.
    :param evidence: 'cf' (paired counterfactual), 'cf_indep' (independent sampling, same total size),
        'obs' (observational association).
    """
    rng = _rng(seed, 8123)
    by_key = defaultdict(dict)
    stats = {'n_cand': len(cand_pairs), 'n_replays': 0, 'rej_power': 0,
             'rej_sign': 0, 'rej_joint': 0}
    for (k, j) in cand_pairs:
        best = None
        for v in (0, 1):
            solo = np.full(N_AX, -1, dtype=np.int8)
            solo[j] = v
            if evidence == 'obs':
                r = verify_observational(vtrajs, vindex, k, j, v, min_n=min_n)
                if r is None:
                    continue
            else:
                r = verify_cross_tape(env, vtapes, vtrajs, vindex, pol, k, solo,
                                      n_max=n_max, rng=rng,
                                      paired=(evidence != 'cf_indep'))
            stats['n_replays'] += r['n_replays']
            if not np.isfinite(r['mean']) or r['n'] < (1 if no_gate else min_n):
                continue
            if no_gate:
                if best is None or r['mean'] > best[0]:
                    best = (r['mean'], v, r)
                continue
            lcb = r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0)
            if lcb > 0 and (best is None or lcb > best[0]):
                best = (lcb, v, r)
        if best is None:
            stats['rej_sign'] += 1
            continue
        # Store the reliability ingredients separately: amount of evidence n (sufficiency),
        #   lcb/mean (clarity) and the verified effect size.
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
        if joint_check and not no_gate and evidence == 'cf' and len(axes) > 1:
            # joint re-check: the combined action is verified again as a whole
            #   (positive single axes do not imply a positive combined action)
            r = verify_cross_tape(env, vtapes, vtrajs, vindex, pol, k, tgt,
                                  n_max=n_max, rng=rng,
                                  paired=(evidence != 'cf_indep'))
            stats['n_replays'] += r['n_replays']
            ok = (r['n'] >= min_n and np.isfinite(r['mean']) and
                  r['mean'] - z * (r['se'] if np.isfinite(r['se']) else 0.0) > 0)
            if not ok:
                stats['rej_joint'] += 1
                # fall back to a single axis: keep the one that was strongest alone
                bj, bv = None, -np.inf
                for j, (v, _n, _c, _e) in axes.items():
                    solo = np.full(N_AX, -1, dtype=np.int8)
                    solo[j] = v
                    rr = verify_cross_tape(env, vtapes, vtrajs, vindex, pol, k, solo,
                                           n_max=n_max, rng=rng)
                    stats['n_replays'] += rr['n_replays']
                    if np.isfinite(rr['mean']) and rr['mean'] > bv:
                        bj, bv = j, rr['mean']
                if bj is None or bv <= 0:
                    continue
                tgt = np.full(N_AX, -1, dtype=np.int8)
                tgt[bj] = axes[bj][0]
        # the entry keeps the raw states actually seen at this key (GT-B starts from them)
        raws = np.array([h[2] for h in vindex.get(k, [])[:512]], dtype=np.int64)
        if raws.size == 0:
            continue
        m_ = tgt >= 0
        # rel = evidence sufficiency 1 - exp(-k / min_n). Clarity is not included because it has
        #   already been used once in the LCB admission gate.
        rel = (1.0 if no_gate else
               (float(np.mean(1.0 - np.exp(-kax[m_] / max(min_n, 1)))) if m_.any() else 0.0))
        mem[k] = {'ax_target': tgt, 'k_ax': kax, 'r_dir': clar, 'eff_ax': effax,
                  'k_tapes': len(vindex.get(k, [])), 'raw_states': raws,
                  'rel_calc': rel, 'clarity': float(np.mean(clar[m_])) if m_.any() else 0.0,
                  # H = mean verified effect over the admitted axes
                  'eff': float(np.mean(effax[m_])) if m_.any() else 0.0}
    if shuffle and len(mem) > 1:
        r2 = _rng(seed, 4242)
        ks = list(mem.keys())
        perm = r2.permutation(len(ks))
        tg = [mem[kk]['ax_target'].copy() for kk in ks]
        for i, kk in enumerate(ks):
            mem[kk]['ax_target'] = tg[perm[i]]
    return mem, stats
