"""Ground-truth attribution labels for the sepsis SCM.

For each death trajectory, enumerating (step, alternative action) on the same exogenous noise tape
decides whether that death was preventable by the clinician. Two ground truths are reported separately:

  GT-A  same-tape avoidable: there exists (t, a') such that, on the same tape, replacing the action at
        step t by a' and then continuing in closed loop with the same policy no longer ends in death.
        This is a hindsight judgement about this particular episode.

  GT-B  repeatable value: reuse the correction (s_t, a') on independent fresh tapes and test whether
        the conditional mean gain is positive. This is whether the correction should be applied
        again, i.e. what a memory should store. GT-A true with GT-B false is a hindsight-only correction.

Conventions:
  * "Survival" means the outcome is not death (censoring at the horizon counts as alive).
    A stricter "flips to discharge" version is reported as well.
  * The closed-loop continuation uses the same policy that generated the trajectory, and action
    sampling noise comes from the same U tape, so the pre-intervention prefix is identical and the
    post-intervention branch is coupled through common random numbers.
"""
import numpy as np
from .scm import N_ACTIONS


def replay_intervention(env, tape, pol, traj, t, a_alt):
    """Replay on the tape from step t, forcing a_alt at step t and continuing in closed loop."""
    s_t = int(traj['states'][t])
    return env.rollout(tape, pol, force_t=t, force_a=int(a_alt), start=(t, s_t))


def label_trajectory(env, tape, pol, traj, max_t=None):
    """GT-A: enumerate all (t, a') to decide avoidability.

    :returns: dict
        avoidable       bool  a single-step, single-action replacement exists that avoids death
        avoidable_disch bool  stricter: some replacement flips the outcome to discharge
        flips           list[(t, a', outcome)]  all successful replacements
        n_replays       int   enumeration cost (number of counterfactual queries)
    """
    assert traj['outcome'] == 'death'
    T = int(traj['T'])
    hi = T if max_t is None else min(T, int(max_t))
    flips, n = [], 0
    ok_disch = False
    for t in range(hi):
        a0 = int(traj['actions'][t])
        for a in range(N_ACTIONS):
            if a == a0:
                continue
            r = replay_intervention(env, tape, pol, traj, t, a)
            n += 1
            if r['outcome'] != 'death':
                flips.append((t, a, r['outcome']))
                if r['outcome'] == 'discharge':
                    ok_disch = True
    return {'avoidable': len(flips) > 0, 'avoidable_disch': ok_disch,
            'flips': flips, 'n_replays': n, 'T': T}


def batch_label(env, tapes, pol, trajs=None, only_death=True):
    """Roll out the policy on a batch of tapes and label the deaths. Returns (trajs, labels, stats)."""
    if trajs is None:
        trajs = [env.rollout(tp, pol) for tp in tapes]
    labels = [None] * len(tapes)
    n_rep = 0
    for i, (tp, tr) in enumerate(zip(tapes, trajs)):
        if tr['outcome'] == 'death':
            labels[i] = label_trajectory(env, tp, pol, tr)
            n_rep += labels[i]['n_replays']
    deaths = [i for i, tr in enumerate(trajs) if tr['outcome'] == 'death']
    av = [i for i in deaths if labels[i]['avoidable']]
    stats = {'n_tapes': len(tapes), 'n_death': len(deaths),
             'n_avoidable': len(av),
             'avoidable_rate': (len(av) / len(deaths)) if deaths else float('nan'),
             'death_rate': len(deaths) / len(tapes),
             'n_replays': n_rep}
    return trajs, labels, stats


def repeatable_value(env, start_states, a_alt, pol, n_fresh, seed):
    """GT-B: conditional mean gain of reusing the correction (situation -> a_alt) on fresh tapes.

    Draw n_fresh new tapes; for each, the initial observed state is sampled from the empirical
    distribution of `start_states` (the raw states this memory entry has seen), i.e. the same kind of
    situation met again. Compare paired returns of [force a_alt at the first step, then closed loop]
    and [the policy acting on its own] on the same tape (common random numbers), which makes the
    variance of the difference much smaller than for independent runs.

    The reference is no intervention (the policy samples its own epsilon-greedy action), not the
    greedy action: this is the right control for whether to install the memory entry.
    """
    start_states = np.asarray(start_states, dtype=np.int64)
    ss = np.random.SeedSequence([int(seed), int(a_alt), int(start_states[0]),
                                 int(len(start_states))])
    fresh = env.make_tapes(n_fresh, seed=ss)
    pick = np.random.default_rng(ss.spawn(1)[0]).integers(0, len(start_states),
                                                          size=n_fresh)
    d = np.empty(n_fresh)
    for i, tp in enumerate(fresh):
        s0 = int(start_states[pick[i]])
        r1 = env.rollout(tp, pol, force_t=0, force_a=int(a_alt), start=(0, s0))
        r0 = env.rollout(tp, pol, start=(0, s0))
        d[i] = r1['reward'] - r0['reward']
    return {'delta_mean': float(d.mean()),
            'delta_se': float(d.std(ddof=1) / np.sqrt(n_fresh)) if n_fresh > 1 else float('nan'),
            'n': int(n_fresh), 'p_pos': float((d > 0).mean()),
            'p_neg': float((d < 0).mean())}
