"""Gumbel-Max SCM sepsis environment with exogenous noise tapes.

Source of the unchanged parts: clinicalml/gumbel-max-scm, branch sim-v2 (MIT license),
  Oberst & Sontag, "Counterfactual Off-Policy Evaluation with Gumbel-Max Structural Causal Models",
  ICML 2019. The transition and reward matrices are the learned parameters shipped with that
  repository, data/diab_txr_mats-replication.pkl (2 mixture components = diabetic or not,
  x 8 actions x 720 observed states).

Additions in this module:
  1. Noise tapes. In the Gumbel-Max SCM
         S_{t+1} = argmax_j [ log p(j | s_t, a_t) + G_{t,j} ],  G_t ~ Gumbel(0,1)^S,
     G_t is exogenous noise. Trajectories are generated here, so G is known and no abduction is
     needed: replaying a different action on the same G gives the exact counterfactual.
  2. Action sampling also reads a tape, U_t ~ U(0,1), via inverse-CDF sampling, so a trajectory is a
     deterministic function of (c, s_0, G, U, pi, intervention). The two random sources are separate.
  3. The lambda dial (disease-driven fraction, the single dose parameter):
         p_lambda(. | s,a) = (1-lambda) p(. | s,a) + lambda (1/A) sum_{a'} p(. | s,a')
     lambda=0 is the original simulator; lambda=1 makes all actions share one transition
     distribution, so under the same G no change of treatment alters the outcome and the avoidable
     rate is exactly 0 (an analytically known negative control). The dial barely changes the death
     rate; it changes how many deaths the clinician could have prevented.

Conventions:
  * 720 observed states; the diabetes state c in {0,1} is hidden from the policy.
  * Termination: entering one of the 416 death states gives r=-1; entering the single discharge state
    gives r=+1; no termination within H steps gives r=0 (censored).
  * Terminal states are absorbing (the upstream tx_mat rows for terminal states are unobserved).
"""
import itertools
import os
from collections import OrderedDict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKL = os.path.join(_HERE, 'data', 'diab_txr_mats-replication.pkl')

N_STATES = 720
N_ACTIONS = 8
N_COMP = 2
DEFAULT_HORIZON = 20

# Raw parameters (cached once per process)
_RAW = {}


def _load_raw():
    if 'tx' not in _RAW:
        import pickle
        with open(_PKL, 'rb') as f:
            d = pickle.load(f)
        _RAW['tx'] = d['tx_mat']            # (2, 8, 720, 720)
        _RAW['r'] = d['r_mat']
        _RAW['p0'] = d['p_initial_state']   # (2, 720)
        _RAW['pm'] = d['p_mixture']         # (2,)
    return _RAW


def num_abnormal_table():
    """Number of abnormal vitals per observed state (severity proxy)."""
    if 'na' not in _RAW:
        import sys
        sys.path.insert(0, os.path.join(_HERE, 'extern'))
        from sepsisSimDiabetes.State import State
        _RAW['na'] = np.array([
            State(state_idx=s, idx_type='obs', diabetic_idx=0).get_num_abnormal()
            for s in range(N_STATES)], dtype=np.int8)
    return _RAW['na']


class Tape(object):
    """One exogenous noise tape. A trajectory is a deterministic function of (tape, policy, intervention).

    G: (H, 720) transition Gumbel noise; U: (H,) uniforms for action sampling; c: hidden diabetes state;
    s0: initial observed state.

    Two storage modes with the same numerical semantics but different bits, chosen by make_tapes(lazy=):
      lazy=False (default): G is held directly.
      lazy=True: only the tape's G child seed is stored; G is generated on first access and cached.
        One tape's G is 20 x 720 float64 = 115 KB, so 30k tapes would take 3.5 GB; lazy generation
        with LRU eviction bounds peak memory.
    """
    __slots__ = ('c', 's0', '_G', 'U', 'tape_id', '_gseed', '_H', '_n', '_uid')
    _LRU = OrderedDict()
    _LRU_MAX = 4096
    _UID = itertools.count()      # cache key; id(self) must not be used because addresses are reused
                                  #   after garbage collection, which would hand a new tape the
                                  #   cached Gumbel noise of an old one.

    def __init__(self, c, s0, G, U, tape_id, gseed=None, H=0, n=0):
        self.c = int(c)
        self.s0 = int(s0)
        self._G = G
        self.U = U
        self.tape_id = int(tape_id)
        self._gseed = gseed
        self._H = int(H)
        self._n = int(n)
        self._uid = next(Tape._UID)

    @property
    def G(self):
        if self._G is not None:
            return self._G
        key = self._uid
        g = Tape._LRU.get(key)
        if g is None:
            g = np.random.default_rng(self._gseed).gumbel(size=(self._H, self._n))
            Tape._LRU[key] = g
            if len(Tape._LRU) > Tape._LRU_MAX:
                Tape._LRU.popitem(last=False)
        else:
            Tape._LRU.move_to_end(key)
        return g


class SepsisSCM(object):
    def __init__(self, lam=0.0, p_diab=0.2, horizon=DEFAULT_HORIZON,
                 kernel_n_samp=0, kernel_seed=0):
        """
        :param lam: disease-driven fraction lambda in [0,1] (see module docstring)
        :param p_diab: diabetes prior (0.2 as in the upstream paper)
        :param horizon: maximum number of steps
        :param kernel_n_samp: if > 0, the kernel used by the verifier is replaced by the MLE from N
                              samples (fidelity dial; 0 = exact kernel). Only an approximate verifier
                              uses this; the ground truth always uses the exact kernel.
        """
        raw = _load_raw()
        tx = raw['tx'].astype(np.float64)
        r = raw['r']
        self.lam = float(lam)
        self.horizon = int(horizon)
        self.p_diab = float(p_diab)

        # -- lambda mixing: move towards the action-averaged marginal --
        if self.lam > 0.0:
            marg = tx.mean(axis=1, keepdims=True)              # (2,1,720,720)
            tx = (1.0 - self.lam) * tx + self.lam * marg
        # numerical cleanup: renormalise rows
        tx = tx / tx.sum(-1, keepdims=True)

        # -- verifier fidelity dial: finite-sample MLE kernel --
        if kernel_n_samp and kernel_n_samp > 0:
            rng = np.random.default_rng(kernel_seed)
            flat = tx.reshape(-1, N_STATES)
            est = np.empty_like(flat)
            for i in range(flat.shape[0]):
                cnt = rng.multinomial(int(kernel_n_samp), flat[i])
                est[i] = cnt / float(kernel_n_samp)
            # Unsampled transitions get probability 0, which can contradict observations; apply
            # Laplace smoothing on the support of the exact kernel only (the verifier must not invent transitions).
            sup = flat > 0
            est = np.where(sup, est + 1.0 / float(kernel_n_samp), 0.0)
            est = est / est.sum(-1, keepdims=True)
            tx = est.reshape(tx.shape)

        self.tx = tx
        # Content-addressed key: tx is fully determined by these four values. Downstream caches
        #   (neural._cum_for) must key on it, not on id(self) (addresses are reused after collection).
        self.tx_key = (float(self.lam), float(self.p_diab),
                       int(kernel_n_samp or 0), int(kernel_seed))
        # termination and reward depend only on the next state
        self.term_reward = r[0, 0, 0, :].astype(np.float64).copy()   # -1 / 0 / +1
        self.is_term = self.term_reward != 0.0

        # initial distribution
        self.p0 = raw['p0'].copy()
        self.p_mixture = np.array([1.0 - self.p_diab, self.p_diab])

        # -- sparsify: reachable next states and their logits for each (c, a, s) --
        with np.errstate(divide='ignore'):
            logp = np.log(tx)
        self._idx = np.empty((N_COMP, N_ACTIONS, N_STATES), dtype=object)
        self._lg = np.empty((N_COMP, N_ACTIONS, N_STATES), dtype=object)
        for c in range(N_COMP):
            for a in range(N_ACTIONS):
                row = tx[c, a]
                lr = logp[c, a]
                for s in range(N_STATES):
                    nz = np.flatnonzero(row[s])
                    self._idx[c, a, s] = nz.astype(np.int32)
                    self._lg[c, a, s] = lr[s, nz].astype(np.float64)

        self.na = num_abnormal_table()

    # -- tape generation --
    def make_tapes(self, n, seed, lazy=False):
        """Generate n independent tapes. The three random streams (component and initial state /
        transition Gumbel / action uniforms) are separated by SeedSequence.spawn."""
        ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        ss_init, ss_G, ss_U = ss.spawn(3)
        r_init = np.random.default_rng(ss_init)
        r_G = np.random.default_rng(ss_G)
        r_U = np.random.default_rng(ss_U)

        cs = r_init.choice(N_COMP, size=n, p=self.p_mixture)
        s0s = np.empty(n, dtype=np.int64)
        for c in range(N_COMP):
            m = cs == c
            if m.any():
                s0s[m] = r_init.choice(N_STATES, size=int(m.sum()), p=self.p0[c])
        H = self.horizon
        tapes = []
        if lazy:
            # one child seed per tape; G is generated on first access and kept in an LRU cache
            gseeds = ss_G.spawn(n)
            for i in range(n):
                tapes.append(Tape(cs[i], s0s[i], None, r_U.random(size=H), i,
                                  gseed=gseeds[i], H=H, n=N_STATES))
        else:
            for i in range(n):
                G = r_G.gumbel(size=(H, N_STATES))
                U = r_U.random(size=H)
                tapes.append(Tape(cs[i], s0s[i], G, U, i))
        return tapes

    # -- deterministic replay --
    def rollout(self, tape, policy, force_t=-1, force_a=-1, c_override=None,
                start=None):
        """Replay on a given tape.

        :param policy: (720, 8) row-stochastic matrix, or callable(s) -> (8,) probabilities
        :param force_t: step at which the action is forced (counterfactual intervention); -1 = none
        :param force_a: the forced action
        :param c_override: use another component for transitions (for a verifier that does not know c)
        :param start: (t0, s0) to start mid-episode (local replay); default starts at step 0
        :returns: dict(states, actions, reward, T, outcome, t0, c)
                  outcome in {'death', 'discharge', 'censored'}
        """
        c = self.c_for(tape) if c_override is None else int(c_override)
        H = self.horizon
        t0, s = (0, tape.s0) if start is None else (int(start[0]), int(start[1]))
        states = [s]
        actions = []
        rew = 0.0
        outcome = 'censored'
        T = t0
        for t in range(t0, H):
            probs = policy[s] if not callable(policy) else policy(s)
            a = int(np.searchsorted(np.cumsum(probs), tape.U[t], side='right'))
            if a >= N_ACTIONS:
                a = N_ACTIONS - 1
            if t == force_t and force_a >= 0:
                a = int(force_a)
            idx = self._idx[c, a, s]
            lg = self._lg[c, a, s]
            s = int(idx[np.argmax(lg + tape.G[t][idx])])
            actions.append(a)
            states.append(s)
            T = t + 1
            if self.is_term[s]:
                rew = float(self.term_reward[s])
                outcome = 'death' if rew < 0 else 'discharge'
                break
        return {'states': np.array(states, dtype=np.int32),
                'actions': np.array(actions, dtype=np.int8),
                'reward': rew, 'T': T, 'outcome': outcome,
                't0': t0, 'c': c}

    def c_for(self, tape):
        return tape.c

    # -- utilities --
    def marginal_tx(self):
        """Marginalise the hidden component under its prior (for a verifier that does not know the diabetes state)."""
        return (self.tx * self.p_mixture[:, None, None, None]).sum(0)
