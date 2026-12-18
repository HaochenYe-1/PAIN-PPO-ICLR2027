"""PPO with a shared-parameter neural policy, plus the PAIN-PPO correction channel.

Policy input: 11 shared features per observed (projected) state (one-hot heart rate,
systolic blood pressure, oxygen saturation, plus the three treatment flags) -> MLP -> 8 actions.
Because parameters are shared across states, updates on one family of states can move the
policy on another family; this is the interference that the stored memory protects against.

`NeuralPPOPain(arm='none')` is the PPO backbone. Any other `arm` with a non-empty `mem`
adds the PAIN-PPO correction, with these defaults (the configuration used in the paper):

  * correction loss on the stored entries: one-sided hinge  L = sum_j w_j [eta - p_S(j)]_+^2 / sum_j w_j,
    eta = 0.5, w_j = the entry's reliability rel_j; entries with rel_j <= use_thresh (0.05) are skipped;
  * snapshot KL anchor: spill_w * KL(snapshot || current) on the visited non-memory states of the batch
    (spill_w = 5); it is part of g_P, so it shares the cap with the correction;
  * cap: g_teach = alpha * g_P (alpha = 1000), rescaled so that ||g_teach|| <= rho * ||g_A|| (rho = 0.05);
  * the update direction is g_A + g_teach; gradients are clipped to norm 1.0 before the Adam step.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scm import N_ACTIONS, N_STATES
from . import arms as A

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extern'))

N_PROJ = 144
N_FEAT = 11


def _build_features():
    from sepsisSimDiabetes.State import State
    proj = A._tables()['proj']
    feat = np.zeros((N_PROJ, N_FEAT), np.float32)
    for s in range(N_STATES):
        k = int(proj[s])
        st = State(state_idx=s, idx_type='obs', diabetic_idx=0)
        f = np.zeros(N_FEAT, np.float32)
        f[st.hr_state] = 1.0
        f[3 + st.sysbp_state] = 1.0
        f[6 + st.percoxyg_state] = 1.0
        f[8] = st.antibiotic_state
        f[9] = st.vaso_state
        f[10] = st.vent_state
        feat[k] = f
    return feat, proj


FEAT, PROJ = _build_features()
_CUM = {}


def _cum_for(env):
    """Dense cumulative transition table (2, 8, 720, 720) float32 (about 33 MB) for vectorised sampling.

    Used only for training rollouts, which never replay counterfactuals. Lesson construction and
    verification always use the recorded noise tapes, because those must share the same noise.
    The cache key is content-addressed (env.tx_key); a fingerprint is re-checked on every hit.
    """
    k = env.tx_key
    probe = env.tx[0, 0, ::97, ::131].astype(np.float64).copy()
    if k not in _CUM:
        _CUM[k] = (np.cumsum(env.tx.astype(np.float32), axis=-1), probe)
    cum, ref = _CUM[k]
    if not np.array_equal(ref, probe):
        raise AssertionError('_cum_for cache fingerprint mismatch: tx_key collision %r' % (k,))
    return cum


FEAT_T = torch.tensor(FEAT)
LOW_OX_KEY = FEAT[:, 6] < 0.5          # projected states of family A (low oxygen saturation)
LOW_OX_STATE = LOW_OX_KEY[PROJ]


class Net(nn.Module):
    """Default backbone: 11 features -> 64 -> 64 (Tanh), with policy and value heads.

    The parameter creation order is kept constant so that torch.manual_seed gives the same weights for 'mlp64'.
    """

    def __init__(self, hid=64, n_in=N_FEAT, depth=2, act='tanh'):
        super().__init__()
        A = nn.Tanh if act == 'tanh' else nn.ReLU
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hid), A()]
            d = hid
        self.body = nn.Sequential(*layers)
        self.pi = nn.Linear(hid, N_ACTIONS)
        self.v = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


# Backbones: (hidden width, depth, activation, one-hot state input instead of features)
ARCHS = {
    'mlp64':   dict(hid=64,  depth=2, act='tanh', onehot=False),
    'relu256': dict(hid=256, depth=3, act='relu', onehot=False),
    'onehot':  dict(hid=64,  depth=2, act='tanh', onehot=True),
}
ONEHOT_T = torch.eye(N_PROJ)


class NeuralPPOPain(object):
    """PPO (shared parameters) with the PAIN-PPO correction channel.

    arm='none' is the backbone (no correction). Any other arm uses the entries in `self.mem`
    (a dict: projected state key -> entry with 'ax_target', 'rel', 'weight', ...).
    teach_on=False computes g_P (telemetry) but adds no correction.
    """

    def __init__(self, env, seed=0, lr=3e-3, clip=0.2, epochs=4, ent=0.0,
                 arm='none', rho_P=0.05, alpha_teach=1000.0, spill_w=5.0,
                 teach_on=True, eta_teach=0.5, use_thresh=0.05, arch='mlp64'):
        self.env = env
        self.arm = arm
        self.seed = int(seed)
        torch.manual_seed(seed)
        cfg = ARCHS[arch]
        self.arch = arch
        self.X = ONEHOT_T if cfg['onehot'] else FEAT_T      # (144, d_in) inputs for all projected states
        self.net = Net(hid=cfg['hid'], n_in=self.X.shape[1],
                       depth=cfg['depth'], act=cfg['act'])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip, self.epochs, self.ent = clip, epochs, ent
        self.rho_P, self.alpha_teach = rho_P, alpha_teach
        self.spill_w = float(spill_w)       # weight of the snapshot KL anchor inside g_P
        self.teach_on = teach_on
        self.eta_teach = float(eta_teach)   # margin eta of the one-sided hinge
        self.use_thresh = float(use_thresh)  # entries with rel <= use_thresh are not used in the loss
        self._last_FP = 0.0
        self._last_pS = 0.0
        self.fast_collect = True
        self.rng = np.random.default_rng([seed, 17])
        self.mem = {}
        self.mem_frozen = False
        self.snap = None                 # anchor snapshot (policy before the current update)
        self.diag = []
        self.n_cf = 0

    # -- policy matrix ----------------------------------------------------
    def policy_mat(self):
        with torch.no_grad():
            logits, _ = self.net(self.X)
            p = torch.softmax(logits, -1).numpy()
        return p, p[PROJ]

    # -- sampling -----------------------------------------------------------
    def collect(self, n_eps, batch_id, p_init=None):
        """Training rollouts. fast_collect=True: vectorised per step; False: recorded noise tapes."""
        _, pol720 = self.policy_mat()
        if not self.fast_collect:
            tapes = self.env.make_tapes(n_eps, seed=[self.seed, 777, int(batch_id)],
                                        lazy=True)
            if p_init is None:
                trajs = [self.env.rollout(t, pol720) for t in tapes]
            else:
                rng = np.random.default_rng([self.seed, 555, int(batch_id)])
                s0 = rng.choice(N_STATES, size=n_eps, p=p_init)
                trajs = [self.env.rollout(t, pol720, start=(0, int(s)))
                         for t, s in zip(tapes, s0)]
            return tapes, trajs, pol720
        return None, self._collect_fast(n_eps, batch_id, p_init, pol720), pol720

    def _collect_fast(self, n_eps, batch_id, p_init, pol720):
        env = self.env
        CUM = _cum_for(env)
        rng = np.random.default_rng([self.seed, 777, int(batch_id)])
        n = int(n_eps)
        c = rng.choice(2, size=n, p=env.p_mixture)
        p0 = env.p0
        if p_init is None:
            s = np.empty(n, dtype=np.int64)
            for cc in (0, 1):
                m = c == cc
                if m.any():
                    s[m] = rng.choice(N_STATES, size=int(m.sum()), p=p0[cc])
        else:
            s = rng.choice(N_STATES, size=n, p=p_init)
        H = env.horizon
        cum_a = np.cumsum(pol720, axis=1)
        S = np.full((n, H), -1, np.int32)
        Aa = np.full((n, H), -1, np.int8)
        rew = np.zeros(n, np.float64)
        T = np.zeros(n, np.int32)
        act = np.ones(n, bool)
        for t in range(H):
            idx = np.flatnonzero(act)
            if idx.size == 0:
                break
            ss = s[idx]
            u1 = rng.random(idx.size)
            a = np.minimum((cum_a[ss] < u1[:, None]).sum(1), N_ACTIONS - 1)
            rows = CUM[c[idx], a, ss]                      # (m, 720) gathered at once
            u2 = rng.random(idx.size)
            s2 = np.minimum((rows < u2[:, None]).sum(1), N_STATES - 1)
            S[idx, t] = ss
            Aa[idx, t] = a
            T[idx] = t + 1
            s[idx] = s2
            term = env.is_term[s2]
            if term.any():
                fin = idx[term]
                rew[fin] = env.term_reward[s2[term]]
                act[fin] = False
        trajs = []
        for i in range(n):
            k = int(T[i])
            st = np.concatenate([S[i, :k], [s[i]]]).astype(np.int32)
            trajs.append({'states': st, 'actions': Aa[i, :k].copy(),
                          'reward': float(rew[i]), 'T': k,
                          'outcome': ('death' if rew[i] < 0 else
                                      ('discharge' if rew[i] > 0 else 'censored')),
                          't0': 0, 'c': int(c[i])})
        return trajs

    # -- one PPO update with the correction channel ---------------------------
    def update(self, batch_id, n_eps, p_init=None):
        tapes, trajs, _ = self.collect(n_eps, batch_id, p_init)
        S, Ac, R = [], [], []
        for tr in trajs:
            for t in range(len(tr['actions'])):
                S.append(int(PROJ[int(tr['states'][t])]))
                Ac.append(int(tr['actions'][t]))
                R.append(tr['reward'])
        if not S:
            return trajs
        S = torch.tensor(np.array(S), dtype=torch.long)
        Ac = torch.tensor(np.array(Ac), dtype=torch.long)
        R = torch.tensor(np.array(R), dtype=torch.float32)
        X = self.X[S]
        with torch.no_grad():
            logits0, _ = self.net(X)
            logp0 = torch.log_softmax(logits0, -1)[torch.arange(len(S)), Ac]
        # The anchor is a snapshot of the current policy, retaken before every update.
        self.snapshot()
        self._batch_states = torch.unique(S)
        for _ in range(self.epochs):
            # g_P is recomputed in every epoch (the anchor term is zero in the first epoch).
            gP = self._teach_grad()
            logits, v = self.net(X)
            logp = torch.log_softmax(logits, -1)[torch.arange(len(S)), Ac]
            adv = (R - v.detach())
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = torch.exp(logp - logp0)
            l_pi = -torch.min(ratio * adv,
                              torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv).mean()
            l_v = F.mse_loss(v, R)
            ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
            L = l_pi + 0.5 * l_v - self.ent * ent
            gA = torch.autograd.grad(L, list(self.net.parameters()))
            flatA = torch.cat([g.reshape(-1) for g in gA])
            out, d = self._arbitrate(flatA, gP)
            i0 = 0
            self.opt.zero_grad()
            for p in self.net.parameters():
                n = p.numel()
                p.grad = out[i0:i0 + n].view_as(p).clone()
                i0 += n
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        self.diag.append({'batch': batch_id, 'n_mem': len(self.mem), **d})
        return trajs

    # -- correction gradient g_P (hinge on the stored entries + snapshot KL anchor) --
    def _teach_grad(self):
        if not self.mem or self.arm == 'none':
            return None
        keys, masks, w = [], [], []
        for k, m in self.mem.items():
            t = m['ax_target']
            ok = np.array([np.all(A.BITS[a][t >= 0] == t[t >= 0]) for a in range(N_ACTIONS)])
            if ok.all() or not ok.any():
                continue
            rel_i = float(m.get('rel', 1.0))
            if rel_i <= self.use_thresh:      # weak evidence does not enter the loss
                continue
            rel_i = float(m.get('weight', rel_i))
            keys.append(k)
            masks.append(ok)
            w.append(rel_i)                   # per-entry weight = evidence strength
        if not keys:
            return None
        Xk = self.X[torch.tensor(keys, dtype=torch.long)]
        M = torch.tensor(np.array(masks))
        W = torch.tensor(np.array(w), dtype=torch.float32)
        logits, _ = self.net(Xk)
        p = torch.softmax(logits, -1)
        pS = (p * M).sum(-1)                  # probability of the verified action set
        # One-sided hinge with margin eta: L = sum w * [eta - p_S]_+^2 / sum w
        eta = torch.full_like(pS, self.eta_teach)
        viol = torch.clamp(eta - pS, min=0.0)
        L = (W * viol.pow(2)).sum() / W.sum()
        with torch.no_grad():
            # F_P: graded violation (telemetry only)
            _den = eta.clamp_min(1e-9)
            self._last_FP = float((W * torch.clamp(viol / _den, 0, 1)).sum()
                                  / W.sum())
            self._last_pS = float(pS.mean())
        if self.spill_w > 0 and self.snap is not None:
            # Snapshot KL anchor on the non-memory states visited in this batch.
            ks = set(keys)
            vis = getattr(self, '_batch_states', None)
            pool = ([int(x) for x in vis.tolist() if int(x) not in ks]
                    if vis is not None else [k for k in range(N_PROJ) if k not in ks])
            if not pool:
                pool = [k for k in range(N_PROJ) if k not in ks]
            other = torch.tensor(pool, dtype=torch.long)
            lp = torch.log_softmax(self.net(self.X[other])[0], -1)
            L = L + self.spill_w * F.kl_div(lp, self.snap[other], reduction='batchmean')
        # The value head gets no gradient from this loss; fill its entries with zeros.
        ps = list(self.net.parameters())
        g = torch.autograd.grad(L, ps, allow_unused=True)
        return torch.cat([(x if x is not None else torch.zeros_like(p_)).reshape(-1)
                          for x, p_ in zip(g, ps)]).detach()

    def _arbitrate(self, gA, gP):
        """Return (g_A + g_teach, telemetry), with g_teach = alpha * g_P capped at rho * ||g_A||."""
        d = {'gA': float(gA.norm()), 'gP_raw': 0.0, 'g_teach': 0.0,
             'R_P': 0.0, 'F_P': 0.0, 'cos': 0.0}
        if gP is None:
            return gA, d
        d['gP_raw'] = float(gP.norm())
        R_P, F_P = self._reliability()
        d['R_P'], d['F_P'] = R_P, F_P
        _na, _np_ = float(gA.norm()), float(gP.norm())
        d['cos'] = (float(torch.dot(gA, gP)) / (_na * _np_ + 1e-12)) if (_na > 0 and _np_ > 0) else 0.0
        gt = self.alpha_teach * gP
        cap = self.rho_P * float(gA.norm())
        if float(gt.norm()) > cap:
            gt = gt * (cap / (float(gt.norm()) + 1e-12))
        if not self.teach_on:
            gt = gt * 0.0
        d['g_teach'] = float(gt.norm())
        return gA + gt, d

    def _reliability(self):
        """Telemetry: R_P = mean reliability of the stored entries; F_P = graded violation of the hinge."""
        if not self.mem:
            return 0.0, 0.0
        rel = [float(m.get('rel', 1.0)) for m in self.mem.values()]
        return (float(np.mean(rel)) if rel else 0.0), float(self._last_FP)

    def snapshot(self):
        with torch.no_grad():
            logits, _ = self.net(self.X)
            self.snap = torch.softmax(logits, -1)
