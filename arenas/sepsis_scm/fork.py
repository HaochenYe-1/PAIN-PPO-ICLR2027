"""Retention fork: does a learned correction survive later training on other states?

First (once per seed): warm start on family A, build the memory on family A, learn the corrections
together with PPO, save the fork point (policy, optimiser state, memory, and m_j = p_S of each entry at the fork).
Then (one task per seed, fraction f, group, rho): from the fork point, train on family B only for n2 updates;
samples at the stored states are kept in the PPO batch with probability f; every 100 updates the returns on
families A and B and the probability of the verified side at the stored states are measured.

Groups (ARM_CFG): none (no memory), replay (plain replay, -sum w log p_S), replay2 (two-sided (m - p_S)^2),
pain1 (PAIN-PPO, one-sided [m - p_S]_+^2). The margin m_j is the entry's p_S at the fork. No snapshot anchor (spill_w = 0).
The runner is experiments/retention_fork/.
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from arenas.sepsis_scm.neural import NeuralPPOPain, PROJ, N_ACTIONS
from arenas.sepsis_scm import arms as A_

ARM_CFG = {  # group -> (arm, margin_mode, teach_on)
    'none':    ('none', None, False),     # no memory
    'replay':  ('pain', 'ce', True),      # plain replay of the verified side: -sum w log p_S (no margin)
    'replay2': ('pain', 'two', True),     # two-sided: sum w (m - p_S)^2
    'pain1':   ('pain', 'one', True),     # PAIN-PPO: one-sided sum w [m - p_S]_+^2
}


class ForkPain(NeuralPPOPain):
    """Overrides only the teaching loss. The target m_j is mem[k]['m'] (eta_teach if missing, which equals
    the parent's loss); margin_mode='one' gives [m - p_S]_+^2, 'two' gives (m - p_S)^2, 'ce' gives plain
    replay -log p_S. Arbitration and sampling are inherited from the parent."""
    margin_mode = 'one'
    keep_frac = 1.0                 # fraction of samples at lesson states kept in the PPO batch (1 = identical to the parent)
    drop_keys = frozenset()
    n_lesson_raw = 0; n_lesson_kept = 0

    def collect(self, n_eps, batch_id, p_init=None):
        """Sample as usual, then remove the dropped (state, action) steps from each episode (rewards unchanged), which removes those samples from the PPO loss only."""
        tapes, trajs, pol = super().collect(n_eps, batch_id, p_init)
        self._raw_trajs = trajs
        if not self.drop_keys:
            return tapes, trajs, pol
        rng = np.random.default_rng([self.seed, 99173, int(batch_id)])       # separate random stream; the sampling stream is untouched
        out = []
        for tr in trajs:
            T = len(tr['actions']); st = tr['states']; keep = []
            for t in range(T):
                if int(PROJ[int(st[t])]) in self.drop_keys:
                    self.n_lesson_raw += 1
                    if self.keep_frac >= 1.0 or rng.random() < self.keep_frac:
                        keep.append(t); self.n_lesson_kept += 1
                else:
                    keep.append(t)
            if len(keep) == T:
                out.append(tr); continue
            tr2 = dict(tr)
            tr2['states'] = np.concatenate([np.asarray(st)[keep], np.asarray(st)[T:]]).astype(np.int32)
            tr2['actions'] = np.asarray(tr['actions'])[keep]
            out.append(tr2)
        return tapes, out, pol

    def _teach_grad(self):
        if not self.mem or self.arm == 'none':
            return None
        keys, masks, w, tg = [], [], [], []
        for k, m in self.mem.items():
            t = m['ax_target']
            ok = np.array([np.all(A_.BITS[a][t >= 0] == t[t >= 0]) for a in range(N_ACTIONS)])
            if ok.all() or not ok.any():
                continue
            rel_i = float(m.get('rel', 1.0))
            if rel_i <= self.use_thresh:
                continue
            rel_i = float(m.get('weight', rel_i))
            keys.append(k); masks.append(ok); w.append(rel_i)
            tg.append(float(m.get('m', self.eta_teach)))
        if not keys:
            return None
        assert self.spill_w == 0, 'ForkPain supports spill_w = 0 only'
        Xk = self.X[torch.tensor(keys, dtype=torch.long)]
        M = torch.tensor(np.array(masks))
        W = torch.tensor(np.array(w), dtype=torch.float32)
        eta = torch.tensor(np.array(tg), dtype=torch.float32)
        logits, _ = self.net(Xk)
        pS = (torch.softmax(logits, -1) * M).sum(-1)
        viol1 = torch.clamp(eta - pS, min=0.0)
        if self.margin_mode == 'ce':                        # plain replay: keep maximising the probability of the verified side (no cap)
            L = -(W * torch.log(pS.clamp_min(1e-8))).sum() / W.sum()
        else:
            dev = (eta - pS) if self.margin_mode == 'two' else viol1
            L = (W * dev.pow(2)).sum() / W.sum()
        with torch.no_grad():
            self._last_FP = float((W * torch.clamp(viol1 / eta.clamp_min(1e-9), 0, 1)).sum() / W.sum())
            self._last_pS = float(pS.mean())
        ps = list(self.net.parameters())
        g = torch.autograd.grad(L, ps, allow_unused=True)
        return torch.cat([(x if x is not None else torch.zeros_like(p_)).reshape(-1)
                          for x, p_ in zip(g, ps)]).detach()


def lesson_ps(agent, mem):
    """p_S on each valid lesson (same filter as _teach_grad); returns {key: p_S} and the argmax violation rate."""
    pm, _ = agent.policy_mat()
    ps, bad = {}, 0
    for k, m in mem.items():
        t = m['ax_target']
        ok = np.array([np.all(A_.BITS[a][t >= 0] == t[t >= 0]) for a in range(N_ACTIONS)])
        if ok.all() or not ok.any():
            continue
        ps[int(k)] = float(pm[k][ok].sum()); bad += int(not ok[int(pm[k].argmax())])
    return ps, (bad / len(ps) if ps else float('nan'))


def seeds_of(s):
    a, b = (s.split('-') + [None])[:2]
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(',')]
