"""Fork protocol and read-only telemetry for main_ret.py.

With no environment variable set, every hook is a no-op apart from the telemetry, and main_ret.py trains exactly
as main.py does.

Environment variables:
  FORK_AT=<u>             update index (counted from 0) at which the run forks; -1 or unset = no fork
  FORK_BACKBONE=rc|ppo    objective from update FORK_AT on: rc keeps Return Capping, ppo turns the cap off
                          (plain PPO on the mean return)
  FORK_PAIN=on|off|kept|frozen
                          Pain channel from update FORK_AT on (PainPPO only):
                            on      unchanged;
                            off     replay, ledger and gate keep running (same random-number use as on), but the
                                    teaching set is emptied, so every minibatch takes the plain PPO step;
                            kept    the live memory stays in force as a one-sided retention constraint
                                    mean([m - pi(a* | s)]_+^2) with the same capped correction: m is the probability
                                    of the entry's action at the first minibatch after the fork, and entries first
                                    authorized after the fork get m = FORK_ETA_NEW;
                            frozen  as kept, but the constrained entries are frozen at the authorized set of update
                                    FORK_AT - 1
  FORK_RHO=<x>            rho_P of the retention constraint (default 1.0)
  FORK_ETA_NEW=<x>        target probability of entries first authorized after the fork (default 0.9)
  SNAP_DIR=<dir>          write hooks.jsonl (one telemetry record per update) and policy snapshots here
  SNAP_FORK=<u>           snapshot schedule: every update from SNAP_FORK - 1 on, plus every update u with
                          u % 10 == 9; the authorized set of update SNAP_FORK - 1 is saved as cohort.npz
                          (default FORK_AT)
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F


class RetentionHooks:
    def __init__(self, policy):
        e = os.environ
        self.p = policy
        self.fork = int(e.get('FORK_AT', '-1'))
        self.backbone_after = e.get('FORK_BACKBONE', 'rc')
        self.pain_after = e.get('FORK_PAIN', 'on')
        self.retain_rho = float(e.get('FORK_RHO', '1.0'))
        self.eta_new = float(e.get('FORK_ETA_NEW', '0.9'))
        self.snap = e.get('SNAP_DIR', '')
        self.snap_fork = int(e.get('SNAP_FORK', str(self.fork)))
        assert self.backbone_after in ('rc', 'ppo'), self.backbone_after
        assert self.pain_after in ('on', 'off', 'kept', 'frozen'), self.pain_after
        self.is_pain = hasattr(policy, 'ledger')
        self.retain = self.pain_after in ('kept', 'frozen')
        self.live = self.pain_after == 'kept'
        assert not self.retain or (self.is_pain and self.fork >= 1), "kept / frozen need PainPPO and FORK_AT >= 1"
        self.teach_off = False
        self.cur_u = -1
        self.n_pain = 0; self.n_sub = 0
        self.ret_X = None; self.ret_A = None; self.ret_K = None
        self.m_ref = None
        self._live = (None, None, None)
        self.ret_n = 0; self.ret_viol_frac = 0.0
        self._frozen_fp0 = None
        if self.snap:
            os.makedirs(self.snap, exist_ok=True)
        if self.is_pain:
            self._install(policy)

    def _install(self, policy):
        # Instance attributes shadow the bound methods: BasePolicy.train calls self.preprocess_batch and
        # self.optimize_model.
        _pre, _opt = policy.preprocess_batch, policy.optimize_model

        def pre(td):
            _pre(td)
            first = (policy._epoch_in_batch - 1) % max(1, int(policy.epochs_per_batch)) == 0
            if self.teach_off:
                if first:
                    # PainPPO rebuilds the teaching set only in the first epoch of each batch.
                    self._live = (policy._EX, policy._EA, policy._EK)
                policy._EX = None; policy._EA = None; policy._EK = None

        def opt(sb):
            self.n_sub += 1
            if policy._EX is not None:
                self.n_pain += 1
            if self.retain and self.forked(self.cur_u) and (self.ret_X is not None or self.live):
                return self._retain_step(sb)
            _opt(sb)

        policy.preprocess_batch = pre; policy.optimize_model = opt
        self._opt = _opt
        # Telemetry around the capped correction: reads its inputs and output, returns the output unchanged.
        mod = sys.modules[type(policy).__module__]
        assert hasattr(mod, 'capped_correction'), mod
        self._mod = mod
        _orig = mod.capped_correction
        self.c_calls = 0; self.c_nz = 0; self.c_bind = 0; self.c_ratio = 0.0; self.c_bshare = 0.0
        self.tel = self._tel_new()

        def _corr(gA, gP, rho_P, alpha_teach):
            self.c_calls += 1
            nP = float(gP.norm()); nA = float(gA.norm())
            if nP >= 1e-12 and rho_P > 0:
                nT = alpha_teach * nP; cap = rho_P * nA
                self.c_bind += int(nT > cap)
                self.c_ratio += min(nT, cap) / (nA + 1e-12)
                self.c_nz += 1
                if nT > cap: self.c_bshare += cap / (nA + 1e-12)
            out = _orig(gA, gP, rho_P, alpha_teach)
            if nP >= 1e-12 and rho_P > 0:
                self._tel_acc(gA, gP, out, nA, nP)
            return out

        mod.capped_correction = _corr

    @staticmethod
    def _tel_new():
        return dict(n=0, cos_sum=0.0, ts_sum=0.0, ts_max=0.0, ps_n=0, ps_sum=0.0, ps_first=None)

    def _tel_acc(self, gA, gP, out, nA, nP):
        T = self.tel
        T['n'] += 1
        T['cos_sum'] += float(torch.dot(gA, gP)) / (nA * nP + 1e-12)
        ts = float((out - gA).norm()) / (nA + 1e-12)
        T['ts_sum'] += ts; T['ts_max'] = max(T['ts_max'], ts)
        ps = getattr(self.p, '_tele_pstar', None)
        if ps is not None:
            T['ps_n'] += 1; T['ps_sum'] += ps
            if T['ps_first'] is None: T['ps_first'] = ps

    def _retain_step(self, sb):
        """One-sided retention constraint with the same capped correction, clip and Adam step as PainPPO."""
        p = self.p
        if self.live:
            X, A, K = self._live
            if X is None:
                return self._opt(sb)
        else:
            X, A, K = self.ret_X, self.ret_A, self.ret_K
        loss_vals = p.loss_module(sb)
        La = loss_vals["loss_objective"] + loss_vals["loss_critic"] + loss_vals["loss_entropy"]
        logits = p.policy_net(X)
        pa = F.softmax(logits, -1).gather(1, A[:, None])[:, 0]
        keys = list(zip(K.tolist(), A.tolist()))
        if self.m_ref is None:
            # First minibatch after the fork: the target of each entry (cell, action) is the mean of p(a*)
            # over its stored observations.
            acc = {}
            for k, v in zip(keys, pa.detach().tolist()): acc.setdefault(k, []).append(v)
            self.m_ref = {k: float(np.mean(v)) for k, v in acc.items()}
        m = torch.tensor([self.m_ref.get(k, self.eta_new) for k in keys], dtype=pa.dtype, device=pa.device)
        psi = m - pa
        lp = (torch.clamp(psi, min=0.0) ** 2).mean()
        ps = list(p.loss_module.parameters())
        gA = torch.autograd.grad(La, ps, retain_graph=True, allow_unused=True)
        gP = torch.autograd.grad(lp, ps, allow_unused=True)
        fa = torch.cat([g.reshape(-1) if g is not None else torch.zeros(q.numel(), device=p.device) for g, q in zip(gA, ps)])
        fp = torch.cat([g.reshape(-1) if g is not None else torch.zeros(q.numel(), device=p.device) for g, q in zip(gP, ps)])
        with torch.no_grad():
            viol = float((psi > 0).float().mean().item())
        out = self._mod.capped_correction(fa.cpu(), fp.cpu(), self.retain_rho, p.alpha_teach)
        out = out.to(p.device)
        p.optimizer.zero_grad(); i0 = 0
        for q in ps:
            n = q.numel(); q.grad = out[i0:i0 + n].view_as(q).clone(); i0 += n
        torch.nn.utils.clip_grad_norm_(p.loss_module.parameters(), p.max_grad_norm)
        p.optimizer.step(); p.optimizer.zero_grad()
        self.ret_n += 1; self.ret_viol_frac += viol

    def _cohort(self):
        """The current authorized teaching set as numpy arrays (observations, actions, cells)."""
        p = self.p
        if p._EX is None:
            n_obs = int(getattr(p, '_n_obs', 65))
            return np.zeros((0, n_obs), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)
        return p._EX.cpu().numpy().copy(), p._EA.cpu().numpy().copy(), np.array(p._EK, np.int64)

    def _frozen_fingerprint(self):
        h = hashlib.sha256()
        for a in (self.ret_X, self.ret_A, self.ret_K):
            if a is None:
                h.update(b'None'); continue
            a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(np.ascontiguousarray(a).tobytes())
        mref = '' if self.m_ref is None else json.dumps(sorted([int(k[0]), int(k[1]), float(v)] for k, v in self.m_ref.items()))
        h.update(mref.encode())
        return h.hexdigest()

    def forked(self, u):
        return self.fork >= 0 and u >= self.fork

    def cap_active(self, u):
        return not (self.forked(u) and self.backbone_after == 'ppo')

    def begin_update(self, u):
        if self.forked(u) and self.pain_after != 'on':
            self.teach_off = True
        self.cur_u = u
        self._n0 = self.n_pain; self._s0 = self.n_sub
        self._cc0 = getattr(self, 'c_calls', 0); self._cz0 = getattr(self, 'c_nz', 0)
        self._cb0 = getattr(self, 'c_bind', 0); self._cr0 = getattr(self, 'c_ratio', 0.0)
        self._cs0 = getattr(self, 'c_bshare', 0.0)
        if self.is_pain: self.tel = self._tel_new()
        self._rn0 = self.ret_n; self._rv0 = self.ret_viol_frac

    def end_update(self, u):
        p = self.p
        rec = dict(u=u, n_pain=self.n_pain - self._n0, n_sub=self.n_sub - self._s0,
                   cap_on=self.cap_active(u), teach_off=self.teach_off,
                   n_auth=int(getattr(p, 'n_auth', 0)), n_ev=int(getattr(p, 'n_ev', 0)),
                   cf_steps=int(getattr(p, 'cf_steps', 0)), n_replays=getattr(p, 'n_replays', None))
        if self.is_pain:
            calls = self.c_calls - self._cc0; nb = self.c_bind - self._cb0; T = self.tel; n = T['n']
            rec.update(corr_calls=calls, corr_nz_calls=self.c_nz - self._cz0, corr_cap_bind=nb,
                       corr_over_gA_mean=(self.c_ratio - self._cr0) / max(1, calls),
                       corr_bind_share_mean=((self.c_bshare - self._cs0) / nb if nb else None),
                       rho_P=float(p.rho_P),
                       corr_share_mean=(T['ts_sum'] / n if n else None), corr_share_max=(T['ts_max'] if n else None),
                       cos_gA_gP_mean=(T['cos_sum'] / n if n else None),
                       pstar_first=T['ps_first'], pstar_mean=(T['ps_sum'] / T['ps_n'] if T['ps_n'] else None))
        if self.retain:
            if u == self.fork - 1:
                # Frozen content = the authorized set of the last update before the fork.
                X, A, K = self._cohort()
                if len(A):
                    self.ret_X = torch.as_tensor(X, device=p.device); self.ret_A = torch.as_tensor(A, device=p.device)
                    self.ret_K = K
                rec.update(retain_rows=int(len(A)), retain_keys=int(len(set(K.tolist()))))
            if self.forked(u):
                nr = self.ret_n - self._rn0
                LX, LA, LK = self._live
                rec.update(retain_n=nr, retain_viol_frac_mean=((self.ret_viol_frac - self._rv0) / nr if nr else None),
                           live_rows=(0 if LA is None else int(len(LA))),
                           live_keys=(0 if LK is None else int(len(set(np.asarray(LK).tolist())))),
                           frozen_rows=(0 if self.ret_A is None else int(len(self.ret_A))),
                           m_ref_entries=(0 if self.m_ref is None else len(self.m_ref)))
                if not self.live:
                    fpr = self._frozen_fingerprint()
                    if self.m_ref is not None and self._frozen_fp0 is None:
                        self._frozen_fp0 = (u, fpr)
                    elif self._frozen_fp0 is not None:
                        assert fpr == self._frozen_fp0[1], f"frozen content changed after the fork (u{u} vs u{self._frozen_fp0[0]})"
        if self.snap and self.snap_fork >= 0:
            if u >= self.snap_fork - 1 or u % 10 == 9:
                torch.save(p.policy_net.state_dict(), os.path.join(self.snap, f'u{u:03d}.pt'))
            if u == self.snap_fork - 1 and self.is_pain:
                X, A, K = self._cohort()
                np.savez(os.path.join(self.snap, 'cohort.npz'), X=X, A=A, K=K)
                rec['cohort_rows'] = int(len(A)); rec['cohort_keys'] = int(len(set(K.tolist())))
        if self.snap:
            with open(os.path.join(self.snap, 'hooks.jsonl'), 'a') as f:
                f.write(json.dumps(rec) + '\n')
