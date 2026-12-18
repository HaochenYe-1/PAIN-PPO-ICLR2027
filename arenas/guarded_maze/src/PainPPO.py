"""PAIN-PPO on the Guarded Maze, inside the Return Capping code base.

PainPPO subclasses the upstream PPO policy. The environment, the training loop, the PPO loss, GAE and the
value network are unchanged. The Pain channel enters through two methods:

  preprocess_batch  memory refresh, once per training batch:
                    Gate 1, tail screening: the worst q_tail share of the batch's episodes;
                    Gate 2, paired replay: at n_probe random steps of each tail episode, the executed action and
                            every other action are replayed from the recorded environment state with common
                            random numbers, and the action with the largest positive gain is recorded;
                    Gate 3, recurrence: an entry (grid cell) is authorized when at least k_min distinct episodes
                            support it and the gain-weighted share of its leading action is at least purity.
  optimize_model    the PPO gradient g_A plus the norm-capped correction
                    g_corr = min(alpha_teach * ||g_P||, rho_P * ||g_A||) * g_P / ||g_P||,
                    where g_P is the gradient of the one-sided loss mean([eta - pi(a* | s)]_+^2) over the stored
                    observations of the authorized entries.

Environment steps spent on replays are counted in self.cf_steps (the upstream training loop counts only the
training batch). Only the continuous variant guarded_maze_cesor is supported.
"""
import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from policies.PPO import PPO


def capped_correction(gA, gP, rho_P, alpha_teach):
    """Return g_A + g_corr with g_corr = alpha_teach * g_P rescaled to norm at most rho_P * ||g_A||."""
    nA = float(gA.norm()); nP = float(gP.norm())
    if nP < 1e-12:
        return gA.clone()
    gt = alpha_teach * gP
    if rho_P <= 0.0:
        return gA.clone()
    cap = rho_P * nA
    if float(gt.norm()) > cap:
        gt = gt * (cap / (float(gt.norm()) + 1e-12))
    return gA + gt


class PainPPO(PPO):
    def __init__(self, *a, q_tail=0.05, n_probe=4, rho_P=1.0, alpha_teach=1000.0,
                 k_min=2, purity=0.6, eta=0.5, gain_eps=0.0, replay_crn=True, cf_seed=12345, **kw):
        super().__init__(*a, **kw)
        self.q_tail = q_tail; self.n_probe = n_probe
        self.rho_P = rho_P; self.alpha_teach = alpha_teach
        self.k_min = k_min; self.purity = purity
        self.eta = float(eta)
        self.gain_eps = float(gain_eps); assert self.gain_eps >= 0.0, self.gain_eps
        # Ledger: per cell, the summed verified gain of each corrective action, the set of distinct
        # (batch, episode) pairs that supported the cell, and up to 64 stored observations per action.
        self.ledger = {}; self.ledn = {}; self.ledobs = {}
        self.ledtapes = {}
        self.replay_crn = bool(replay_crn)
        self.cf_steps = 0; self.n_ev = 0; self.n_gain_rejected = 0; self.n_replays = 0
        self._rng = np.random.RandomState(cf_seed)
        self._epoch_in_batch = 0
        self._EX = None; self._EA = None; self._EK = None
        self._n_obs = self.env.observation_space.shape[0]
        assert self.env.__class__.__name__ == 'GuardedMazeCeSoR', 'PainPPO supports guarded_maze_cesor only'
        self._ncol = self.env.map.shape[1]
        self._wall = 1
        sc = self.env.reset_state_cell
        self._start_key = int(sc[0]) * self._ncol + int(sc[1])
        self._install_tape()

    # Recording: before every env.step, store the full environment state of that frame. The guard draw,
    # the step counter and the spotted flag are not part of the observation, so replay needs this tape.
    # Recording does not change any value.
    def _install_tape(self):
        e = self.env
        if getattr(e, '_pain_taped', False): return
        e._pain_taped = True
        self._tape = []; self._taping = True
        _orig_step = e.step
        def step(action, *a, **kw):
            if self._taping:
                self._tape.append(self._snap())
            return _orig_step(action, *a, **kw)
        e.step = step

    def _snap(self):
        e = self.env
        return (np.array(e.state_xy, copy=True), np.array(e.state_cell, copy=True),
                np.array(e.state, copy=True), e.nsteps, e.tot_reward,
                e.is_long_path, e.spotted, e.curr_guard, e.curr_cost)

    def _restore(self, s):
        e = self.env
        (e.state_xy, e.state_cell, e.state, e.nsteps, e.tot_reward,
         e.is_long_path, e.spotted, e.curr_guard, e.curr_cost) = (
            np.array(s[0], copy=True), np.array(s[1], copy=True), np.array(s[2], copy=True),
            s[3], s[4], s[5], s[6], s[7], s[8])
        e.state_traj = [np.reshape(e.state_xy, (1, e.state_xy.size))]

    def _decode(self, o):
        """Observation = one-hot cell (64) followed by the accumulated return / 256; returns (row, col) and the return."""
        n = self._ncol; i = int(np.argmax(o[:n * n]))
        return (i // n, i % n), float(o[n * n]) * self.env.reward_normalisation

    def _replay_cesor(self, j, a_first, gseed, tmax):
        """Replay from the recorded state of frame j: first action a_first, then the current policy to the end.
        Common random numbers: the environment noise comes from RandomState(gseed) and the policy's action
        sampling from a torch generator seeded with gseed, both shared by all actions compared at this decision;
        the guard draw comes from the tape, so every alternative faces the same guard realization. The global
        torch random state is restored afterwards, so replays do not shift the training stream."""
        self.n_replays += 1
        if not self.replay_crn:
            return self._replay_body(j, a_first, gseed, tmax)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(gseed))
            return self._replay_body(j, a_first, gseed, tmax)

    def _replay_body(self, j, a_first, gseed, tmax):
        e = self.env
        saved = self._snap(); saved_rng = e.rng
        self._taping = False
        e.rng = np.random.RandomState(gseed)
        try:
            self._restore(self._tape[j])
            tot = e.tot_reward; a = int(a_first)
            for _ in range(tmax):
                _, r, done, _ = e.step(a)
                self.cf_steps += 1
                tot += r * e.reward_normalisation
                if done: break
                ob = e.get_augmented_obs(e.get_obs())
                st = torch.as_tensor(ob, device=self.device).unsqueeze(0)
                mk = torch.ones(1, e.action_space.n, dtype=torch.bool, device=self.device)
                aa, _ = self.select_action(st, mk); a = int(aa.item())
        finally:
            e.rng = saved_rng
            self._restore(saved)
            self._taping = True
        return tot

    def preprocess_batch(self, tensordict_data: TensorDict):
        super().preprocess_batch(tensordict_data)
        if self._epoch_in_batch % self.epochs_per_batch != 0:
            self._epoch_in_batch += 1; return
        self._epoch_in_batch += 1
        _batch_id = (self._epoch_in_batch - 1) // max(1, int(self.epochs_per_batch))
        d = tensordict_data.reshape(-1)
        obs = d['observation'].cpu().numpy(); act = d['action'].cpu().numpy()
        fr = d['final_return'].cpu().numpy()
        n = self._ncol
        if len(self._tape) != len(obs):
            raise RuntimeError(f"tape and batch are misaligned: tape={len(self._tape)} frames={len(obs)}")
        # Episode boundaries from the observation: the first frame of an episode is the start cell with zero return.
        start_i = self._start_key
        heads = [i for i in range(len(obs))
                 if int(np.argmax(obs[i][:n * n])) == start_i and abs(float(obs[i][n * n])) < 1e-9]
        if not heads: heads = [0]
        bnds = heads + [len(obs)]
        eps = [(bnds[i], bnds[i+1]) for i in range(len(bnds)-1) if bnds[i+1] > bnds[i]]
        rets = np.array([fr[s] for (s, _) in eps])
        # Gate 1: tail screening.
        kt = max(1, int(np.ceil(self.q_tail * len(eps))))
        for ei in np.argsort(rets)[:kt]:
            s0, s1 = eps[ei]; L = s1 - s0
            if L < 2: continue
            for t in self._rng.choice(L, size=min(self.n_probe, L), replace=False):
                j = s0 + int(t)
                cell, acc = self._decode(obs[j])
                if self.env.map[cell] == self._wall: continue
                gseed = int(self._rng.randint(1, 2**31 - 1))
                tmax = self.env.max_steps - int(self._tape[j][3])
                if tmax < 1: continue
                rep = lambda a: self._replay_cesor(j, a, gseed, tmax)
                key = int(self._tape[j][1][0]) * self._ncol + int(self._tape[j][1][1])
                # Gate 2: paired replay of the executed action and every alternative.
                R0 = rep(int(act[j]))
                best = None
                for alt in range(self.env.action_space.n):
                    if alt == int(act[j]): continue
                    Rf = rep(alt)
                    if Rf - R0 > 1e-9 and (best is None or Rf - R0 > best[0]): best = (Rf - R0, alt)
                if best is None: continue
                if self.gain_eps > 0.0 and best[0] <= self.gain_eps:
                    self.n_gain_rejected += 1; continue
                # Record the verified correction in the ledger.
                c = self.ledger.setdefault(key, {}); c[best[1]] = c.get(best[1], 0.0) + best[0]
                self.ledn[key] = self.ledn.get(key, 0) + 1; self.n_ev += 1
                self.ledtapes.setdefault(key, set()).add((_batch_id, int(ei)))
                ob_list = self.ledobs.setdefault(key, {}).setdefault(best[1], [])
                if len(ob_list) < 64: ob_list.append(np.array(obs[j], copy=True))
        # Gate 3: recurrence over distinct episodes and agreement of the gain-weighted vote.
        ev = []
        for k, c in self.ledger.items():
            k_tapes = len(self.ledtapes.get(k, ()))
            if k_tapes < self.k_min: continue
            tot = sum(c.values()); ab = max(c, key=c.get)
            pur = (c[ab] / tot) if tot > 0 else 0.0
            if pur < self.purity: continue
            ev.append((k, ab))
        self.n_auth = len(ev)
        self.n_keys = len(self.ledger)
        self._EX = self._EA = self._EK = None
        if ev:
            Xs, As, Ks = [], [], []
            for k, a in ev:
                for ob in self.ledobs.get(k, {}).get(a, []):
                    Xs.append(ob); As.append(a); Ks.append(k)
            if Xs:
                self._EX = torch.as_tensor(np.stack(Xs).astype(np.float32), device=self.device)
                self._EA = torch.as_tensor(np.array(As, np.int64), device=self.device)
                self._EK = np.array(Ks, np.int64)
        self._tape = []

    def optimize_model(self, sub_batch: TensorDict):
        if self._EX is None:
            return super().optimize_model(sub_batch)
        loss_vals = self.loss_module(sub_batch)
        La = loss_vals["loss_objective"] + loss_vals["loss_critic"] + loss_vals["loss_entropy"]
        logits = self.policy_net(self._EX)
        _pa = F.softmax(logits, -1).gather(1, self._EA[:, None])[:, 0]
        lp = (torch.clamp(self.eta - _pa, min=0.0) ** 2).mean()
        ps = list(self.loss_module.parameters())
        gA = torch.autograd.grad(La, ps, retain_graph=True, allow_unused=True)
        gP = torch.autograd.grad(lp, ps, allow_unused=True)
        fa = torch.cat([g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=self.device)
                        for g, p in zip(gA, ps)])
        fp = torch.cat([g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=self.device)
                        for g, p in zip(gP, ps)])
        with torch.no_grad():
            self._tele_pstar = float(_pa.mean().item())
        out = capped_correction(fa.cpu(), fp.cpu(), self.rho_P, self.alpha_teach)
        out = out.to(self.device)
        self.optimizer.zero_grad(); i0 = 0
        for p in ps:
            n = p.numel(); p.grad = out[i0:i0 + n].view_as(p).clone(); i0 += n
        torch.nn.utils.clip_grad_norm_(self.loss_module.parameters(), self.max_grad_norm)
        self.optimizer.step(); self.optimizer.zero_grad()
