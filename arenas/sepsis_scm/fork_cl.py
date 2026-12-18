"""EWC and A-GEM baselines on the sepsis retention fork.

This module subclasses fork.ForkPain. Every arm starts from the 'none' group of fork.ARM_CFG (no PAIN
memory, rho=0, teaching off, same fork checkpoint, same f-dropping of stored-state samples, same
evaluation) and adds ONE modification of the loss gradient, after the (no-op) arbitration and before
clip_grad_norm_:

  ewc          out = g_PPO + lam * F * (theta - theta_fork)
               F = diagonal Fisher of log pi_theta(a|s) at the fork, s and a from the fork policy's own
               family-A episodes (a ~ pi_theta, the action it took); value-head entries are 0.
               Equivalent to adding (lam/2) * sum_i F_i (theta_i - theta_fork_i)^2 to the PPO loss.
  agem         g_ref = grad of the NLL of the stored actions, -mean log pi_theta(a_i|s_i), on a random
               minibatch (256) of a fixed episodic memory (2048 transitions of the fork policy on family A);
               if <g, g_ref> < 0:  g <- g - (<g,g_ref>/|g_ref|^2) g_ref      (Chaudhry et al. 2019)
  agem_lesson  variant: same projection, but g_ref = grad of -sum_j w_j log p_S,j / sum_j w_j over the
               stored lesson states (memory = stored states + their verified side; this is the loss of
               the 'replay' group, used here as a constraint instead of an added term)
  agem_noproj  control: agem with the projection disabled (g_ref computed, never applied) == none bit for bit
  ewc, lam=0   control: penalty computed and added with lam=0 == none bit for bit

Usage (from the repository root):
  python -m arenas.sepsis_scm.fork_cl --seeds 50000-50005 --fs 1,0.1,0.02,0 --arms ewc \
      --lams 1,10 --fork-dir <dir with fork_*.pt> --out <new dir> --workers <n>
  python -m arenas.sepsis_scm.fork_cl --selftest
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from arenas.sepsis_scm.scm import SepsisSCM
from arenas.sepsis_scm.protocol import init_dists, eval_family
from arenas.sepsis_scm.neural import PROJ, N_ACTIONS, N_PROJ
from arenas.sepsis_scm import arms as A_
from arenas.sepsis_scm.fork import ForkPain, ARM_CFG, lesson_ps, seeds_of

CL_ARMS = ('ewc', 'agem', 'agem_lesson', 'agem_noproj')
DATA_BATCH_ID = 77000     # rng [seed, 777, 77000] for the fork policy's family-A episodes (training after the fork uses 10000..11599)
MEM_SEL_SALT = 31337      # rng [seed, 31337]: which transitions enter the A-GEM memory
MEM_MB_SALT = 31338       # rng [seed, 31338]: A-GEM memory minibatches (one draw per actor update)


def flat_grad(L, ps):
    g = torch.autograd.grad(L, ps, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, ps)]).detach()


def fork_family_A_data(agent, pA, n_eps):
    """Family-A episodes of the agent's current policy (called at the fork). Independent rng stream; does not touch
    the agent's training streams or the f-drop counters. Returns projected keys and actions of every step."""
    _, pol720 = agent.policy_mat()
    trajs = agent._collect_fast(n_eps, DATA_BATCH_ID, pA, pol720)
    K, Aa = [], []
    for tr in trajs:
        for t in range(len(tr['actions'])):
            K.append(int(PROJ[int(tr['states'][t])])); Aa.append(int(tr['actions'][t]))
    return np.array(K, np.int64), np.array(Aa, np.int64), len(trajs)


def fisher_diag(agent, K, Aa):
    """F_i = mean_n (d log pi(a_n|s_n) / d theta_i)^2 over the given transitions. The per-sample gradient depends only on
    (projected key, action), so each distinct pair is differentiated once and weighted by its count (exactly equal to the
    per-sample average; checked in selftest)."""
    ps = list(agent.net.parameters())
    code = K * N_ACTIONS + Aa
    u, cnt = np.unique(code, return_counts=True)
    F = torch.zeros(sum(p.numel() for p in ps), dtype=torch.float64)
    for c_, n_ in zip(u, cnt):
        k, a = divmod(int(c_), N_ACTIONS)
        logits, _ = agent.net(agent.X[k:k + 1])
        lp = torch.log_softmax(logits, -1)[0, a]
        F += flat_grad(lp, ps).double().pow(2) * float(n_)
    return (F / float(cnt.sum())).float(), int(len(u))


def lesson_set(agent, mem):
    """Same filter, weights and masks as ForkPain._teach_grad (the set the replay arm trains on)."""
    keys, masks, w = [], [], []
    for k, m in mem.items():
        t = m['ax_target']
        ok = np.array([np.all(A_.BITS[a][t >= 0] == t[t >= 0]) for a in range(N_ACTIONS)])
        if ok.all() or not ok.any():
            continue
        rel_i = float(m.get('rel', 1.0))
        if rel_i <= agent.use_thresh:
            continue
        keys.append(int(k)); masks.append(ok); w.append(float(m.get('weight', rel_i)))
    return keys, masks, w


class CLFork(ForkPain):
    """ForkPain + one continual-learning gradient modification. cl_mode None => exactly ForkPain."""
    cl_mode = None

    def cl_setup(self, mode, pA, lessons, lam=0.0, data_eps=1024, mem_size=2048, mem_batch=256):
        assert self.arm == 'none' and not self.mem, 'CL baselines are added to the none arm only'
        self.cl_mode = mode
        self.cl_lam = float(lam)
        self.cl_project = (mode != 'agem_noproj')
        self.cl_ps = list(self.net.parameters())
        self.cl_log = []
        names = [n for n, _ in self.net.named_parameters()]
        sizes = [p.numel() for p in self.cl_ps]
        actor = torch.cat([torch.full((s,), float(not n.startswith('v.'))) for n, s in zip(names, sizes)]).bool()
        self.cl_actor = actor
        info = dict(mode=mode, lam=self.cl_lam, project=self.cl_project, n_params=int(actor.numel()), n_actor=int(actor.sum()))
        if mode == 'ewc':
            K, Aa, ne = fork_family_A_data(self, pA, data_eps)
            F, npair = fisher_diag(self, K, Aa)
            self.cl_F = F
            self.cl_theta0 = torch.cat([p.detach().reshape(-1) for p in self.cl_ps]).clone()
            Fa = F[actor]
            info.update(data_eps=ne, fisher_n=int(len(K)), fisher_pairs=npair, F_sum=float(F.sum()), F_max=float(F.max()),
                        F_median_actor=float(Fa.median()), F_mean_actor=float(Fa.mean()),
                        n_F_zero_actor=int((Fa == 0).sum()), n_F_nonzero_value=int((F[~actor] != 0).sum()),
                        F_actor_quantiles=[float(x) for x in np.quantile(Fa.numpy(), [0.01, 0.1, 0.5, 0.9, 0.99])])
        elif mode in ('agem', 'agem_noproj'):
            K, Aa, ne = fork_family_A_data(self, pA, data_eps)
            rng = np.random.default_rng([self.seed, MEM_SEL_SALT])
            idx = np.sort(rng.choice(len(K), size=min(mem_size, len(K)), replace=False))
            self.cl_memK = torch.tensor(K[idx], dtype=torch.long); self.cl_memA = torch.tensor(Aa[idx], dtype=torch.long)
            self.cl_rng = np.random.default_rng([self.seed, MEM_MB_SALT])
            self.cl_mb = int(min(mem_batch, len(idx)))
            lk = set(lesson_set(self, lessons)[0])
            info.update(data_eps=ne, data_n=int(len(K)), mem_size=int(len(idx)), mem_batch=self.cl_mb,
                        mem_distinct_keys=int(len(np.unique(K[idx]))), mem_lesson_share=float(np.mean([k in lk for k in K[idx]])),
                        mem_loss_fork=self._agem_loss(peek=True))
        elif mode == 'agem_lesson':
            keys, masks, w = lesson_set(self, lessons)
            assert keys, 'no usable lessons'
            self.cl_lkeys = torch.tensor(keys, dtype=torch.long)
            self.cl_lmask = torch.tensor(np.array(masks))
            self.cl_lw = torch.tensor(np.array(w), dtype=torch.float32)
            info.update(n_lessons=len(keys), mem_loss_fork=self._agem_loss(peek=True))
        else:
            raise ValueError(mode)
        self.cl_info = info
        return info

    def _agem_loss(self, peek=False):
        if self.cl_mode == 'agem_lesson':                         # whole lesson set every time (no rng)
            logits, _ = self.net(self.X[self.cl_lkeys])
            pS = (torch.softmax(logits, -1) * self.cl_lmask).sum(-1)
            L = -(self.cl_lw * torch.log(pS.clamp_min(1e-8))).sum() / self.cl_lw.sum()
            return float(L) if peek else L
        if peek:                                                  # whole memory, no rng draw
            with torch.no_grad():
                logits, _ = self.net(self.X[self.cl_memK])
                return float(-torch.log_softmax(logits, -1)[torch.arange(len(self.cl_memK)), self.cl_memA].mean())
        j = torch.tensor(self.cl_rng.choice(len(self.cl_memK), size=self.cl_mb, replace=False), dtype=torch.long)
        k = self.cl_memK[j]; a = self.cl_memA[j]
        logits, _ = self.net(self.X[k])
        return -torch.log_softmax(logits, -1)[torch.arange(len(j)), a].mean()

    def _arbitrate(self, gA, gP):
        out, d = super()._arbitrate(gA, gP)
        if self.cl_mode is None:
            return out, d
        nA = float(gA.norm())
        if self.cl_mode == 'ewc':
            theta = torch.cat([p.detach().reshape(-1) for p in self.cl_ps])
            fd = self.cl_F * (theta - self.cl_theta0)
            g = self.cl_lam * fd
            pen = 0.5 * self.cl_lam * float((fd * (theta - self.cl_theta0)).sum())
            out = out + g
            gn = float(g.norm())
            self.cl_log.append((gn, nA, float(fd.norm()), pen, float((theta - self.cl_theta0)[self.cl_actor].norm())))
        else:
            L = self._agem_loss()
            gref = flat_grad(L, self.cl_ps)
            dot = float(torch.dot(out, gref)); nr = float(gref.norm()); no = float(out.norm())
            fired = (dot < 0) and nr > 0
            rem, post = 0.0, dot
            if fired and self.cl_project:
                r = (dot / (nr ** 2)) * gref
                out = out - r
                rem = float(r.norm()); post = float(torch.dot(out, gref))
            cos = dot / (no * nr + 1e-12)
            self.cl_log.append((float(fired), cos, rem, nA, float(L.detach()), post / (float(out.norm()) * nr + 1e-12)))
        return out, d

    def cl_summary(self, every_upd, n_epochs_per_upd):
        X = np.array(self.cl_log, dtype=np.float64)
        n = len(X); w = every_upd * n_epochs_per_upd
        s = dict(n_actor_updates=int(n))
        if n == 0:
            return s
        if self.cl_mode == 'ewc':
            gn, nA, fdn, pen, dth = X.T
            nz = np.flatnonzero(gn > 0)
            s.update(n_penalty_nonzero=int(len(nz)), first_nonzero=(int(nz[0]) if len(nz) else None),
                     last_nonzero=(int(nz[-1]) if len(nz) else None),
                     ewc_over_gA_median=float(np.median(gn / np.maximum(nA, 1e-12))),
                     ewc_over_gA_p90=float(np.quantile(gn / np.maximum(nA, 1e-12), 0.9)),
                     gA_median=float(np.median(nA)), Fdtheta_norm_median=float(np.median(fdn)),
                     penalty_end=float(pen[-1]), dtheta_actor_end=float(dth[-1]),
                     window=[dict(u_end=(i + 1) * every_upd, ewc_over_gA=float(np.median(gn[i * w:(i + 1) * w] / np.maximum(nA[i * w:(i + 1) * w], 1e-12))),
                                  Fdtheta=float(np.median(fdn[i * w:(i + 1) * w])), penalty=float(np.median(pen[i * w:(i + 1) * w])),
                                  dtheta_actor=float(dth[min((i + 1) * w, n) - 1])) for i in range(int(np.ceil(n / w)))])
        else:
            fired, cos, rem, nA, L, post = X.T
            fi = np.flatnonzero(fired > 0)
            s.update(n_fired=int(len(fi)), fire_rate=float(fired.mean()),
                     first_fire=(int(fi[0]) if len(fi) else None), last_fire=(int(fi[-1]) if len(fi) else None),
                     n_projected=(int(len(fi)) if self.cl_project else 0),
                     removed_over_gA_median_fired=(float(np.median(rem[fi] / np.maximum(nA[fi], 1e-12))) if len(fi) and self.cl_project else 0.0),
                     cos_median=float(np.median(cos)), post_cos_min_fired=(float(post[fi].min()) if len(fi) else None),
                     mem_loss_first=float(L[0]), mem_loss_last=float(L[-1]),
                     window=[dict(u_end=(i + 1) * every_upd, fire_rate=float(fired[i * w:(i + 1) * w].mean()),
                                  mem_loss=float(np.median(L[i * w:(i + 1) * w])),
                                  removed_over_gA=float(np.median((rem / np.maximum(nA, 1e-12))[i * w:(i + 1) * w])))
                             for i in range(int(np.ceil(n / w)))])
        return s


def stage_B_cl(task):
    """Training after the fork for the 'none' group (same procedure as the retention-fork runner), with
    CLFork and cl_setup at the fork. The lam=0 and no-projection controls reproduce the plain none group
    bit for bit."""
    seed, f, grp, hp, c = task
    torch.set_num_threads(1)
    t0 = time.time()
    OD = c['out']; fp = os.path.join(OD, f'B_{seed}_f{f}_{grp}_r{hp}.json')
    if os.path.exists(fp):
        return json.load(open(fp))
    env = SepsisSCM(lam=c['lam']); pA, pB, _ = init_dists()
    ck = torch.load(os.path.join(c['fork_dir'], f'fork_{seed}.pt'), weights_only=False)
    arm, mode, teach = ARM_CFG['none']
    ag = CLFork(env, seed=seed, arm=arm, lr=c['lr'], rho_P=0.0, spill_w=0.0,
                teach_on=teach)
    ag.margin_mode = mode or 'one'
    ag.net.load_state_dict(ck['net']); ag.opt.load_state_dict(ck['opt'])
    ag.mem = {}
    ag.mem_frozen = True; ag.snapshot()
    ref = ck['mem']
    keyset = {int(k) for k in lesson_ps(ag, ref)[0]}
    ag.drop_keys = frozenset(keyset); ag.keep_frac = float(f)
    pm_fork, _ = ag.policy_mat()
    t_setup = time.time()
    info = ag.cl_setup(grp, pA, ref, lam=(hp if grp == 'ewc' else 0.0),
                       data_eps=c['data_eps'], mem_size=c['mem_size'], mem_batch=c['mem_batch'])
    info['setup_secs'] = time.time() - t_setup
    p = pB
    curve = []

    def point(u):
        ps, vr = lesson_ps(ag, ref)
        v = list(ps.values())
        curve.append(dict(u=u, A=eval_family(env, ag, pA, seed)['mean_return'], B=eval_family(env, ag, pB, seed)['mean_return'],
                          pS=float(np.mean(v)) if v else float('nan'), pS_med=float(np.median(v)) if v else float('nan'),
                          viol=vr, visits_raw=int(ag.n_lesson_raw), visits_kept=int(ag.n_lesson_kept)))
    point(0)
    for u in range(c['n2']):
        ag.update(10000 + u, c['n_eps'], p_init=p)
        if (u + 1) % c['every'] == 0:
            point(u + 1)
    dg = ag.diag
    gA = np.array([d['gA'] for d in dg]); gt = np.array([d['g_teach'] for d in dg])
    pm_end, _ = ag.policy_mat()
    tv = 0.5 * np.abs(pm_end - pm_fork).sum(-1)
    lk = sorted(keyset)
    from arenas.sepsis_scm.neural import LOW_OX_KEY
    res = dict(seed=seed, f=f, grp=grp, rho=hp, curve=curve,
               teach_fire=float((gt > 0).mean()),
               teach_over_gA=float(np.median(gt / np.maximum(gA, 1e-9))), secs=time.time() - t0,
               cl=dict(config=info, telemetry=ag.cl_summary(c['every'], ag.epochs),
                       tv_from_fork_mean=float(tv.mean()), tv_from_fork_lesson=float(tv[lk].mean()) if lk else None,
                       tv_from_fork_lowox_keys=float(tv[LOW_OX_KEY].mean()), tv_from_fork_other_keys=float(tv[~LOW_OX_KEY].mean())))
    json.dump(res, open(fp, 'w'))
    return res


def selftest():
    """Known-answer unit checks of the three gradient pieces (no fork checkpoint needed)."""
    torch.set_num_threads(1)
    env = SepsisSCM(lam=0.25); pA, pB, _ = init_dists()
    ag = CLFork(env, seed=123, arm='none', lr=3e-3, rho_P=0.0, spill_w=0.0, teach_on=False)
    ps = list(ag.net.parameters())
    out = {}
    # 1. Fisher grouped by (key, action) == per-sample average
    K, Aa, _ = fork_family_A_data(ag, pA, 40)
    K, Aa = K[:300], Aa[:300]
    F, _ = fisher_diag(ag, K, Aa)
    F2 = torch.zeros_like(F)
    for k, a in zip(K, Aa):
        logits, _ = ag.net(ag.X[int(k):int(k) + 1])
        F2 += flat_grad(torch.log_softmax(logits, -1)[0, int(a)], ps).pow(2)
    F2 /= len(K)
    out['fisher_grouped_vs_loop_maxrel'] = float(((F - F2).abs() / F2.abs().clamp_min(1e-12)).max())
    out['fisher_value_head_zero'] = bool((F[-65:] == 0).all())
    # 2. EWC analytic gradient == autograd of (lam/2) sum F (theta - theta0)^2
    theta0 = torch.cat([p.detach().reshape(-1) for p in ps]).clone()
    torch.manual_seed(7)
    with torch.no_grad():
        for p in ps:
            p.add_(0.01 * torch.randn_like(p))
    lam = 37.0
    th = torch.cat([p.reshape(-1) for p in ps])
    pen = 0.5 * lam * (F * (th - theta0).pow(2)).sum()
    g_auto = flat_grad(pen, ps)
    g_an = lam * F * (torch.cat([p.detach().reshape(-1) for p in ps]) - theta0)
    out['ewc_grad_maxabs_err'] = float((g_auto - g_an).abs().max()); out['ewc_grad_norm'] = float(g_an.norm())
    # 3. A-GEM projection: <g~, g_ref> = 0 when <g, g_ref> < 0; unchanged otherwise
    ag.cl_mode = 'agem'; ag.cl_project = True; ag.cl_ps = ps; ag.cl_log = []
    ag.cl_memK = torch.tensor(K[:256]); ag.cl_memA = torch.tensor(Aa[:256]); ag.cl_mb = 128
    ag.cl_rng = np.random.default_rng(1)
    gref_probe = flat_grad(ag._agem_loss(), ps)
    ag.cl_rng = np.random.default_rng(1)
    g_neg = -gref_probe + 0.1 * torch.randn_like(gref_probe)
    o, _ = ag._arbitrate(g_neg, None)
    out['agem_neg_dot_before'] = float(torch.dot(g_neg, gref_probe)); out['agem_post_dot'] = float(torch.dot(o, gref_probe))
    out['agem_post_cos'] = out['agem_post_dot'] / (float(o.norm()) * float(gref_probe.norm()))
    ag.cl_rng = np.random.default_rng(1)
    g_pos = gref_probe.clone()
    o2, _ = ag._arbitrate(g_pos, None)
    out['agem_pos_unchanged'] = bool(torch.equal(o2, g_pos))
    out['agem_fired_log'] = [x[0] for x in ag.cl_log]
    ok = (out['fisher_grouped_vs_loop_maxrel'] < 1e-4 and out['fisher_value_head_zero'] and out['ewc_grad_maxabs_err'] < 1e-6 * max(1.0, out['ewc_grad_norm'])
          and out['agem_neg_dot_before'] < 0 and abs(out['agem_post_cos']) < 1e-5 and out['agem_pos_unchanged'] and out['agem_fired_log'] == [1.0, 0.0])
    out['PASS'] = bool(ok)
    print(json.dumps(out, indent=1))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--seeds', default='')
    ap.add_argument('--lam', type=float, default=0.25)        # SCM mixing dial, as in the retention fork
    ap.add_argument('--n2', type=int, default=1600)
    ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--n-eps', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--fs', default='1,0.1,0.02,0')
    ap.add_argument('--arms', default='ewc,agem,agem_lesson')
    ap.add_argument('--lams', default='0', help='EWC lambda values (ewc arm only)')
    ap.add_argument('--data-eps', type=int, default=1024, help='fork-policy family-A episodes for the Fisher / A-GEM memory')
    ap.add_argument('--mem-size', type=int, default=2048)
    ap.add_argument('--mem-batch', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='')
    ap.add_argument('--fork-dir', default='')
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    assert a.out and a.fork_dir and a.seeds, '--out, --fork-dir and --seeds are required'
    os.makedirs(a.out, exist_ok=True)
    c = dict(lam=a.lam, n2=a.n2, every=a.every, n_eps=a.n_eps, lr=a.lr, out=a.out, fork_dir=a.fork_dir,
             data_eps=a.data_eps, mem_size=a.mem_size, mem_batch=a.mem_batch)
    json.dump({'args': vars(a)}, open(os.path.join(a.out, f'args_cl_{int(time.time())}.json'), 'w'), indent=1)
    import multiprocessing as mp
    seeds = seeds_of(a.seeds); fs = [float(x) for x in a.fs.split(',')]; lams = [float(x) for x in a.lams.split(',')]
    tasks = []
    for s in seeds:
        for f in fs:
            for g in a.arms.split(','):
                assert g in CL_ARMS, g
                if g == 'ewc':
                    tasks += [(s, f, g, lam, c) for lam in lams]
                elif g == 'agem_lesson':
                    tasks.append((s, f, g, 0, c))
                else:
                    tasks.append((s, f, g, a.mem_size, c))
    print(f"[CL] {len(tasks)} tasks, workers={a.workers}", flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:          # spawn start method (the fork start method can deadlock)
        for i, r in enumerate(pool.imap_unordered(stage_B_cl, tasks)):
            cu = r['curve']; tl = r['cl']['telemetry']
            ctr = (f"nonzero {tl.get('n_penalty_nonzero')}/{tl['n_actor_updates']} ewc/gA {tl.get('ewc_over_gA_median', 0):.3g}" if r['grp'] == 'ewc'
                   else f"fired {tl.get('n_fired')}/{tl['n_actor_updates']} projected {tl.get('n_projected')}")
            print(f"  [{i+1}/{len(tasks)}] s{r['seed']} f={r['f']} {r['grp']} hp={r['rho']}: dA={cu[-1]['A']-cu[0]['A']:+.3f} "
                  f"B {cu[0]['B']:+.3f}->{cu[-1]['B']:+.3f} p_S {cu[0]['pS']:.3f}->{cu[-1]['pS']:.3f} {ctr} ({r['secs']:.0f}s)", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
