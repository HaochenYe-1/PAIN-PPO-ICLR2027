"""Shared corridor library: configuration, policy, data collection, evaluation and the baseline trainer.

Contents
  Cfg            training and evaluation constants (PPO, tail screening, probes, budget)
  Policy         Gaussian policy, obs (6) -> action (2), separate value network
  collect        batched rollouts of a batch of tapes (bitwise equal to per-episode rollouts)
  state_key      memory key (regime, t // t_bucket, w // w_bucket); optional shuffled key
  harvest        tail screening + same-tape probe replay + cross-tape gate (used by the baselines
                 and by the offline admission experiments)
  teach_terms    teaching targets of the baseline teachers (memory lookup or supervised ridge fit)
  ppo_update     PPO step with optional CVaR reweighting, teaching loss and shadow anchor
  ARMS           baseline configurations
  run            baseline trainer with mean-budget throttle and best-feasible snapshot selection

The final algorithm (PAIN-PPO) is in pain_update.py and reuses Cfg, Policy, collect, evaluate and
state_key from here. Threads are pinned to one per process for reproducibility and throughput.
"""
import os, sys
for _v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from dataclasses import dataclass, field
import zlib
import numpy as np
import torch
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..','..')))
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, NORMAL, L, U, H, REGIME_NAME

DEV = 'cpu'


@dataclass
class Cfg:
    n_updates: int = 60
    batch: int = 256
    lr: float = 3e-3
    clip: float = 0.2
    epochs: int = 4
    gamma: float = 0.99
    ent: float = 3e-3
    sigma0: float = 0.25
    q_tail: float = 0.10
    probe_d: float = 0.20
    noise_mult: float = 1.5
    k_min: int = 3
    dir_agree: float = 0.7
    t_bucket: int = 2
    w_bucket: float = 0.25
    eta: float = 0.5
    teach_w: float = 1.0
    rho_cap: float = 1.0
    teach_anchor: str = 'act'
    spill_w: float = 0.0
    cf_noise: float = 0.0
    cvar_lam: float = 0.0
    cvar_q: float = 0.10
    fema_s_tail: float = 40.0
    fema_sev_db: float = 0.3
    sup_ridge: float = 1.0
    k_ref: int = 6
    mean_budget: float = 0.2
    n_eval: int = 2000
    seed: int = 0


class Policy(nn.Module):
    def __init__(self, obs_dim=6, act_dim=2, hidden=64, sigma0=0.25):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, act_dim)
        self.v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.ones(act_dim) * float(np.log(sigma0)))
        nn.init.zeros_(self.mu.bias); nn.init.orthogonal_(self.mu.weight, 0.01)

    def dist(self, o):
        m = torch.sigmoid(self.mu(self.body(o)))
        return torch.distributions.Normal(m, self.log_std.exp().clamp(0.02, 1.0))

    def act_np(self, obs, explore, rng):
        with torch.no_grad():
            o = torch.as_tensor(np.asarray(obs, np.float32)).reshape(1, -1)
            m = torch.sigmoid(self.mu(self.body(o))).numpy().ravel()
        if not explore:
            return m
        return np.clip(m + self.log_std.exp().detach().numpy() * rng.randn(2), 0.0, 1.0)


def rollout(env, tape, policy, rng=None, explore=False):
    T = env.cfg.T
    obs = np.zeros((T, 2 + 4), np.float32); act = np.zeros((T, 2), np.float32)
    rew = np.zeros(T, np.float32); vs = np.zeros(T); w = 0.0
    for t in range(T):
        o = env.obs(tape, t, w); a = policy.act_np(o, explore, rng)
        v = float(np.clip(a[0], 0, 1)); p = float(np.clip(a[1], 0, 1))
        ve = float(np.clip(v + env.cfg.sigma_v * tape['xi'][t], 0.0, 1.0))
        r = env.cfg.eps_v * ve - env.cfg.c_p * (p - 0.5) ** 2
        if t == tape['t_shock']:
            r += env.shock(tape, w)
        obs[t] = o; act[t] = (v, p); rew[t] = r; vs[t] = ve
        w = vs[:t + 1].mean()
    return dict(obs=obs, act=act, rew=rew, vs=vs, IS=float(rew.sum()))


def collect(env, tapes, policy, rng, explore=True):
    n = len(tapes); T = env.cfg.T; c = env.cfg
    noise = rng.randn(n * T * 2).reshape(n, T, 2) if explore else None
    xi = np.stack([tp['xi'] for tp in tapes])
    ts = np.array([int(tp['t_shock']) for tp in tapes])
    reg = np.array([int(tp['regime']) for tp in tapes])
    obs = np.zeros((n, T, 2 + 4), np.float32); act = np.zeros((n, T, 2), np.float32)
    rew = np.zeros((n, T), np.float32); vs = np.zeros((n, T))
    w = np.zeros(n); sig = policy.log_std.exp().detach().numpy(); ar = np.arange(n)
    for t in range(T):
        ob = np.zeros((n, 2 + 4), np.float32)
        ob[:, 0] = w; ob[:, 1] = t / T; ob[ar, 2 + reg] = 1.0
        with torch.no_grad():
            m = torch.sigmoid(policy.mu(policy.body(torch.as_tensor(ob)))).numpy()
        a = m if not explore else np.clip(m + sig * noise[:, t, :], 0.0, 1.0)
        v = np.clip(a[:, 0], 0, 1); p = np.clip(a[:, 1], 0, 1)
        ve = np.clip(v + c.sigma_v * xi[:, t], 0.0, 1.0)
        r = c.eps_v * ve - c.c_p * (p - 0.5) ** 2
        for i in np.where(ts == t)[0]:
            r[i] += env.shock(tapes[i], float(w[i]))
        obs[:, t] = ob; act[:, t, 0] = v; act[:, t, 1] = p; rew[:, t] = r; vs[:, t] = ve
        w = vs[:, :t + 1].mean(axis=1)
    trs = [dict(obs=obs[i], act=act[i], rew=rew[i], vs=vs[i], IS=float(rew[i].sum()))
           for i in range(n)]
    return trs, np.array([tr['IS'] for tr in trs])


def rollout_many(env, tapes, policy):
    return collect(env, tapes, policy, None, explore=False)[0]


def state_key(env, tape, t, w, cfg, shuffle_rng=None):
    if shuffle_rng is not None:
        return ('SHUF', zlib.crc32(b'%d|%d|%d' % (cfg.seed, int(tape['seed']), int(t))) % 64)
    return (int(tape['regime']), int(t) // cfg.t_bucket, int(w / cfg.w_bucket))


def harvest(env, tapes, trs, IS, policy, cfg, arm, stats):
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    _cfn = float(getattr(cfg, 'cf_noise', 0.0))
    _cfr = np.random.RandomState(cfg.seed + 77777) if _cfn > 0 else None
    _cfu = _cfn * env.cfg.eps_v * cfg.probe_d
    if arm['tail_cond']:
        thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    else:
        idx = np.arange(len(IS))
    stats['n_tail'] = len(idx)

    cand = {}
    shuf = np.random.RandomState(cfg.seed + 999) if arm['shuffle_keys'] else None
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
            if arm['severity_only']:
                sev = max(0.0, float(np.quantile(IS, cfg.q_tail) - IS[i]))
                if sev <= 0: continue
                dv = -cfg.probe_d if a0 > 0.5 else cfg.probe_d
                cand.setdefault(state_key(env, tp, t, w, cfg, shuf), []).append(
                    (dv, sev, int(tp['seed']), int(tp['regime'])))
                stats['n_probe'] += 1
                continue
            ts = int(tp['t_shock']); xi_t = float(tp['xi'][t])
            ve_old = float(tr['vs'][t])
            w_old = float(tr['vs'][:ts].mean()) if ts > 0 else 0.0
            best = None
            for dv in (+cfg.probe_d, -cfg.probe_d):
                a_new = float(np.clip(a0 + dv, 0.0, 1.0))
                if abs(a_new - a0) < 1e-6: continue
                ve_new = float(np.clip(a_new + env.cfg.sigma_v * xi_t, 0.0, 1.0))
                if t < ts and ts > 0:
                    w_new = w_old + (ve_new - ve_old) / ts
                    g_dis = env.shock(tp, w_new) - env.shock(tp, w_old)
                else:
                    g_dis = 0.0
                g = env.cfg.eps_v * (ve_new - ve_old) + g_dis
                if _cfr is not None: g = g + _cfu * _cfr.randn()
                stats['n_probe'] += 1
                if g > nf and (best is None or g > best[1]):
                    best = (a_new - a0, g)
            if best is None:
                stats['n_reject_verify'] += 1; continue
            cand.setdefault(state_key(env, tp, t, w, cfg, shuf), []).append(
                (best[0], best[1], int(tp['seed']), int(tp['regime'])))

    lessons = {}
    for k, rows in cand.items():
        seeds = {r[2] for r in rows}
        _kmin = cfg.k_min if arm['cross_tape'] else 1
        _dagr = cfg.dir_agree if arm['cross_tape'] else 0.0
        if len(seeds) < _kmin:
            stats['n_reject_ktape'] += 1; continue
        if _dagr > 0.0:
            sg = np.array([np.sign(r[0]) for r in rows])
            if abs(sg.mean()) < _dagr:
                stats['n_reject_dir'] += 1; continue
        wts = np.array([r[1] for r in rows]); dvs = np.array([r[0] for r in rows])
        lessons[k] = dict(dv=float((wts * dvs).sum() / max(wts.sum(), 1e-9)),
                          n_tapes=len(seeds), regs=[r[3] for r in rows])
    stats['n_lessons'] = len(lessons)
    return lessons


def _fit_ridge(X, y, lam):
    X = np.asarray(X, np.float64); y = np.asarray(y, np.float64)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1]); A[-1, -1] -= lam
    try:
        return np.linalg.solve(A, Xb.T @ y)
    except np.linalg.LinAlgError:
        return None


def teach_terms(env, tapes, trs, lessons, cfg, arm, policy=None, cov_out=None):
    if not lessons or not arm['teach']:
        return None, None
    O, TG = [], []; _TEACH_IDX = []
    shuf = np.random.RandomState(cfg.seed + 999) if arm['shuffle_keys'] else None
    if arm.get('supervised'):
        Xs, ys = [], []
        for tp, tr in zip(tapes, trs):
            for t in range(env.cfg.T):
                k = state_key(env, tp, t, float(tr['obs'][t, 0]), cfg, shuf)
                ls = lessons.get(k)
                if ls is not None:
                    Xs.append(tr['obs'][t]); ys.append(ls['dv'])
        if len(Xs) < 8: return None, None
        wgt = _fit_ridge(np.stack(Xs), np.array(ys), cfg.sup_ridge)
        if wgt is None: return None, None
        for _i, (tp, tr) in enumerate(zip(tapes, trs)):
            ob = tr['obs']
            pred = np.hstack([ob, np.ones((len(ob), 1))]) @ wgt
            for t in range(env.cfg.T):
                step = float(np.clip(cfg.eta * pred[t], -cfg.rho_cap * cfg.probe_d,
                                     cfg.rho_cap * cfg.probe_d))
                O.append(ob[t]); TG.append(step); _TEACH_IDX.append((tr, t))
                if cov_out is not None: cov_out[_i * env.cfg.T + t] = 1.0
        Ot = torch.as_tensor(np.stack(O), dtype=torch.float32)
        steps = torch.as_tensor(np.array(TG), dtype=torch.float32)
        with torch.no_grad():
            mu0 = torch.sigmoid(policy.mu(policy.body(Ot)))[:, 0]
        return Ot, torch.clamp(mu0 + steps, 0.0, 1.0)
    for _i, (tp, tr) in enumerate(zip(tapes, trs)):
        for t in range(env.cfg.T):
            k = state_key(env, tp, t, float(tr['obs'][t, 0]), cfg, shuf)
            ls = lessons.get(k)
            if ls is None: continue
            if cov_out is not None: cov_out[_i * env.cfg.T + t] = 1.0
            R = min(1.0, ls['n_tapes'] / max(cfg.k_ref, 1))
            step = cfg.eta * ls['dv'] * R
            step = float(np.clip(step, -cfg.rho_cap * cfg.probe_d, cfg.rho_cap * cfg.probe_d))
            O.append(tr['obs'][t]); TG.append(step); _TEACH_IDX.append((tr, t))
    if not O: return None, None
    Ot = torch.as_tensor(np.stack(O), dtype=torch.float32)
    steps = torch.as_tensor(np.array(TG), dtype=torch.float32)
    if getattr(cfg, 'teach_anchor', 'act') == 'mu' and policy is not None:
        with torch.no_grad():
            mu0 = torch.sigmoid(policy.mu(policy.body(Ot)))[:, 0]
        return Ot, torch.clamp(mu0 + steps, 0.0, 1.0)
    a0 = torch.as_tensor(np.array([tr['act'][t, 0] for tr, t in _TEACH_IDX]), dtype=torch.float32)
    return Ot, torch.clamp(a0 + steps, 0.0, 1.0)


def ppo_update(policy, opt, trs, cfg, teach=None, teach_w=1.0, spill=None):
    O = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
    A = torch.as_tensor(np.concatenate([tr['act'] for tr in trs]), dtype=torch.float32)
    R = np.concatenate([np.full(len(tr['rew']), tr['IS'], np.float32) for tr in trs])
    Rt = torch.as_tensor(R, dtype=torch.float32)
    with torch.no_grad():
        oldlp = policy.dist(O).log_prob(A).sum(-1)
        base = policy.v(O).squeeze(-1)
    adv = Rt - base
    if getattr(cfg, 'cvar_lam', 0.0) > 0.0:
        ep_IS = np.array([tr['IS'] for tr in trs], np.float64)
        var_q = np.quantile(ep_IS, cfg.cvar_q)
        wq = np.where(ep_IS <= var_q, 1.0 / max(cfg.cvar_q, 1e-9), 0.0)
        wrow = np.concatenate([np.full(len(tr['rew']), wq[i], np.float32)
                               for i, tr in enumerate(trs)])
        wt = torch.as_tensor((1.0 - cfg.cvar_lam) + cfg.cvar_lam * wrow, dtype=torch.float32)
        adv = adv * wt
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n_teach = 0
    for _ in range(cfg.epochs):
        d = policy.dist(O); lp = d.log_prob(A).sum(-1)
        ratio = (lp - oldlp).exp()
        loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        loss = loss - cfg.ent * d.entropy().sum(-1).mean()
        loss = loss + ((policy.v(O).squeeze(-1) - Rt) ** 2).mean() * 0.5
        if teach is not None and teach[0] is not None:
            t_obs, tg = teach
            mu_v = torch.sigmoid(policy.mu(policy.body(t_obs)))[:, 0]
            loss = loss + teach_w * ((mu_v - tg) ** 2).mean()
            n_teach = len(tg)
        if spill is not None and cfg.spill_w > 0.0:
            mu_sh, cov = spill
            mu_all = torch.sigmoid(policy.mu(policy.body(O)))
            loss = loss + cfg.spill_w * (((1.0 - cov).unsqueeze(1) * (mu_all - mu_sh) ** 2).mean())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
    return n_teach


ARMS = {
    'full':       dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=True,  shuffle_keys=False),
    'no-teach':   dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=False, shuffle_keys=False),
    'severity':   dict(tail_cond=True,  severity_only=True,  cross_tape=True,  teach=True,  shuffle_keys=False),
    'no-cross':   dict(tail_cond=True,  severity_only=False, cross_tape=False, teach=True,  shuffle_keys=False),
    'no-tail':    dict(tail_cond=False, severity_only=False, cross_tape=True,  teach=True,  shuffle_keys=False),
    'shuffle':    dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=True,  shuffle_keys=True),
    'snap-only':  dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=False, shuffle_keys=False, snap=True),
    'cvar-ppo':   dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=False, shuffle_keys=False, snap=True),
    'supervised': dict(tail_cond=True,  severity_only=False, cross_tape=True,  teach=True,  shuffle_keys=False, supervised=True),
}


def evaluate(env, policy, tapes):
    trs = rollout_many(env, tapes, policy)
    IS = np.array([tr['IS'] for tr in trs])
    vm = np.array([tr['vs'].mean() for tr in trs])
    reg = np.array([tp['regime'] for tp in tapes])
    vb = {f'b_{k}': (float(vm[reg == k].mean()) if (reg == k).sum() else float('nan')) for k in range(4)}
    q = np.quantile(IS, 0.05)
    return dict(mean=float(IS.mean()), cvar=float(IS[IS <= q].mean()), **vb)


def run(arm_name, cfg, verbose=True, base_mean=None, env_cfg=None,
        save_snaps=False, shadow_snaps=None, base_curve=None):
    arm = ARMS[arm_name]
    env = CleanCorridor(env_cfg if env_cfg is not None else CleanConfig())
    torch.manual_seed(cfg.seed); rng = np.random.RandomState(cfg.seed)
    policy = Policy(sigma0=cfg.sigma0); opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    ev_tapes = [env.make_tape(getattr(cfg, 'ev_seed0', 900000) + i) for i in range(cfg.n_eval)]
    val_tapes = [env.make_tape(800000 + i) for i in range(300)]
    teach_w = cfg.teach_w; hist = []; best_snap = None
    snaps = [] if save_snaps else None
    val_curve = {} if save_snaps else None
    shadow = None
    if shadow_snaps is not None and cfg.spill_w > 0.0 and arm['teach']:
        shadow = Policy(sigma0=cfg.sigma0)
    for u in range(cfg.n_updates):
        tapes = [env.make_tape(int(s)) for s in rng.randint(0, 400000, cfg.batch)]
        trs, IS = collect(env, tapes, policy, rng, explore=True)
        stats = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0,
                     n_lessons=0, n_tail=0)
        lessons = harvest(env, tapes, trs, IS, policy, cfg, arm, stats)
        cov = np.zeros(len(tapes) * env.cfg.T, np.float32) if shadow is not None else None
        tt = teach_terms(env, tapes, trs, lessons, cfg, arm, policy, cov_out=cov)
        sp = None
        if shadow is not None:
            shadow.load_state_dict(shadow_snaps[min(u, len(shadow_snaps) - 1)])
            with torch.no_grad():
                Oall = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
                sp = (torch.sigmoid(shadow.mu(shadow.body(Oall))),
                      torch.as_tensor(cov, dtype=torch.float32))
        n_t = ppo_update(policy, opt, trs, cfg, teach=tt, teach_w=teach_w, spill=sp)
        if snaps is not None:
            snaps.append({k: v.detach().clone() for k, v in policy.state_dict().items()})
        if ((arm['teach'] or arm.get('snap')) and base_mean is not None and u % 4 == 0) \
                or (save_snaps and u % 4 == 0):
            vI = np.array([tr['IS'] for tr in rollout_many(env, val_tapes, policy)])
            vm = float(vI.mean()); vc = float(vI[vI <= np.quantile(vI, 0.05)].mean())
            if val_curve is not None: val_curve[u] = vm
            if base_mean is not None:
                thr_u = base_curve.get(u, base_mean) if base_curve else base_mean
                teach_w = (min(cfg.teach_w, teach_w * 1.15) if vm >= thr_u - cfg.mean_budget
                           else max(0.02, teach_w * 0.6))
                if vm >= base_mean - cfg.mean_budget and (best_snap is None or vc > best_snap[0]):
                    best_snap = (vc, {k: v.detach().clone() for k, v in policy.state_dict().items()})
        hist.append(dict(u=u, IS=float(IS.mean()), teach_w=teach_w, n_teach=n_t, **stats))
        if verbose and (u % 10 == 0 or u == cfg.n_updates - 1):
            print(f"  u={u:3d} IS={IS.mean():+7.2f} lessons={stats['n_lessons']:<4} "
                  f"taught_states={n_t:<5} probes={stats['n_probe']:<6} "
                  f"rejected(verify/k-tape/dir)={stats['n_reject_verify']}/{stats['n_reject_ktape']}/{stats['n_reject_dir']} "
                  f"teach_w={teach_w:.2f}", flush=True)
    ckpt = 'n/a'
    if (arm['teach'] or arm.get('snap')) and base_mean is not None:
        if best_snap is not None:
            policy.load_state_dict(best_snap[1]); ckpt = 'feasible'
        else:
            ckpt = 'fallback'
    res = evaluate(env, policy, ev_tapes)
    res['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, policy)]))
    res.update(arm=arm_name, seed=cfg.seed, ckpt=ckpt, teach_w_end=float(teach_w), hist=hist)
    if save_snaps: return res, policy, (snaps, val_curve)
    return res, policy
