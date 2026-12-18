"""Retention fork in the corridor: does the learned correction survive when the Pain channel is weakened?

Protocol (one seed, one arm)
  1. Backbones: plain PPO for 60 updates (B60) and for 120 updates (B120) from the same seed; the first
     60 updates of B120 must equal B60 bit for bit (checked). B120 provides the shadow anchor and the
     mean budget for the whole run.
  2. Install: PAIN-PPO (final configuration, rho 0.25) for updates 0-59. The authorized entries seen in
     updates 50-59 and their visited states form the cohort.
  3. Fork at update 60: the full training state (policy, optimizer, both random streams, throttle,
     best snapshot) is copied, and training continues to update 120 with the arm's cap:
       K   rho 0.25 (keep the channel)    C02 rho 0.02    F0 rho 0 (channel off)
  4. Readout: cohort compliance mean_j d_j * mu(s_j) after every post-fork update, the per-entry policy
     mean at install, mid-way and end, the same quantities for the backbone, and the final evaluation.

Usage
  python arenas/clean_corridor/experiments/retention_fork/retention_fork.py --seed 420 --arm K --out-dir runs/retention_fork
writes <out-dir>/<arm>_<seed>.json (the layout of results/retention_fork/).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, io, json, copy, hashlib, contextlib, time, argparse, platform
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')))
from arenas.clean_corridor.pain_update import PainCfg, candidates, build_memory, persist_mass, teach_states, pain_update
from arenas.clean_corridor.clean_core import Cfg, Policy, collect, rollout_many, evaluate, state_key, run
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig

U_F = 60
U_END = 2 * U_F
U_MID = U_F + U_F // 2
WIN = 10
RHO_SET = 0.25
ARMS = {'K': 0.25, 'C02': 0.02, 'F0': 0.0}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def state_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode()); h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def opt_sha(opt):
    sd = opt.state_dict(); h = hashlib.sha256()
    for i in sorted(sd['state'].keys()):
        for k in sorted(sd['state'][i].keys()):
            v = sd['state'][i][k]
            h.update(f'{i}{k}'.encode()); h.update(v.detach().cpu().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
    h.update(json.dumps(sd['param_groups'], sort_keys=True, default=str).encode())
    return h.hexdigest()


def rng_sha(st):
    return sha_bytes(repr((st[0], st[1].tobytes(), st[2], st[3], st[4])).encode())


def snaps_equal(a, b):
    return all(set(x.keys()) == set(y.keys()) and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(a, b))


def final_cfgs(seed, n_updates, rho=RHO_SET):
    c = Cfg(n_updates=n_updates, seed=seed); c.n_eval = 6000
    c.eta = 0.5; c.teach_anchor = 'mu'; c.spill_w = 2.0; c.cf_noise = 0.0
    cc = PainCfg(rho_P=float(rho))
    return c, cc


def mu_v(policy, O):
    with torch.no_grad():
        return torch.sigmoid(policy.mu(policy.body(O)))[:, 0].numpy().astype(np.float64)


class Cohort:
    def __init__(self):
        self.rec = {}

    def record(self, env, tapes, trs, mem, cfg, u):
        keys = [k for k, e in mem.items() if e['authorized'] and abs(e['dv']) > 1e-9]
        kset = set(keys)
        for tp, tr in zip(tapes, trs):
            for t in range(env.cfg.T):
                k = state_key(env, tp, t, float(tr['obs'][t, 0]), cfg)
                if k in kset:
                    self.rec.setdefault((u, k), dict(d=float(np.sign(mem[k]['dv'])), dv=float(mem[k]['dv']), n=int(mem[k]['n']),
                                                     obs=[]))['obs'].append(tr['obs'][t].copy())

    def freeze(self):
        self.keys = sorted(self.rec.keys(), key=lambda x: (x[0], str(x[1])))
        self.d = np.array([self.rec[k]['d'] for k in self.keys], np.float64)
        self.sizes = [len(self.rec[k]['obs']) for k in self.keys]
        self.cut = np.cumsum([0] + self.sizes)
        self.O = (torch.as_tensor(np.stack([o for k in self.keys for o in self.rec[k]['obs']]), dtype=torch.float32)
                  if self.keys else None)

    def per_lesson_mu(self, policy):
        if not self.keys:
            return []
        m = mu_v(policy, self.O)
        return [float(m[self.cut[i]:self.cut[i + 1]].mean()) for i in range(len(self.keys))]

    def mean_c(self, policy):
        if not self.keys:
            return None
        return float(np.mean(self.d * np.array(self.per_lesson_mu(policy))))

    def describe(self):
        return dict(n_lessons=len(self.keys), n_states=int(sum(self.sizes)),
                    lessons=[dict(u=int(k[0]), key=[int(x) for x in k[1]], d=self.rec[k]['d'], dv=self.rec[k]['dv'],
                                  n_tapes=self.rec[k]['n'], n_obs=len(self.rec[k]['obs'])) for k in self.keys],
                    obs_sha256=sha_bytes(self.O.numpy().tobytes()) if self.keys else None)


def one_round(env, cfg, ccfg, policy, opt, rng, u, teach_w, shadow, shadow_snaps, cohort=None):
    tapes = [env.make_tape(int(s)) for s in rng.randint(0, 400000, cfg.batch)]
    trs, IS = collect(env, tapes, policy, rng, explore=True)
    stats = dict(n_probe=0, n_reject_verify=0, n_tail=0)
    cand, nf = candidates(env, tapes, trs, IS, cfg, stats)
    mem = build_memory(cand, nf, cfg, ccfg, env)
    den = persist_mass(mem)
    TS, cov = teach_states(env, tapes, trs, mem, cfg, policy)
    if cohort is not None:
        cohort.record(env, tapes, trs, mem, cfg, u)
    sp = None
    if shadow is not None:
        shadow.load_state_dict(shadow_snaps[min(u, len(shadow_snaps) - 1)])
        with torch.no_grad():
            Oall = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
            sp = (torch.sigmoid(shadow.mu(shadow.body(Oall))),
                  torch.as_tensor(cov, dtype=torch.float32))
    tel = dict(steps=[])
    n_t = pain_update(policy, opt, trs, cfg, ccfg, TS, teach_w, sp, den, tel)
    x = dict(u=u, rho_used=float(ccfg.rho_P), teach_w_used=float(teach_w),
             n_anchor_states=(int((cov == 0).sum()) if shadow is not None else 0),
             n_TS=(0 if TS is None else int(TS['n_states'])), n_entries=(0 if TS is None else int(TS['n_entries'])))
    return IS, stats, mem, den, tel, n_t, x


class State:
    pass


def val_and_hist(env, cfg, ccfg, S, u, IS, stats, mem, den, tel, n_t, val_tapes, base_mean, base_curve, base_mean60=None):
    if tel['steps'] and any(s['gcorr'] > 0 for s in tel['steps']):
        S.exec_count += 1; S.exec_last = u
        if S.exec_first is None: S.exec_first = u
    if base_mean is not None and u % 4 == 0:
        vI = np.array([tr['IS'] for tr in rollout_many(env, val_tapes, S.policy)])
        vm = float(vI.mean()); vc = float(vI[vI <= np.quantile(vI, 0.05)].mean())
        thr_u = base_curve.get(u, base_mean) if base_curve else base_mean
        S.teach_w = (min(cfg.teach_w, S.teach_w * 1.15) if vm >= thr_u - cfg.mean_budget
                     else max(0.02, S.teach_w * 0.6))
        if vm >= base_mean - cfg.mean_budget and (S.best_snap is None or vc > S.best_snap[0]):
            S.best_snap = (vc, {k: v.detach().clone() for k, v in S.policy.state_dict().items()})
        if base_mean60 is not None and vm >= base_mean60 - cfg.mean_budget and (S.best60 is None or vc > S.best60[0]):
            S.best60 = (vc, {k: v.detach().clone() for k, v in S.policy.state_dict().items()})
    st = [e['status'] for e in mem.values()]
    auth_regs = [r for e in mem.values() if e['authorized'] for r in e['regs']]
    sum_auth = sum(e['w_auth'] for e in mem.values())
    S.hist.append(dict(u=u, IS=float(IS.mean()), teach_w=S.teach_w, n_teach=n_t, **stats,
                       n_keys=len(mem), n_auth=st.count('auth') if not ccfg.force_empty else 0,
                       n_pending=st.count('pending'), n_demoted=st.count('demoted'),
                       auth_share_mass=float(sum_auth / den) if den > 0 else 0.0,
                       auth_events=len(auth_regs), auth_events_L=int(sum(r == 1 for r in auth_regs)),
                       tel=tel))


def final_res(env, cfg, ccfg, policy, best_snap, teach_w, hist, exec_, ev_tapes, val_tapes):
    pol = copy.deepcopy(policy)
    if best_snap is not None:
        pol.load_state_dict(best_snap[1]); ckpt = 'feasible'
    else:
        ckpt = 'fallback'
    res = evaluate(env, pol, ev_tapes)
    res['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, pol)]))
    res.update(arm='pain-ppo', seed=cfg.seed, ckpt=ckpt, teach_w_end=float(teach_w), hist=copy.deepcopy(hist),
               pain_cfg=ccfg.as_dict(), exec=dict(first=exec_[0], last=exec_[1], count=exec_[2]))
    return res


def live_eval(env, policy, ev_tapes, val_tapes):
    r = evaluate(env, policy, ev_tapes)
    r['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, policy)]))
    return r


def backbones(seed):
    c60 = Cfg(n_updates=U_F, seed=seed); c60.n_eval = 6000
    with contextlib.redirect_stdout(io.StringIO()):
        b60, polB60, (sn60, vc60) = run('no-teach', c60, verbose=False, save_snaps=True)
    c120 = Cfg(n_updates=U_END, seed=seed); c120.n_eval = 6000
    with contextlib.redirect_stdout(io.StringIO()):
        b120, polB120, (sn120, vc120) = run('no-teach', c120, verbose=False, save_snaps=True)
    chk = dict(snaps_prefix_identical=bool(len(sn60) == U_F and len(sn120) == U_END and snaps_equal(sn60, sn120[:U_F])),
               val_curve_prefix_identical=bool({k: v for k, v in vc120.items() if k < U_F} == vc60),
               piB_equals_B60_final=bool(all(torch.equal(polB60.state_dict()[k], sn60[U_F - 1][k]) for k in sn60[U_F - 1])),
               hist_prefix_identical=bool(json.dumps(b120['hist'][:U_F]) == json.dumps(b60['hist'])),
               val_curve_keys_120=sorted(int(k) for k in vc120.keys()))
    return b60, sn60, vc60, b120, sn120, vc120, chk


def run_fork(seed, arm_name, rho_arm, progress=None):
    t0 = time.time()
    b60, sn60, vc60, b120, sn120, vc120, bchk = backbones(seed)
    if not (bchk['snaps_prefix_identical'] and bchk['val_curve_prefix_identical'] and bchk['piB_equals_B60_final']
            and bchk['hist_prefix_identical']):
        raise RuntimeError(f'backbone prefix check failed: {bchk}')
    base_mean = b120['val_mean']; base_mean60 = b60['val_mean']; base_curve = vc120; shadow_snaps = sn120
    cfg, ccfg = final_cfgs(seed, U_END)
    env = CleanCorridor(CleanConfig())
    torch.manual_seed(cfg.seed); rng = np.random.RandomState(cfg.seed)
    policy = Policy(sigma0=cfg.sigma0); opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    ev_tapes = [env.make_tape(getattr(cfg, 'ev_seed0', 900000) + i) for i in range(cfg.n_eval)]
    val_tapes = [env.make_tape(800000 + i) for i in range(300)]
    S = State(); S.policy = policy; S.teach_w = cfg.teach_w; S.hist = []; S.best_snap = None; S.best60 = None
    shadow = None
    if shadow_snaps is not None and cfg.spill_w > 0.0:
        shadow = Policy(sigma0=cfg.sigma0)
    S.exec_first = S.exec_last = None; S.exec_count = 0
    xr = []; cohort = Cohort()
    for u in range(U_F):
        IS, stats, mem, den, tel, n_t, x = one_round(env, cfg, ccfg, S.policy, opt, rng, u, S.teach_w, shadow, shadow_snaps,
                                                          cohort if U_F - WIN <= u < U_F else None)
        val_and_hist(env, cfg, ccfg, S, u, IS, stats, mem, den, tel, n_t, val_tapes, base_mean, base_curve, base_mean60)
        xr.append(x)
    cohort.freeze()
    res60 = final_res(env, cfg, ccfg, S.policy, S.best60, S.teach_w, S.hist, (S.exec_first, S.exec_last, S.exec_count), ev_tapes, val_tapes)
    res60['cfg_overrides'] = {}; res60['spill_w'] = cfg.spill_w; res60['q_tail'] = cfg.q_tail; res60['dir_agree'] = cfg.dir_agree
    live_uf = live_eval(env, S.policy, ev_tapes, val_tapes)
    fork = dict(policy=copy.deepcopy(S.policy), opt_sd=copy.deepcopy(opt.state_dict()), rng=rng.get_state(),
                torch_rng=torch.get_rng_state().clone(), teach_w=S.teach_w, best_snap=copy.deepcopy(S.best_snap),
                exec=(S.exec_first, S.exec_last, S.exec_count), hist=copy.deepcopy(S.hist))
    fork_sha = dict(policy=state_sha(fork['policy'].state_dict()), opt=opt_sha(opt), rng=rng_sha(fork['rng']),
                    torch_rng=sha_bytes(fork['torch_rng'].numpy().tobytes()), teach_w=float(S.teach_w),
                    best_snap=(None if S.best_snap is None else [S.best_snap[0], state_sha(S.best_snap[1])]))
    pol_uf = copy.deepcopy(S.policy)
    X = State(); X.policy = copy.deepcopy(fork['policy'])
    optX = torch.optim.Adam(X.policy.parameters(), lr=cfg.lr); optX.load_state_dict(copy.deepcopy(fork['opt_sd']))
    rngX = np.random.RandomState(); rngX.set_state(fork['rng'])
    torch.set_rng_state(fork['torch_rng'])
    ccX = copy.deepcopy(ccfg); ccX.rho_P = float(rho_arm)
    X.teach_w = fork['teach_w']; X.best_snap = copy.deepcopy(fork['best_snap']); X.best60 = None
    X.exec_first, X.exec_last, X.exec_count = fork['exec']; X.hist = copy.deepcopy(fork['hist'])
    curve = []; pol_mid = None
    for u in range(U_F, U_END):
        IS, stats, mem, den, tel, n_t, x = one_round(env, cfg, ccX, X.policy, optX, rngX, u, X.teach_w, shadow, shadow_snaps)
        val_and_hist(env, cfg, ccX, X, u, IS, stats, mem, den, tel, n_t, val_tapes, base_mean, base_curve)
        xr.append(x)
        curve.append(cohort.mean_c(X.policy))
        if u == U_MID - 1:
            pol_mid = copy.deepcopy(X.policy)
        if progress is not None and (u + 1) % 20 == 0:
            progress(u)
    arm_res = final_res(env, cfg, ccX, X.policy, X.best_snap, X.teach_w, X.hist, (X.exec_first, X.exec_last, X.exec_count),
                        ev_tapes, val_tapes)
    live_uend = live_eval(env, X.policy, ev_tapes, val_tapes)
    polB = copy.deepcopy(X.policy)

    def mu_of_sd(sd):
        polB.load_state_dict(sd); return cohort.per_lesson_mu(polB)

    curve_B = {}
    for u in range(U_F - 1, U_END):
        polB.load_state_dict(sn120[u]); curve_B[str(u + 1)] = cohort.mean_c(polB)
    comp = dict(d=cohort.d.tolist(),
                mu_piB=mu_of_sd(sn60[U_F - 1]), mu_uf=cohort.per_lesson_mu(pol_uf), mu_mid=cohort.per_lesson_mu(pol_mid),
                mu_uend=cohort.per_lesson_mu(X.policy),
                mu_B_same_round={str(U_F): mu_of_sd(sn120[U_F - 1]), str(U_MID): mu_of_sd(sn120[U_MID - 1]),
                                 str(U_END): mu_of_sd(sn120[U_END - 1])},
                curve_arm_mean_c_after_update=dict(zip([str(u + 1) for u in range(U_F, U_END)], curve)),
                curve_B_mean_c_after_update=curve_B)
    out = dict(
        meta=dict(seed=seed, arm=arm_name, rho_arm=float(rho_arm), rho_install=RHO_SET, u_f=U_F, u_mid=U_MID, u_end=U_END,
                  cohort_window=[U_F - WIN, U_F - 1], secs=time.time() - t0,
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, torch_threads=torch.get_num_threads(),
                  cfg=dict(cfg.__dict__), pain_cfg_install=ccfg.as_dict(), pain_cfg_arm=ccX.as_dict(),
                  base_mean_120=base_mean, base_mean_60=base_mean60),
        backbone_check=bchk, backbone60=b60, backbone120=b120,
        install=dict(res60=res60, live_uf=live_uf, fork_sha=fork_sha),
        cohort=cohort.describe(), compliance=comp,
        arm_res=arm_res, live_uend=live_uend, xrounds=xr)
    return out


def main():
    ap = argparse.ArgumentParser(description='Retention fork: train PAIN-PPO for 60 updates, then continue 60 more with the arm cap.')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arm', required=True, choices=sorted(ARMS))
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f'{a.arm}_{a.seed}.json')
    t0 = time.time()
    out = run_fork(a.seed, a.arm, ARMS[a.arm], progress=lambda u: print(f'seed {a.seed} {a.arm} update {u + 1} {time.time() - t0:.0f}s', flush=True))
    json.dump(out, open(path + '.part', 'w'), default=float)
    os.replace(path + '.part', path)
    ar = out['arm_res']; post = [s for h in ar['hist'][U_F:] for s in h['tel']['steps']]
    print(f"seed {a.seed} {a.arm} rho {ARMS[a.arm]:g}: {time.time() - t0:.0f}s, post-fork steps {len(post)}, "
          f"correction > 0 in {sum(s['gcorr'] > 0 for s in post)}, cohort entries {out['cohort']['n_lessons']} -> {path}", flush=True)


if __name__ == '__main__':
    main()
