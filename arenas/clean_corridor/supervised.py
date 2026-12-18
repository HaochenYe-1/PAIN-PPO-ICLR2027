"""Teachers that reuse PAIN-PPO's admitted evidence but replace the Pain loss with a plain teaching loss.

Both arms build the memory exactly as PAIN-PPO does (tail screening, same-tape replay for supA16,
cross-tape gate with n_min = 2 and direction agreement) and keep the mean-budget throttle, the
shadow anchor and best-feasible snapshot selection. Only the loss on the taught states differs:

  supA16      supervised regression: a ridge fit obs -> verified correction on the states that have
              an authorized entry, applied as a squared-error target at the 16.4% of batch states
              with the largest predicted correction (the state share PAIN-PPO itself teaches)
  fema-style  failure memory with its own loss: severity-weighted records (no replay) filed in the
              same memory, taught with the baseline squared-error loss of clean_core.teach_terms
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import arenas.clean_corridor.clean_core as CC
import arenas.clean_corridor.pain_update as PU
from arenas.clean_corridor.clean_core import Policy, collect, rollout_many, evaluate, state_key, _fit_ridge
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, L as REG_L

SUP_ARMS = {
    'supA16': dict(CC.ARMS['supervised'], sup_frac=0.164),
    'fema-style': dict(teach=True, shuffle_keys=False, fema_faithful=True),
}


def fema_candidates(env, tapes, trs, IS, cfg, stats):
    """Failure-memory records: every tail step, direction away from the executed speed, log-severity weight."""
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    stats['n_tail'] = len(idx)
    cand = {}
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
            S_ = max(0.0, (float(np.quantile(IS, cfg.q_tail)) - float(IS[i])) / cfg.fema_s_tail)
            P_ = float(np.log1p(S_))
            if P_ <= 1e-4: continue
            dv = -cfg.fema_sev_db if a0 > 0.5 else cfg.fema_sev_db
            cand.setdefault(state_key(env, tp, t, w, cfg), []).append((dv, P_, int(tp['seed']), int(tp['regime'])))
            stats['n_probe'] += 1
    return cand, nf


def _sup_topk(env, tapes, trs, lessons, cfg, arm, policy=None, cov_out=None):
    """Ridge fit on the lesson states, then teach the top sup_frac share of batch states by |prediction|."""
    if not lessons or not arm['teach']:
        return None, None
    O, TG = [], []
    Xs, ys = [], []
    for tp, tr in zip(tapes, trs):
        for t in range(env.cfg.T):
            k = state_key(env, tp, t, float(tr['obs'][t, 0]), cfg)
            ls = lessons.get(k)
            if ls is not None:
                Xs.append(tr['obs'][t]); ys.append(ls['dv'])
    if len(Xs) < 8:
        return None, None
    wgt = _fit_ridge(np.stack(Xs), np.array(ys), cfg.sup_ridge)
    if wgt is None:
        return None, None
    G = []
    for _i, (tp, tr) in enumerate(zip(tapes, trs)):
        ob = tr['obs']
        pred = np.hstack([ob, np.ones((len(ob), 1))]) @ wgt
        for t in range(env.cfg.T):
            step = float(np.clip(cfg.eta * pred[t], -cfg.rho_cap * cfg.probe_d,
                                 cfg.rho_cap * cfg.probe_d))
            O.append(ob[t]); TG.append(step)
            G.append(abs(float(pred[t])))
    N = len(O); f = float(arm['sup_frac'])
    if f >= 1.0:
        keep = np.ones(N, bool)
    else:
        kk = int(round(f * N))
        order = np.argsort(-np.asarray(G), kind='stable')
        keep = np.zeros(N, bool); keep[order[:kk]] = True
    idx = np.nonzero(keep)[0]
    if cov_out is not None:
        cov_out[idx] = 1.0
    O = [O[i] for i in idx]; TG = [TG[i] for i in idx]
    Ot = torch.as_tensor(np.stack(O), dtype=torch.float32)
    steps = torch.as_tensor(np.array(TG), dtype=torch.float32)
    with torch.no_grad():
        mu0 = torch.sigmoid(policy.mu(policy.body(Ot)))[:, 0]
    return Ot, torch.clamp(mu0 + steps, 0.0, 1.0)


def teach_terms(env, tapes, trs, lessons, cfg, arm, policy=None, cov_out=None):
    if 'sup_frac' in arm:
        return _sup_topk(env, tapes, trs, lessons, cfg, arm, policy, cov_out)
    return CC.teach_terms(env, tapes, trs, lessons, cfg, arm, policy, cov_out=cov_out)


def run_supervised(arm_name, cfg, n_min=2, force_empty=False, base_mean=None, shadow_snaps=None, base_curve=None):
    """Train one teacher of SUP_ARMS on PAIN-PPO's admitted memory and evaluate it."""
    arm = SUP_ARMS[arm_name]
    env = CleanCorridor(CleanConfig())
    torch.manual_seed(cfg.seed); rng = np.random.RandomState(cfg.seed)
    policy = Policy(sigma0=cfg.sigma0); opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    ev_tapes = [env.make_tape(getattr(cfg, 'ev_seed0', 900000) + i) for i in range(cfg.n_eval)]
    val_tapes = [env.make_tape(800000 + i) for i in range(300)]
    teach_w = cfg.teach_w; hist = []; best_snap = None
    shadow = None
    if shadow_snaps is not None and cfg.spill_w > 0.0 and arm['teach']:
        shadow = Policy(sigma0=cfg.sigma0)
    adm = PU.PainCfg(n_min=n_min, force_empty=force_empty)
    exec_count = 0; exec_first = exec_last = None
    for u in range(cfg.n_updates):
        tapes = [env.make_tape(int(s)) for s in rng.randint(0, 400000, cfg.batch)]
        trs, IS = collect(env, tapes, policy, rng, explore=True)
        stats = dict(n_probe=0, n_reject_verify=0, n_tail=0)
        if arm.get('fema_faithful'):
            cand, nf = fema_candidates(env, tapes, trs, IS, cfg, stats)
        else:
            cand, nf = PU.candidates(env, tapes, trs, IS, cfg, stats)
        mem = PU.build_memory(cand, nf, cfg, adm, env)
        lessons = {k: dict(dv=e['dv'], n_tapes=e['n'], regs=e['regs']) for k, e in mem.items() if e['authorized']}
        cov = np.zeros(len(tapes) * env.cfg.T, np.float32) if shadow is not None else None
        tt = teach_terms(env, tapes, trs, lessons, cfg, arm, policy, cov_out=cov)
        sp = None
        if shadow is not None:
            shadow.load_state_dict(shadow_snaps[min(u, len(shadow_snaps) - 1)])
            with torch.no_grad():
                Oall = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
                sp = (torch.sigmoid(shadow.mu(shadow.body(Oall))),
                      torch.as_tensor(cov, dtype=torch.float32))
        n_t = CC.ppo_update(policy, opt, trs, cfg, teach=tt, teach_w=teach_w, spill=sp)
        if tt is not None and tt[0] is not None and n_t > 0:
            exec_count += 1; exec_last = u
            if exec_first is None: exec_first = u
        if base_mean is not None and u % 4 == 0:
            vI = np.array([tr['IS'] for tr in rollout_many(env, val_tapes, policy)])
            vm = float(vI.mean()); vc = float(vI[vI <= np.quantile(vI, 0.05)].mean())
            thr_u = base_curve.get(u, base_mean) if base_curve else base_mean
            teach_w = (min(cfg.teach_w, teach_w * 1.15) if vm >= thr_u - cfg.mean_budget
                       else max(0.02, teach_w * 0.6))
            if vm >= base_mean - cfg.mean_budget and (best_snap is None or vc > best_snap[0]):
                best_snap = (vc, {k: v.detach().clone() for k, v in policy.state_dict().items()})
        st = [e['status'] for e in mem.values()]
        auth_regs = [r for k, e in mem.items() if e['authorized'] for r in e['regs']]
        hist.append(dict(u=u, IS=float(IS.mean()), teach_w=teach_w, n_teach=n_t, **stats, n_lessons=len(lessons), n_keys=len(mem),
                         n_auth=len(lessons), n_pending=st.count('pending'), n_demoted=st.count('demoted'),
                         auth_events=len(auth_regs), auth_events_L=int(sum(r == REG_L for r in auth_regs)),
                         lessons_n2=int(sum(e['n_tapes'] == 2 for e in lessons.values()))))
    ckpt = 'n/a'
    if base_mean is not None:
        if best_snap is not None:
            policy.load_state_dict(best_snap[1]); ckpt = 'feasible'
        else:
            ckpt = 'fallback'
    res = evaluate(env, policy, ev_tapes)
    res['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, policy)]))
    res.update(arm='supervised:' + arm_name, seed=cfg.seed, ckpt=ckpt, teach_w_end=float(teach_w), hist=hist,
               adm=dict(n_min=n_min, force_empty=force_empty, dir_agree=cfg.dir_agree), exec=dict(first=exec_first, last=exec_last, count=exec_count))
    return res
