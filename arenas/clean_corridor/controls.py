"""Component controls of PAIN-PPO in the corridor.

Each control replaces one part of the evidence pipeline and keeps everything else of the final
algorithm (cap, throttle, anchor, snapshot selection) unchanged. A control is an admission rule:
a candidate builder, a key function and a memory builder.

  pain      the final algorithm through this code path
  sev       severity only: every tail step proposes the slow-down/speed-up direction of the old
            action, weighted by how far the episode fell below the tail threshold (no replay)
  fema      failure memory: as sev, with a log-severity weight and fixed step (failure-mode style)
  shuf      shuffled keys: verified records are filed under a hash of (seed, tape, step)
  keepall   no cross-tape gate (n_min 1, no direction agreement)
  noguard   as keepall and support weight fixed to one
  randK     screening control: as many entries as PAIN authorizes, picked at random from the pool,
            with PAIN's own amplitudes permuted over them
  topmaxK   screening control: the same number of entries with the strongest single record
  thin      2x2 control: PAIN's entries thinned to the state coverage of randK
  dense     2x2 control: random entries filled up to PAIN's state coverage
  indep<n>  independent verification: the alternative action is scored on n fresh conditional
            realizations instead of the same recorded realization
"""
import os, sys, math, zlib
from collections import Counter
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import arenas.clean_corridor.pain_update as C
from arenas.clean_corridor.pain_update import PainCfg, build_memory, persist_mass, pain_update
from arenas.clean_corridor.clean_core import Policy, collect, rollout_many, evaluate, state_key
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, NORMAL, L as REG_L, U, H, V_REF_EXO


def key_true(env, tp, t, w, cfg):
    return state_key(env, tp, t, w, cfg)


def key_shuf(env, tp, t, w, cfg):
    return state_key(env, tp, t, w, cfg, True)


def candidates_x(env, tapes, trs, IS, cfg, stats, keyfn):
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    _cfn = float(getattr(cfg, 'cf_noise', 0.0))
    _cfr = np.random.RandomState(cfg.seed + 77777) if _cfn > 0 else None
    _cfu = _cfn * env.cfg.eps_v * cfg.probe_d
    thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    stats['n_tail'] = len(idx)
    cand = {}
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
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
            cand.setdefault(keyfn(env, tp, t, w, cfg), []).append(
                (best[0], best[1], int(tp['seed']), int(tp['regime'])))
    return cand, nf


def candidates_sev(env, tapes, trs, IS, cfg, stats):
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    stats['n_tail'] = len(idx)
    cand = {}
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
            sev = max(0.0, float(np.quantile(IS, cfg.q_tail) - IS[i]))
            if sev <= 0: continue
            dv = -cfg.probe_d if a0 > 0.5 else cfg.probe_d
            cand.setdefault(state_key(env, tp, t, w, cfg), []).append(
                (dv, sev, int(tp['seed']), int(tp['regime'])))
            stats['n_probe'] += 1
    return cand, nf


def candidates_fema(env, tapes, trs, IS, cfg, stats):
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
            cand.setdefault(state_key(env, tp, t, w, cfg), []).append(
                (dv, cfg.fema_s_tail * P_, int(tp['seed']), int(tp['regime'])))
            stats['n_probe'] += 1
    return cand, nf


def _pair_rng(cfg):
    r = getattr(cfg, '_pair_rng', None)
    if r is None:
        r = np.random.RandomState((int(cfg.seed) * 7919 + 424242) & 0x7FFFFFFF)
        cfg._pair_rng = r
    return r


def returns_open_loop(env, regime, ts, h, relu, keff, wexo, xi, A, P):
    c = env.cfg
    vs = np.clip(A[None, :] + c.sigma_v * xi, 0.0, 1.0)
    R = c.eps_v * vs.sum(1) - c.c_p * float(((P - 0.5) ** 2).sum())
    M, T = vs.shape
    cs = np.concatenate([np.zeros((M, 1)), np.cumsum(vs, 1)], 1)
    w = np.where(ts > 0, cs[np.arange(M), ts] / np.maximum(ts, 1), 0.0)
    K = keff * relu
    if regime == NORMAL:
        sh = np.zeros(M)
    elif regime == REG_L:
        sh = -K * (0.5 + c.g_L * (w - 0.5))
    elif regime == U:
        sh = -K * wexo
    else:
        sh = -K * c.kappa_H * np.where(h > 0, w, 1.0 - w)
    return R + np.where(K > 0, sh, 0.0)


def draw_fresh(env, rng, M, xi_past, t):
    c = env.cfg; T = c.T; half = T // 2
    if int(getattr(c, 'ts_fixed', -1)) >= 0:
        ts = np.full(M, int(c.ts_fixed))
    else:
        ts = rng.randint(half - c.ts_noise, half + c.ts_noise + 1, size=M)
    h = rng.choice([-1, 1], size=M)
    xi = np.empty((M, T)); xi[:, :t] = xi_past[None, :t]; xi[:, t:] = rng.normal(0.0, 1.0, size=(M, T - t))
    relu = np.maximum(0.0, np.abs(rng.normal(0.0, 1.0, size=M)) - c.tail_m0)
    keff = c.K_L * (1.0 + c.sigma_K * np.abs(rng.normal(0.0, 1.0, size=M)))
    xsh = rng.normal(0.0, 1.0, size=(M, T))
    msk = np.arange(T)[None, :] < np.maximum(ts, 1)[:, None]
    wexo = (np.clip(V_REF_EXO + c.sigma_v * xsh, 0.0, 1.0) * msk).sum(1) / msk.sum(1)
    return ts, h, relu, keff, wexo, xi


_EMPTY = (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 0)))


def tail_draws(env, rng, need, regime, xi_past, t, A0, P, thr, max_draw=400000, chunk=4096):
    parts = []; got = 0; n_drawn = 0
    if need <= 0:
        return _EMPTY, 0
    while got < need and n_drawn < max_draw:
        d = draw_fresh(env, rng, chunk, xi_past, t); n_drawn += chunk
        ok = np.where(returns_open_loop(env, regime, *d, A0, P) <= thr)[0][:need - got]
        if len(ok):
            parts.append(tuple(x[ok] for x in d)); got += len(ok)
    if not parts:
        return _EMPTY, n_drawn
    return tuple(np.concatenate([q[k] for q in parts]) for k in range(6)), n_drawn


def _R_of(env, regime, draws, A, P):
    if len(draws[0]) == 0:
        return np.zeros(0)
    return returns_open_loop(env, regime, *draws, A, P)


def candidates_indep(n):
    n = int(n)

    def f(env, tapes, trs, IS, cfg, stats):
        nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
        rng = _pair_rng(cfg)
        thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
        stats['n_tail'] = len(idx)
        for k in ('n_indep_eval', 'n_indep_short', 'n_indep_drawn'):
            stats.setdefault(k, 0)
        cand = {}
        for i in idx:
            tp = tapes[i]; tr = trs[i]; reg = int(tp['regime'])
            A0 = tr['act'][:, 0].astype(np.float64); P = tr['act'][:, 1].astype(np.float64)
            for t in range(env.cfg.T):
                a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
                ref, nd = tail_draws(env, rng, n - 1, reg, tp['xi'], t, A0, P, thr)
                stats['n_indep_drawn'] += nd
                R_old = np.concatenate([[float(IS[i])], _R_of(env, reg, ref, A0, P)])
                best = None
                for dv in (+cfg.probe_d, -cfg.probe_d):
                    a_new = float(np.clip(a0 + dv, 0.0, 1.0))
                    if abs(a_new - a0) < 1e-6: continue
                    A1 = A0.copy(); A1[t] = a_new
                    dr, nd = tail_draws(env, rng, n, reg, tp['xi'], t, A0, P, thr)
                    stats['n_indep_drawn'] += nd
                    stats['n_probe'] += 1
                    if len(dr[0]) < n or len(R_old) < n:
                        stats['n_indep_short'] += 1; continue
                    stats['n_indep_eval'] += 1
                    g = float(_R_of(env, reg, dr, A1, P).mean() - R_old.mean())
                    if g > nf and (best is None or g > best[1]):
                        best = (a_new - a0, g)
                if best is None:
                    stats['n_reject_verify'] += 1; continue
                _k = state_key(env, tp, t, w, cfg, None)
                cand.setdefault(_k, []).append((best[0], best[1], int(tp['seed']), int(tp['regime'])))
        return cand, nf
    return f


def mem_pain(cand, nf, cfg, pcfg, env, ctx):
    return build_memory(cand, nf, cfg, pcfg, env), None, {}


def _crc(*xs):
    return zlib.crc32('|'.join(str(x) for x in xs).encode()) & 0x7FFFFFFF


def _fill(order_keys, cnt, target):
    out, cum = [], 0
    for k in order_keys:
        c = cnt.get(k, 0)
        if cum >= target: break
        if abs(cum + c - target) <= abs(cum - target) or not out:
            out.append(k); cum += c
        else:
            break
    return out, cum


def _matched_entry(base, sgn, amp):
    e = dict(base)
    a_dv, a_P = amp
    e.update(dv=float(sgn * a_dv), P=float(a_P), w_persist=float(a_P), w_auth=float(a_P), authorized=True, status='auth')
    return e


def mem_matched(rule):
    def f(cand, nf, cfg, pcfg, env, ctx):
        memP = build_memory(cand, nf, cfg, pcfg, env)
        denP = persist_mass(memP)
        AP = [k for k, e in memP.items() if e['authorized']]
        K = len(AP)
        amps = [(abs(memP[k]['dv']), memP[k]['P']) for k in AP]
        pool = list(cand.keys())
        seed, u = cfg.seed, ctx['u']
        ex = dict(K=K, pool_keys=len(pool))
        if rule in ('randK', 'thin'):
            rng = np.random.RandomState(_crc(seed, u, 'randK'))
            order = list(rng.permutation(len(pool)))
            pick_r = [pool[j] for j in order[:K]]
            perm_r = rng.permutation(K) if K > 0 else []
        if rule == 'randK':
            mem = {k: _matched_entry(memP[k], np.sign(memP[k]['dv']), amps[perm_r[j]]) for j, k in enumerate(pick_r)}
        elif rule == 'topmaxK':
            rng = np.random.RandomState(_crc(seed, u, 'topmaxK'))
            sc_ = np.array([max(r[1] for r in cand[k]) for k in pool])
            order = list(np.lexsort((np.arange(len(pool)), -sc_)))
            perm = rng.permutation(K) if K > 0 else []
            mem = {}
            for j, k in enumerate([pool[i] for i in order[:K]]):
                best = max(cand[k], key=lambda x: x[1])
                mem[k] = _matched_entry(memP[k], np.sign(best[0]), amps[perm[j]])
        elif rule == 'thin':
            cnt = ctx['cnt']
            C_R = sum(cnt.get(k, 0) for k in pick_r); C_P = sum(cnt.get(k, 0) for k in AP)
            order = np.random.RandomState(_crc(seed, u, 'thin')).permutation(len(AP))
            pick, cum = _fill([AP[j] for j in order], cnt, C_R)
            mem = {k: dict(memP[k]) for k in pick}
            ex.update(cov_target=C_R, cov_got=cum, cov_P=C_P, cov_R=C_R)
        elif rule == 'dense':
            cnt = ctx['cnt']
            C_P = sum(cnt.get(k, 0) for k in AP)
            rng = np.random.RandomState(_crc(seed, u, 'dense'))
            order = rng.permutation(len(pool))
            pick, cum = _fill([pool[j] for j in order], cnt, C_P)
            perm = rng.permutation(K) if K > 0 else []
            mem = {}
            for j, k in enumerate(pick):
                if K > 0:
                    mem[k] = _matched_entry(memP[k], np.sign(memP[k]['dv']), amps[perm[j % K]])
                else:
                    mem[k] = _matched_entry(memP[k], 0.0, (0.0, 0.0))
            ex.update(cov_target=C_P, cov_got=cum, cov_P=C_P)
        else:
            raise ValueError(rule)
        ex['n_matched'] = len(mem)
        return mem, denP, ex
    return f


ADM = {
    'pain':    dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_pain),
    'sev':     dict(cand=candidates_sev, key=key_true, mem=mem_pain),
    'fema':    dict(cand=candidates_fema, key=key_true, mem=mem_pain),
    'shuf':    dict(cand=lambda *a: candidates_x(*a, key_shuf), key=key_shuf, mem=mem_pain),
    'keepall': dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_pain),
    'noguard': dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_pain),
    'randK':   dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_matched('randK')),
    'topmaxK': dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_matched('topmaxK')),
    'thin':    dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_matched('thin'), need_cnt=True),
    'dense':   dict(cand=lambda *a: C.candidates(*a), key=key_true, mem=mem_matched('dense'), need_cnt=True),
}


def adm_of(name):
    if name.startswith('indep'):
        return dict(cand=candidates_indep(int(name[5:])), key=key_true, mem=mem_pain)
    return ADM[name]


def teach_states_x(env, tapes, trs, mem, cfg, policy, keyfn):
    keys = [k for k, e in mem.items() if e['authorized'] and abs(e['dv']) > 1e-9]
    if not keys:
        return None, np.zeros(len(tapes) * env.cfg.T, np.float32)
    kidx = {k: j for j, k in enumerate(keys)}
    O, J, cov = [], [], np.zeros(len(tapes) * env.cfg.T, np.float32)
    LV = []; RL = []
    for _i, (tp, tr) in enumerate(zip(tapes, trs)):
        for t in range(env.cfg.T):
            k = keyfn(env, tp, t, float(tr['obs'][t, 0]), cfg)
            j = kidx.get(k)
            if j is None: continue
            cov[_i * env.cfg.T + t] = 1.0
            O.append(tr['obs'][t]); J.append(j)
            LV.append(int(tp['regime']) == REG_L and t < int(tp['t_shock']))
            RL.append(int(tp['regime']) == REG_L)
    Ot = torch.as_tensor(np.stack(O), dtype=torch.float32)
    Jt = torch.as_tensor(np.array(J, np.int64))
    dv = torch.as_tensor(np.array([mem[k]['dv'] for k in keys]), dtype=torch.float32)[Jt]
    with torch.no_grad():
        mu0 = torch.sigmoid(policy.mu(policy.body(Ot)))[:, 0]
    tgt = torch.clamp(mu0 + dv, 0.0, 1.0)
    d = tgt - mu0
    keep = d.abs() > 1e-9
    w_auth = torch.as_tensor(np.array([mem[k]['w_auth'] for k in keys]), dtype=torch.float32)
    TS = dict(O=Ot[keep], J=Jt[keep], absd=d.abs()[keep], sgn=torch.sign(d)[keep], mu0=mu0[keep],
              n_entries=len(keys), w_auth=w_auth, n_states=int(keep.sum()))
    TS['kreg'] = torch.as_tensor(np.array([(int(k[0]) if isinstance(k[0], (int, np.integer)) else -1) for k in keys], np.int64))
    TS['kn'] = torch.as_tensor(np.array([mem[k]['n'] for k in keys], np.int64))
    TS['lev'] = torch.as_tensor(np.array(LV, bool))[keep]
    TS['regL'] = torch.as_tensor(np.array(RL, bool))[keep]
    if TS['n_states'] == 0:
        return None, cov
    return TS, cov


def run_control(cfg, pcfg, adm_name, base_mean=None, shadow_snaps=None, base_curve=None, env_cfg=None):
    adm = adm_of(adm_name)
    env = CleanCorridor(env_cfg if env_cfg is not None else CleanConfig())
    torch.manual_seed(cfg.seed); rng = np.random.RandomState(cfg.seed)
    policy = Policy(sigma0=cfg.sigma0); opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    ev_tapes = [env.make_tape(getattr(cfg, 'ev_seed0', 900000) + i) for i in range(cfg.n_eval)]
    val_tapes = [env.make_tape(800000 + i) for i in range(300)]
    teach_w = cfg.teach_w; hist = []; best_snap = None
    shadow = None
    if shadow_snaps is not None and cfg.spill_w > 0.0:
        shadow = Policy(sigma0=cfg.sigma0)
    exec_first = exec_last = None; exec_count = 0
    for u in range(cfg.n_updates):
        tapes = [env.make_tape(int(s)) for s in rng.randint(0, 400000, cfg.batch)]
        trs, IS = collect(env, tapes, policy, rng, explore=True)
        stats = dict(n_probe=0, n_reject_verify=0, n_tail=0)
        cand, nf = adm['cand'](env, tapes, trs, IS, cfg, stats)
        ctx = dict(u=u)
        if adm.get('need_cnt'):
            cnt = Counter()
            for tp, tr in zip(tapes, trs):
                for t in range(env.cfg.T):
                    cnt[state_key(env, tp, t, float(tr['obs'][t, 0]), cfg, None)] += 1
            ctx['cnt'] = cnt
        mem, den_over, extra = adm['mem'](cand, nf, cfg, pcfg, env, ctx)
        den = persist_mass(mem)
        if den_over is not None:
            den = den_over
        TS, cov = teach_states_x(env, tapes, trs, mem, cfg, policy, adm['key'])
        sp = None
        if shadow is not None:
            shadow.load_state_dict(shadow_snaps[min(u, len(shadow_snaps) - 1)])
            with torch.no_grad():
                Oall = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
                sp = (torch.sigmoid(shadow.mu(shadow.body(Oall))),
                      torch.as_tensor(cov, dtype=torch.float32))
        tel = dict(steps=[])
        n_t = pain_update(policy, opt, trs, cfg, pcfg, TS, teach_w, sp, den, tel)
        if tel['steps'] and any(s['gcorr'] > 0 for s in tel['steps']):
            exec_count += 1; exec_last = u
            if exec_first is None: exec_first = u
        if base_mean is not None and u % 4 == 0:
            vI = np.array([tr['IS'] for tr in rollout_many(env, val_tapes, policy)])
            vm = float(vI.mean()); vc = float(vI[vI <= np.quantile(vI, 0.05)].mean())
            thr_u = base_curve.get(u, base_mean) if base_curve else base_mean
            teach_w = (min(cfg.teach_w, teach_w * pcfg.tw_up) if vm >= thr_u - cfg.mean_budget
                       else max(0.02, teach_w * pcfg.tw_down))
            if vm >= base_mean - cfg.mean_budget and (best_snap is None or vc > best_snap[0]):
                best_snap = (vc, {k: v.detach().clone() for k, v in policy.state_dict().items()})
        st = [e['status'] for e in mem.values()]
        auth_regs = [r for e in mem.values() if e['authorized'] for r in e['regs']]
        sum_auth = sum(e['w_auth'] for e in mem.values())
        h = dict(u=u, IS=float(IS.mean()), teach_w=teach_w, n_teach=n_t, **stats,
                 n_keys=len(mem), n_auth=st.count('auth') if not pcfg.force_empty else 0,
                 n_pending=st.count('pending'), n_demoted=st.count('demoted'),
                 auth_share_mass=float(sum_auth / den) if den > 0 else 0.0,
                 auth_events=len(auth_regs), auth_events_L=int(sum(r == 1 for r in auth_regs)),
                 tel=tel)
        h['n_cand_keys'] = len(cand)
        if TS is not None:
            cor = TS['regL'] & (TS['sgn'] < 0)
            h['taught_c'] = int(cor.sum()); h['taught_w'] = int(TS['n_states'] - int(cor.sum()))
        else:
            h['taught_c'] = 0; h['taught_w'] = 0
        h.update(extra)
        hist.append(h)
    ckpt = 'n/a'
    if base_mean is not None:
        if best_snap is not None:
            policy.load_state_dict(best_snap[1]); ckpt = 'feasible'
        else:
            ckpt = 'fallback'
    res = evaluate(env, policy, ev_tapes)
    res['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, policy)]))
    res.update(arm='pain-ppo', adm=adm_name, seed=cfg.seed, ckpt=ckpt, teach_w_end=float(teach_w), hist=hist,
               pain_cfg=pcfg.as_dict(), exec=dict(first=exec_first, last=exec_last, count=exec_count))
    return res, policy
