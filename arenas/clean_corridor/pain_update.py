"""PAIN-PPO in the Clean Corridor: the final algorithm.

One training update does the following.
  1. Tail screening: keep the episodes whose return is in the worst q_tail of the batch.
  2. Same-tape verification: at every step of a tail episode, replay the probes v +/- probe_d on
     the same recorded realization (closed form) and keep the best probe whose gain exceeds the
     tolerance noise_mult * eps_v * probe_d.
  3. Cross-tape memory: group verified records by state key. An entry is authorized when it has
     records from at least n_min distinct tapes and its directions agree (|mean sign| >= dir_agree).
     Its weight is P = Pbar * (1 - exp(-n / n_scale)), with Pbar the mean per-tape strength
     1 - exp(-(g - tolerance) / s_P).
  4. Pain loss: a one-sided hinge that asks the policy mean to move at least eta * |d| towards the
     authorized correction d at every visited state of an authorized entry, aggregated per entry
     and weighted by P.
  5. Capped correction: the Pain gradient g_P (actor parameters only) is added to the PPO gradient
     with norm w_t * min(alpha_P * ||g_P||, rho_P * ||g_A||), where g_A is the PPO actor gradient
     and w_t the mean-budget throttle.
  6. Shadow anchor: states without authorized evidence are pulled towards the plain-PPO policy of
     the same seed (weight spill_w, outside the cap). Gradients are clipped to global norm 1.0.
  7. Every 4 updates the policy is checked on 300 validation tapes: the throttle w_t is multiplied
     by tw_up when the validation mean is within the budget of the backbone curve and by tw_down
     otherwise (floor 0.02), and the best feasible snapshot (highest validation CVaR5 among
     snapshots whose mean is within budget) is kept for the final evaluation.
"""
import os, sys, math
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
from arenas.clean_corridor.clean_core import Cfg, Policy, collect, rollout_many, evaluate, state_key
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, L as REG_L

EPS_NUM = 1e-8


class PainCfg:
    """Constants of the Pain channel. Defaults are the final configuration."""

    def __init__(self, **kw):
        self.n_min = 2            # distinct tapes needed before an entry can be authorized
        self.n_scale = 2.0        # support weight 1 - exp(-n / n_scale)
        self.eta = 0.5            # hinge margin as a fraction of the verified correction
        self.alpha_P = 1000.0     # gain on the Pain gradient before the cap
        self.rho_P = 0.25         # cap relative to the PPO actor-gradient norm
        self.force_empty = False  # known-answer check: authorize nothing (must equal snapshot selection)
        self.sat_one = False      # sensitivity: support weight fixed to 1 (gates unchanged)
        self.tw_up = 1.15         # throttle multiplier when the validation mean is within budget
        self.tw_down = 0.6        # throttle multiplier otherwise
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)

    def as_dict(self):
        return dict(self.__dict__)


def candidates(env, tapes, trs, IS, cfg, stats):
    """Tail screening and same-tape probe replay. Returns {state key: [(dv, gain, tape seed, regime)]}."""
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
            cand.setdefault(state_key(env, tp, t, w, cfg), []).append(
                (best[0], best[1], int(tp['seed']), int(tp['regime'])))
    return cand, nf


def build_memory(cand, nf, cfg, pcfg, env):
    """Cross-tape gate and entry weights."""
    s_P = env.cfg.eps_v * cfg.probe_d
    mem = {}
    for k, rows in cand.items():
        per_tape = {}
        for dv, g, sd, rg in rows:
            H = max(0.0, g - nf)
            per_tape.setdefault(sd, []).append(1.0 - math.exp(-H / s_P))
        n = len(per_tape)
        Pbar = float(np.mean([np.mean(v) for v in per_tape.values()]))
        sat = 1.0 if pcfg.sat_one else 1.0 - math.exp(-n / pcfg.n_scale)
        P = Pbar * sat
        sg = np.array([np.sign(r[0]) for r in rows])
        dir_ok = abs(sg.mean()) >= cfg.dir_agree
        wts = np.array([r[1] for r in rows]); dvs = np.array([r[0] for r in rows])
        dv = float((wts * dvs).sum() / max(wts.sum(), 1e-9))
        if n < pcfg.n_min:
            status = 'pending'
        elif not dir_ok:
            status = 'demoted'
        else:
            status = 'auth'
        auth = (status == 'auth') and not pcfg.force_empty
        mem[k] = dict(n=n, Pbar=Pbar, P=P, sat=sat, w_persist=P, w_auth=(P if auth else 0.0),
                      dv=dv, authorized=auth, status=status, regs=[r[3] for r in rows])
    return mem


def persist_mass(mem):
    """Total entry weight; normalizes the Pain loss."""
    den = sum(e['w_persist'] for e in mem.values()) + EPS_NUM
    return float(den - EPS_NUM)


def teach_states(env, tapes, trs, mem, cfg, policy):
    """Visited states of authorized entries in the current batch, with their targets."""
    keys = [k for k, e in mem.items() if e['authorized'] and abs(e['dv']) > 1e-9]
    if not keys:
        return None, np.zeros(len(tapes) * env.cfg.T, np.float32)
    kidx = {k: j for j, k in enumerate(keys)}
    O, J, cov = [], [], np.zeros(len(tapes) * env.cfg.T, np.float32)
    LV = []
    for _i, (tp, tr) in enumerate(zip(tapes, trs)):
        for t in range(env.cfg.T):
            k = state_key(env, tp, t, float(tr['obs'][t, 0]), cfg)
            j = kidx.get(k)
            if j is None: continue
            cov[_i * env.cfg.T + t] = 1.0
            O.append(tr['obs'][t]); J.append(j)
            LV.append(int(tp['regime']) == REG_L and t < int(tp['t_shock']))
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
    TS['kreg'] = torch.as_tensor(np.array([k[0] for k in keys], np.int64))
    TS['kn'] = torch.as_tensor(np.array([mem[k]['n'] for k in keys], np.int64))
    TS['lev'] = torch.as_tensor(np.array(LV, bool))[keep]
    if TS['n_states'] == 0:
        return None, cov
    return TS, cov


def _flat(gs, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])


def pain_terms(policy, TS, pcfg, den_persist):
    """One-sided hinge per state, mean of squares per entry, weighted by the entry weight."""
    z = torch.sigmoid(policy.mu(policy.body(TS['O'])))[:, 0]
    m = pcfg.eta * TS['absd']
    psi = m - (z - TS['mu0']) * TS['sgn']
    hinge = torch.clamp(psi, min=0.0)
    ne = TS['n_entries']
    cnt = torch.zeros(ne).index_add_(0, TS['J'], torch.ones_like(hinge))
    sq_mean = torch.zeros(ne).index_add_(0, TS['J'], hinge ** 2) / cnt.clamp_min(1.0)
    L_P = (TS['w_auth'] * sq_mean).sum() / (den_persist + EPS_NUM)
    return z, psi, hinge, m, cnt, L_P


def force_tel(TS, hinge, cnt, den_persist):
    """Telemetry: where the Pain force lands (regime L, leverage steps, thin entries)."""
    with torch.no_grad():
        h = hinge.detach().abs()
        wst = TS['w_auth'][TS['J']] / cnt[TS['J']].clamp_min(1.0) / (den_persist + EPS_NUM)
        om = wst * h; tot = float(om.sum())
        regS = TS['kreg'][TS['J']]; nS = TS['kn'][TS['J']]; lev = TS['lev']
        sh = (lambda msk: float(om[msk].sum()) / tot if tot > 0 else float('nan'))
        present = cnt > 0
        return dict(force_L_share=sh(regS == REG_L), force_lev_share=sh(lev), force_n_le3_share=sh(nS <= 3),
                    state_lev_share=float(lev.float().mean()), state_L_share=float((regS == REG_L).float().mean()),
                    n_entries_present=int(present.sum()), entries_n_le3=int(((TS['kn'] <= 3) & present).sum()),
                    entries_L=int(((TS['kreg'] == REG_L) & present).sum()),
                    states_per_entry_median=float(cnt[present].median()) if bool(present.any()) else float('nan'))


def pain_update(policy, opt, trs, cfg, pcfg, TS, teach_w, spill, den_persist, tel):
    """PPO epochs with the capped Pain correction added to the actor gradient."""
    O = torch.as_tensor(np.concatenate([tr['obs'] for tr in trs]), dtype=torch.float32)
    A = torch.as_tensor(np.concatenate([tr['act'] for tr in trs]), dtype=torch.float32)
    R = np.concatenate([np.full(len(tr['rew']), tr['IS'], np.float32) for tr in trs])
    Rt = torch.as_tensor(R, dtype=torch.float32)
    with torch.no_grad():
        oldlp = policy.dist(O).log_prob(A).sum(-1)
        base = policy.v(O).squeeze(-1)
    adv = Rt - base
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    params = list(policy.parameters())
    names = [n for n, _ in policy.named_parameters()]
    actor = [not n.startswith('v.') for n in names]
    for ep in range(cfg.epochs):
        d = policy.dist(O); lp = d.log_prob(A).sum(-1)
        ratio = (lp - oldlp).exp()
        loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        loss = loss - cfg.ent * d.entropy().sum(-1).mean()
        loss = loss + ((policy.v(O).squeeze(-1) - Rt) ** 2).mean() * 0.5
        L_A = loss
        if spill is not None and cfg.spill_w > 0.0:
            mu_sh, cov = spill
            mu_all = torch.sigmoid(policy.mu(policy.body(O)))
            loss = loss + cfg.spill_w * (((1.0 - cov).unsqueeze(1) * (mu_all - mu_sh) ** 2).mean())
        if TS is None:
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
            continue
        z, psi, hinge, m, cnt, L_P = pain_terms(policy, TS, pcfg, den_persist)
        if ep == 0:
            tel.update(force_tel(TS, hinge, cnt, den_persist))
        g_tot = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        g_A = torch.autograd.grad(L_A, params, retain_graph=True, allow_unused=True)
        g_P = torch.autograd.grad(L_P, params, allow_unused=True)
        fA = _flat([g for g, a in zip(g_A, actor) if a], [p for p, a in zip(params, actor) if a])
        fP = _flat([g for g, a in zip(g_P, actor) if a], [p for p, a in zip(params, actor) if a])
        nA = float(fA.norm()); nP = float(fP.norm())
        dot = float(torch.dot(fA, fP))
        cos = dot / (nA * nP + 1e-12) if (nA > 0 and nP > 0) else 0.0
        raw = pcfg.alpha_P * nP
        cap = pcfg.rho_P * nA
        scale = min(1.0, cap / raw) if raw > 0 else 0.0
        bind = raw > cap
        gc = (pcfg.alpha_P * scale) * fP
        gc = teach_w * gc
        opt.zero_grad(); i0 = 0
        for p, g, a in zip(params, g_tot, actor):
            gg = g if g is not None else torch.zeros_like(p)
            if a:
                nn_ = p.numel()
                gg = gg + gc[i0:i0 + nn_].view_as(p)
                i0 += nn_
            p.grad = gg.clone()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        tel['steps'].append(dict(gA=nA, gP=nP, raw=raw, cap=cap, bind=bool(bind), gcorr=float(gc.norm()),
                                 share=float(gc.norm()) / (nA + 1e-12), cos=cos,
                                 viol_frac=float((psi > 0).float().mean()), L_P=float(L_P.detach())))
    if TS is not None:
        with torch.no_grad():
            z = torch.sigmoid(policy.mu(policy.body(TS['O'])))[:, 0]
            moved = (z - TS['mu0']) * TS['sgn']
            tel['moved_mean'] = float(moved.mean())
            tel['moved_frac_of_eta'] = float((moved / (pcfg.eta * TS['absd'])).mean())
            tel['satisfied_end'] = float((moved >= pcfg.eta * TS['absd']).float().mean())
            fr = moved / (pcfg.eta * TS['absd'])
            lev = TS['lev']; isL = TS['kreg'][TS['J']] == REG_L
            tel['moved_frac_lev'] = float(fr[lev].mean()) if bool(lev.any()) else float('nan')
            tel['moved_frac_nolev'] = float(fr[~lev].mean()) if bool((~lev).any()) else float('nan')
            tel['moved_frac_L'] = float(fr[isL].mean()) if bool(isL.any()) else float('nan')
    return 0 if TS is None else TS['n_states']


def run_pain(cfg, pcfg, base_mean=None, shadow_snaps=None, base_curve=None, env_cfg=None, verbose=False):
    """Train one PAIN-PPO policy and evaluate it.

    base_mean / base_curve: validation mean of the plain-PPO backbone of the same seed (final value and
    per-update curve), used by the mean budget. shadow_snaps: per-update backbone weights for the anchor.
    """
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
        cand, nf = candidates(env, tapes, trs, IS, cfg, stats)
        mem = build_memory(cand, nf, cfg, pcfg, env)
        den = persist_mass(mem)
        TS, cov = teach_states(env, tapes, trs, mem, cfg, policy)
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
        hist.append(dict(u=u, IS=float(IS.mean()), teach_w=teach_w, n_teach=n_t, **stats,
                         n_keys=len(mem), n_auth=st.count('auth') if not pcfg.force_empty else 0,
                         n_pending=st.count('pending'), n_demoted=st.count('demoted'),
                         auth_share_mass=float(sum_auth / den) if den > 0 else 0.0,
                         auth_events=len(auth_regs), auth_events_L=int(sum(r == 1 for r in auth_regs)),
                         tel=tel))
        if verbose and (u % 10 == 0 or u == cfg.n_updates - 1):
            s0 = tel['steps'][0] if tel['steps'] else {}
            print(f"  u={u:3d} IS={IS.mean():+7.2f} keys={len(mem)} auth={hist[-1]['n_auth']} "
                  f"states={n_t} share={s0.get('share', 0):.4f} bind={s0.get('bind')} "
                  f"cos={s0.get('cos', 0):+.3f} teach_w={teach_w:.2f}", flush=True)
    ckpt = 'n/a'
    if base_mean is not None:
        if best_snap is not None:
            policy.load_state_dict(best_snap[1]); ckpt = 'feasible'
        else:
            ckpt = 'fallback'
    res = evaluate(env, policy, ev_tapes)
    res['val_mean'] = float(np.mean([tr['IS'] for tr in rollout_many(env, val_tapes, policy)]))
    res.update(arm='pain-ppo', seed=cfg.seed, ckpt=ckpt, teach_w_end=float(teach_w), hist=hist,
               pain_cfg=pcfg.as_dict(), exec=dict(first=exec_first, last=exec_last, count=exec_count))
    return res, policy
