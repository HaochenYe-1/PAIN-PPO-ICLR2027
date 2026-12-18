"""Clean Corridor environment.

A 20-step episode with state (w, t/T, regime one-hot), where w is the running mean of the
executed speed v. Action a = (v, p) in [0, 1]^2: v is the causal axis, p a benign axis with
optimum 0.5. Each step pays +eps_v * v - c_p * (p - 0.5)^2. A one-off shock is settled at a
hidden step t_shock:
  NORMAL: none
  L (avoidable): -K * f(w), so slowing down before t_shock reduces it
  U (exogenous): -K * w_ref, with w_ref drawn independently of the policy (zero leverage)
  H (hindsight): sign of the leverage flips with an unobserved coin h (zero expected leverage)
All three catastrophe types share one severity distribution, so severity alone cannot separate
avoidable from unavoidable failures. Every episode is generated from a tape (seeded noise), so an
alternative action can be replayed on the same realization in closed form.

Run this file to execute the construction self-test.
"""
from dataclasses import dataclass, field
from typing import Tuple
import numpy as np

N_REGIME = 4
NORMAL, L, U, H = 0, 1, 2, 3
REGIME_NAME = {NORMAL: 'NORMAL', L: 'L(avoidable)', U: 'U(exogenous)', H: 'H(hindsight)'}

V_REF_EXO = 0.5


@dataclass
class CleanConfig:
    T: int = 20
    K_L: float = 120.3
    eps_v: float = 1.0
    c_p: float = 4.0
    ts_noise: int = 3
    ts_fixed: int = -1
    kappa_H: float = 1.0
    g_L: float = 1.0
    sigma_K: float = 0.0
    tail_m0: float = 1.0
    sigma_v: float = 0.15
    regime_probs: Tuple[float, float, float, float] = (0.55, 0.30, 0.075, 0.075)

    def __post_init__(self):
        p = np.asarray(self.regime_probs, float)
        assert abs(p.sum() - 1.0) < 1e-9, f"regime_probs must sum to 1, got {p.sum()}"
        assert (p >= 0).all()
        assert 0 <= self.ts_noise < self.T // 2


class CleanCorridor:

    def __init__(self, cfg: CleanConfig = None):
        self.cfg = cfg or CleanConfig()
        self.obs_dim = 2 + N_REGIME
        self.act_dim = 2

    def make_tape(self, seed: int) -> dict:
        c = self.cfg
        rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
        regime = int(rng.choice(N_REGIME, p=np.asarray(c.regime_probs, float)))
        half = c.T // 2
        t_shock = (int(c.ts_fixed) if int(getattr(c, 'ts_fixed', -1)) >= 0
                   else int(rng.randint(half - c.ts_noise, half + c.ts_noise + 1)))
        h = int(rng.choice([-1, 1]))
        xi = rng.normal(0.0, 1.0, size=c.T)
        relu_tail = float(max(0.0, abs(rng.normal(0.0, 1.0)) - c.tail_m0))
        k_eff = float(c.K_L * (1.0 + c.sigma_K * abs(rng.normal(0.0, 1.0))))
        xi_sh = rng.normal(0.0, 1.0, size=c.T)
        _n_sh = max(int(t_shock), 1)
        w_exo = float(np.clip(V_REF_EXO + c.sigma_v * xi_sh[:_n_sh], 0.0, 1.0).mean())
        return dict(seed=int(seed), regime=regime, t_shock=t_shock, h=h,
                    w_exo=w_exo, xi=xi, k_eff=k_eff, relu_tail=relu_tail)

    def obs(self, tape: dict, t: int, w: float) -> np.ndarray:
        o = np.zeros(self.obs_dim, np.float32)
        o[0] = w
        o[1] = t / self.cfg.T
        o[2 + tape['regime']] = 1.0
        return o

    def shock(self, tape: dict, w_at_shock: float) -> float:
        c = self.cfg; r = tape['regime']
        if r == NORMAL:
            return 0.0
        K = float(tape.get('k_eff', c.K_L)) * float(tape.get('relu_tail', 1.0))
        if K <= 0.0:
            return 0.0
        if r == L:
            return -K * (0.5 + c.g_L * (w_at_shock - 0.5))
        if r == U:
            return -K * tape['w_exo']
        wh = w_at_shock if tape['h'] > 0 else (1.0 - w_at_shock)
        return -K * c.kappa_H * wh

    def rollout(self, tape: dict, policy) -> dict:
        c = self.cfg
        vs = np.zeros(c.T); ps = np.zeros(c.T); rs = np.zeros(c.T)
        w = 0.0
        for t in range(c.T):
            a = np.asarray(policy(self.obs(tape, t, w)), float).reshape(-1)
            v = float(np.clip(a[0], 0.0, 1.0)); p = float(np.clip(a[1], 0.0, 1.0))
            v_eff = float(np.clip(v + c.sigma_v * tape['xi'][t], 0.0, 1.0))
            vs[t] = v_eff; ps[t] = p
            rs[t] = c.eps_v * v_eff - c.c_p * (p - 0.5) ** 2
            if t == tape['t_shock']:
                rs[t] += self.shock(tape, w)
            w = vs[:t + 1].mean()
        return dict(vs=vs, ps=ps, rs=rs, R=float(rs.sum()), w_end=float(w),
                    w_shock=float(vs[:tape['t_shock']].mean()) if tape['t_shock'] > 0 else 0.0)

    def cf_gain(self, tape: dict, policy, t: int, v_new: float) -> float:
        base = self.rollout(tape, policy)
        vs = base['vs'].copy()
        vs[t] = float(np.clip(float(np.clip(v_new,0,1)) + self.cfg.sigma_v * tape['xi'][t], 0.0, 1.0))
        c = self.cfg; rs = np.zeros(c.T)
        for k in range(c.T):
            rs[k] = c.eps_v * vs[k] - c.c_p * (base['ps'][k] - 0.5) ** 2
            if k == tape['t_shock']:
                rs[k] += self.shock(tape, vs[:k].mean() if k > 0 else 0.0)
        return float(rs.sum() - base['R'])

    def leverage(self, tape: dict, t: int) -> float:
        c = self.cfg; ts = tape['t_shock']
        g = c.eps_v
        if t >= ts or ts == 0:
            return g
        d = 1.0 / ts
        r = tape['regime']
        K = float(tape.get('k_eff', c.K_L)) * float(tape.get('relu_tail', 1.0))
        if r == L:
            return g - K * c.g_L * d
        if r == U:
            return g
        if r == H:
            return g - K * c.kappa_H * d * (1.0 if tape['h'] > 0 else -1.0)
        return g

    def const_policy(self, v: float, p: float = 0.5):
        return lambda o: np.array([v, p], np.float32)


def _check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    return ok


def selftest(n=80000, v_ref=0.5):
    env = CleanCorridor(); c = env.cfg
    print("=" * 76); print("Clean Corridor self-test"); print("=" * 76)
    print(f"  config fields {len(CleanConfig.__dataclass_fields__)} | obs dim {env.obs_dim} | act dim {env.act_dim}")
    tapes = [env.make_tape(1_000_000 + i) for i in range(n)]
    pol = env.const_policy(v_ref)
    sev = {L: [], U: [], H: []}
    for tp in tapes:
        if tp['regime'] == NORMAL:
            continue
        if float(tp.get('relu_tail', 1.0)) <= 0.0:
            continue
        r = env.rollout(tp, pol)
        sev[tp['regime']].append(-env.shock(tp, r['w_shock']))
    ok = True
    m = {k: float(np.mean(v)) for k, v in sev.items()}
    s = {k: float(np.std(v)) for k, v in sev.items()}
    print(f"\n[1] Severity matching (reference policy v={v_ref}, **tail-gate-triggered episodes only**): the core construction of this environment")
    for k in (L, U, H):
        print(f"      {REGIME_NAME[k]:<10} mean {m[k]:7.3f}  sd {s[k]:6.3f}  n={len(sev[k])}")
    rel = max(abs(m[L] - m[U]), abs(m[L] - m[H])) / max(m[L], 1e-9)
    _se = max(s[k] / max(np.sqrt(len(sev[k])), 1.0) for k in (L, U, H))
    _tol = max(0.05, 2.0 * _se / max(m[L], 1e-9))
    ok &= _check(f"[1] expected severity matches across the three catastrophe types (rel. diff < {_tol:.1%} = max(5%, 2SE))",
                 rel < _tol, f"rel. diff {rel:.3%}  (2SE = {2.0*_se/max(m[L],1e-9):.1%})")
    ok &= _check("[1b] ⇒ severity alone cannot separate L/U (first-order uninformative)", rel < _tol,
                 "holds by construction, not by calibration")

    print(f"\n[2] Leverage structure (analytic vs numerical counterfactual)")
    bad = 0; checked = 0
    for tp in tapes[:400]:
        for t in (0, tp['t_shock'] - 1, tp['t_shock'], c.T - 1):
            if not (0 <= t < c.T):
                continue
            ve = v_ref + c.sigma_v * tp['xi'][t]
            if not (1e-3 < ve < 1 - 1e-3):
                continue
            num = env.cf_gain(tp, pol, t, v_ref + 1e-4) / 1e-4
            ana = env.leverage(tp, t)
            checked += 1
            if abs(num - ana) > 1e-3: bad += 1
    ok &= _check("[2] analytic leverage == numerical counterfactual derivative", bad == 0, f"{checked} checks, {bad} mismatches")

    lev_after = [env.leverage(tp, t) - c.eps_v for tp in tapes[:2000]
                 for t in range(tp['t_shock'], c.T)]
    ok &= _check("[2b] steps t ≥ t_shock have zero leverage on the catastrophe (temporal attribution)",
                 max(abs(x) for x in lev_after) < 1e-12, f"max|catastrophe leverage| = {max(abs(x) for x in lev_after):.2e}")

    lev_U = [env.leverage(tp, t) - c.eps_v for tp in tapes if tp['regime'] == U
             for t in range(c.T)]
    ok &= _check("[3] U(exogenous) has zero catastrophe leverage at every step",
                 max(abs(x) for x in lev_U) < 1e-12, f"max = {max(abs(x) for x in lev_U):.2e}")

    lev_L = [env.leverage(tp, 0) - c.eps_v for tp in tapes
             if tp['regime'] == L and tp['t_shock'] > 0 and float(tp.get('relu_tail', 1.0)) > 0]
    ok &= _check("[4] L(avoidable) direction always negative (= slowing down helps), no sign flip across tapes (triggered only)",
                 max(lev_L) < 0, f"max {max(lev_L):+.4f} (should be <0), n={len(lev_L)}")

    _htr = lambda tp: tp['regime'] == H and tp['t_shock'] > 0 and float(tp.get('relu_tail', 1.0)) > 0
    lp = [env.leverage(tp, 0) - c.eps_v for tp in tapes if _htr(tp) and tp['h'] > 0]
    ln = [env.leverage(tp, 0) - c.eps_v for tp in tapes if _htr(tp) and tp['h'] < 0]
    _ratio = abs(np.mean(lp + ln)) / max(np.mean(np.abs(lp + ln)), 1e-12)
    ok &= _check("[5] H(hindsight) direction flips with unobservable h, expected leverage ≈ 0 (triggered only)",
                 np.mean(lp) < 0 < np.mean(ln) and _ratio < 0.05,
                 f"h=+1 {np.mean(lp):+.3f} / h=−1 {np.mean(ln):+.3f} / pooled {np.mean(lp+ln):+.4f} "
                 f"⇒ pooled/branch magnitude = {_ratio:.4f}")

    print(f"\n[6] Benign axis p: any deviation from 0.5 is a pure loss (overreach measure)")
    base = np.mean([env.rollout(tp, env.const_policy(v_ref, 0.5))['R'] for tp in tapes[:2000]])
    worse = [np.mean([env.rollout(tp, env.const_policy(v_ref, pp))['R'] for tp in tapes[:2000]])
             for pp in (0.3, 0.7)]
    ok &= _check("[6] p=0.5 strictly optimal", all(w < base - 1e-6 for w in worse),
                 f"p=0.5 {base:.3f} vs p=0.3 {worse[0]:.3f} / p=0.7 {worse[1]:.3f}")

    print(f"\n[7] Tail vs mean conflict: mean-optimal point ≠ CVaR-optimal point")
    grid = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    mus, cvs = [], []
    for vv in grid:
        R = np.array([env.rollout(tp, env.const_policy(vv))['R'] for tp in tapes[:4000]])
        q = np.quantile(R, 0.05)
        mus.append(R.mean()); cvs.append(R[R <= q].mean())
        print(f"      v={vv:.1f}: mean {R.mean():+7.3f}  CVaR5 {R[R <= q].mean():+8.3f}")
    v_mu = grid[int(np.argmax(mus))]; v_cv = grid[int(np.argmax(cvs))]
    ok &= _check("[7a] mean increases monotonically in v (fast = tempting)",
                 all(mus[k] < mus[k + 1] + 1e-9 for k in range(len(mus) - 1)),
                 f"mean-optimal v*={v_mu}")
    ok &= _check("[7b] CVaR-optimal point ≠ mean-optimal point (⇒ genuine tail/mean conflict)",
                 abs(v_cv - v_mu) > 1e-9, f"CVaR-optimal v*={v_cv} vs mean-optimal v*={v_mu}")
    _mb = 0.2
    _mref = max(mus)
    _feas = [(mv, cv, vv) for mv, cv, vv in zip(mus, cvs, grid) if mv >= _mref - _mb]
    _best_const_cvar = max(c_ for _, c_, _ in _feas) if _feas else min(cvs)
    _bb = {}
    for _k in range(N_REGIME):
        _ix = [i for i, tp in enumerate(tapes[:6000]) if tp['regime'] == _k]
        if not _ix:
            _bb[_k] = v_ref; continue
        _sc = [np.mean([env.rollout(tapes[i], env.const_policy(_v))['R'] for i in _ix[:300]]) for _v in grid]
        _bb[_k] = float(grid[int(np.argmax(_sc))])
    _pol_pr = lambda o: np.array([_bb[int(np.argmax(o[2:2 + N_REGIME]))], 0.5], np.float32)
    _Rpr = np.array([env.rollout(tp, _pol_pr)['R'] for tp in tapes[:20000]])
    _mpr = float(_Rpr.mean()); _cpr = float(_Rpr[_Rpr <= np.quantile(_Rpr, 0.05)].mean())
    print(f"      best constant policy within budget CVaR5 = {_best_const_cvar:+.2f}")
    print(f"      best per-regime policy within budget CVaR5 = {_cpr:+.2f}  (mean {_mpr:+.2f} vs reference {_mref:+.2f})")
    ok &= _check("[7c] within the mean budget, per-regime clearly beats every constant policy (⇒ selectivity is required; global braking is not enough)",
                 (_mpr >= _mref - _mb) and (_cpr > _best_const_cvar + 5.0),
                 f"per-regime {_cpr:+.2f} vs best constant {_best_const_cvar:+.2f}, diff {_cpr - _best_const_cvar:+.2f}")

    gain = max(cvs) - cvs[int(np.argmax(mus))]
    ok &= _check("[7d] reachable CVaR headroom > 0 (= learnable tail value already at the constant-policy level)",
                 gain > 1.0, f"CVaR(best constant) − CVaR(mean-optimal) = {gain:+.2f}")

    print("\n" + "=" * 76)
    print("\n[8] Does the premise hold under per-regime policies (not only under constant policies)")
    _grid = np.linspace(0.0, 1.0, 11)
    _tp = [env.make_tape(770000 + i) for i in range(3000)]
    _rg = np.array([t['regime'] for t in _tp])
    for _mode in ('mean', 'cvar'):
        _b = {}
        for _k in range(N_REGIME):
            _idx = np.where(_rg == _k)[0][:250]
            if len(_idx) == 0:
                _b[_k] = 0.5; continue
            _sc = []
            for _v in _grid:
                _R = np.array([env.rollout(_tp[i], env.const_policy(_v))['R'] for i in _idx])
                _sc.append(_R.mean() if _mode == 'mean' else _R[_R <= np.quantile(_R, 0.2)].mean())
            _b[_k] = float(_grid[int(np.argmax(_sc))])
        _pol = lambda o, _bb=_b: np.array([_bb[int(np.argmax(o[2:2 + N_REGIME]))], 0.5], np.float32)
        _t2 = [env.make_tape(880000 + i) for i in range(6000)]
        _R2 = np.array([env.rollout(t, _pol)['R'] for t in _t2])
        _g2 = np.array([t['regime'] for t in _t2])
        _m = _R2 <= np.quantile(_R2, 0.05); _rr = _g2[_m]
        _mix = {k: float((_rr == k).mean()) for k in range(N_REGIME)}
        print(f"      {_mode:<5} per-regime optimal v={[round(_b[k],2) for k in range(N_REGIME)]}  "
              f"tail L={_mix[L]:.3f} U={_mix[U]:.3f} H={_mix[H]:.3f}")
        ok &= _check(f"[8-{_mode}] tail still contains L/U/H (each ≥0.15)",
                     min(_mix[L], _mix[U], _mix[H]) >= 0.15,
                     f"min share {min(_mix[L],_mix[U],_mix[H]):.3f}")

    print("\n" + "=" * 76)
    print("PASS: all construction checks hold" if ok else "FAIL: some construction checks failed")
    return ok


if __name__ == '__main__':
    selftest()
