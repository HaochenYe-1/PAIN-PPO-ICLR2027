"""Synthetic-policy tests of the exact conditional gain (no stored correction involved): dynamic programming against
Monte Carlo on the SCM rollout code.
Run (repository root): python -m arenas.sepsis_scm.experiments.independent_q.test_exact_gain
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_gain as L  # noqa: E402


def z(m, se, ref):
    return (m - ref) / se if se > 0 else (0.0 if m == ref else np.inf)


def main():
    t0 = time.time()
    from arenas.sepsis_scm import protocol as RR
    env = L.SepsisSCM(lam=L.LAM)
    pA, _, _ = RR.init_dists()
    rng = np.random.default_rng(12345)
    logits = rng.normal(size=(L.N_PROJ, 8)) * 1.5
    pm = np.exp(logits - logits.max(1, keepdims=True))
    pm = (pm / pm.sum(1, keepdims=True)).astype(np.float32)
    pol = pm[L.PROJ]
    pe = L.peff(pol)
    fails = []

    # 1. sampler probabilities
    U = rng.random(400000)
    s = 37
    emp = np.bincount([L.sample_action(pol, s, u) for u in U], minlength=8) / len(U)
    zz = (emp - pe[s]) / np.sqrt(pe[s] * (1 - pe[s]) / len(U))
    print('1 sampler max|z|', np.abs(zz).max().round(2), 'sum pe', pe.sum(1).min(), pe.sum(1).max())
    if np.abs(zz).max() > 4.5 or abs(pe.sum(1) - 1).max() > 1e-6:
        fails.append('sampler')

    # 2. Q tables vs rollouts
    Q, V = L.q_tables(env, pe)
    nonterm = np.flatnonzero(~env.is_term)
    for trial in range(6):
        t, c, s, a = int(rng.integers(0, 20)), int(rng.integers(2)), int(rng.choice(nonterm)), int(rng.integers(8))
        tapes = env.make_tapes(20000, seed=[777, trial], lazy=True)
        r = np.array([env.rollout(tp, pol, force_t=t, force_a=a, c_override=c, start=(t, s))['reward'] for tp in tapes])
        zq = z(r.mean(), r.std(ddof=1) / np.sqrt(len(r)) if r.std() > 0 else 0, Q[t, c, a, s])
        print(f'2 Q t={t} c={c} s={s} a={a}: MC {r.mean():+.4f} exact {Q[t, c, a, s]:+.4f} z={zq:+.2f}')
        if abs(zq) > 4:
            fails.append(f'Q{trial}')

    # 3. first-visit law vs simulation (c from tape prior, s0 ~ pA)
    init = L.init_joint(pA)
    rho = L.first_visit_all(env, pe, init)
    n = 60000
    tapes = env.make_tapes(n, seed=[778], lazy=True)
    s0 = np.random.default_rng(779).choice(L.N_STATES, size=n, p=pA)
    cnt = np.zeros(L.N_PROJ)
    tcnt = defaultdict(lambda: np.zeros(20))
    rets = []
    for tp, s_ in zip(tapes, s0):
        tr = env.rollout(tp, pol, start=(0, int(s_)))
        rets.append(tr['reward'])
        seen = set()
        for t in range(len(tr['actions'])):
            k = int(L.PROJ[int(tr['states'][t])])
            if k in seen:
                continue
            seen.add(k)
            cnt[k] += 1
            tcnt[k][t] += 1
    p = rho.sum(axis=(0, 2, 3))
    m = p > 0
    zk = (cnt[m] - n * p[m]) / np.sqrt(n * p[m] * (1 - p[m]))
    zero_ok = bool((cnt[~m] == 0).all())
    print(f'3 visits: keys={m.sum()} share|z|>1.96={np.mean(np.abs(zk) > 1.96):.3f} max|z|={np.abs(zk).max():.2f} '
          f'unvisitable keys never visited={zero_ok}')
    if np.mean(np.abs(zk) > 1.96) > 0.12 or not zero_ok:
        fails.append('visits')
    kbig = int(np.argmax(p))
    pt = rho[:, kbig].sum(axis=(1, 2)) / p[kbig]
    et = tcnt[kbig] / tcnt[kbig].sum()
    print('3 first-visit time law, top key', kbig, 'max abs diff', np.abs(pt - et).max().round(4))
    V0 = float((init * V[0]).sum())
    r = np.array(rets)
    zv = z(r.mean(), r.std(ddof=1) / np.sqrt(n), V0)
    print(f'3 value: MC {r.mean():+.4f} exact {V0:+.4f} z={zv:+.2f}')
    if abs(zv) > 4:
        fails.append('V0')

    # 4. override contrasts: exact vs independent and paired MC
    for trial, (k, T) in enumerate([(kbig, [1, -1, -1]), (int(np.argsort(p)[-10]), [-1, 0, -1]),
                                    (int(np.argsort(p)[-20]), [-1, 1, 1])]):
        T = np.array(T)
        D = L.exact_override(Q, rho[:, k], pe, T)[0]
        it = {'kind': 'ov', 'T': T}
        Fa = L.mc_arm(env, pol, rho[:, k], it, 40000, [1, trial, 1], 'F', check_first=True)
        Na = L.mc_arm(env, pol, rho[:, k], it, 40000, [1, trial, 2], 'N', check_first=True)
        sm = L.mc_summary(Fa, Na)
        zi, zp = z(sm['ind'], sm['ind_se'], D), z(sm['pair'], sm['pair_se'], D)
        print(f"4 ov key={k} T={T.tolist()} exact {D:+.4f} ind {sm['ind']:+.4f}±{sm['ind_se']:.4f} (z={zi:+.2f}) "
              f"pair {sm['pair']:+.4f}±{sm['pair_se']:.4f} (z={zp:+.2f}) first_ok={Fa['first_ok'] and Na['first_ok']}")
        if abs(zi) > 4 or abs(zp) > 4 or not (Fa['first_ok'] and Na['first_ok']):
            fails.append(f'ov{trial}')
    # fixed action
    k, a1 = int(np.argsort(p)[-5]), 6
    D = L.exact_fixed(Q, rho[:, k], pe, a1)
    it = {'kind': 'fix', 'a1': a1}
    sm = L.mc_summary(L.mc_arm(env, pol, rho[:, k], it, 40000, [2, 0, 1], 'F'),
                      L.mc_arm(env, pol, rho[:, k], it, 40000, [2, 0, 2], 'N'))
    print(f"4 fix key={k} a1={a1} exact {D:+.4f} ind {sm['ind']:+.4f} (z={z(sm['ind'], sm['ind_se'], D):+.2f}) "
          f"pair {sm['pair']:+.4f} (z={z(sm['pair'], sm['pair_se'], D):+.2f})")
    if abs(z(sm['ind'], sm['ind_se'], D)) > 4 or abs(z(sm['pair'], sm['pair_se'], D)) > 4:
        fails.append('fix')

    # 5. identity override: exact 0, paired 0 exactly
    T0 = np.array([-1, -1, -1])
    D0 = L.exact_override(Q, rho[:, kbig], pe, T0)[0]
    Na = L.mc_arm(env, pol, rho[:, kbig], {'kind': 'ov', 'T': T0}, 5000, [3, 0, 2], 'N')
    print('5 identity exact', D0, 'paired sums', Na['sd'], Na['qd'], 'pair-same', L.exact_pair(Q, rho[:, kbig], 2, 2))
    if D0 != 0.0 or Na['sd'] != 0 or Na['qd'] != 0:
        fails.append('identity')

    # 6. lambda = 1: no action has any effect
    env1 = L.SepsisSCM(lam=1.0)
    Q1, _ = L.q_tables(env1, pe)
    rho1 = L.first_visit_all(env1, pe, init)
    mx = max(abs(L.exact_override(Q1, rho1[:, k], pe, np.array(T))[0])
             for k in np.flatnonzero(rho1.sum(axis=(0, 2, 3)) > 0)[:40] for T in ([1, -1, -1], [-1, 0, 1], [0, 1, 0]))
    Na = L.mc_arm(env1, pol, rho1[:, kbig], {'kind': 'ov', 'T': np.array([1, 1, 1])}, 5000, [4, 0, 2], 'N')
    print('6 lambda=1 max|D| exact', mx, 'paired sums', Na['sd'], Na['qd'], 'n_fire', Na['n_fire'])
    if mx > 1e-12 or Na['sd'] != 0 or Na['qd'] != 0 or Na['n_fire'] == 0:
        fails.append('lambda1')
    print('FAILS:', fails, f'({time.time() - t0:.0f}s)')
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
