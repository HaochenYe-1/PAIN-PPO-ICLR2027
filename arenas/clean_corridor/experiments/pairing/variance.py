"""Paired versus independent verification in the corridor: variance of the probe-gain estimate.

The behaviour policy is the reference policy (mean action 0.5). On the worst 10% of 3,000 tapes,
every step and both probes (v +/- probe_d) are scored two ways:
  paired       replay the alternative action on the same recorded realization
  independent  mean return of the alternative on n fresh realizations from the same conditional law
               (shock not yet resolved at step t, same tail condition) minus the mean of the
               recorded return and n - 1 fresh realizations of the old action, for n = 1, 4, 16
Output keys: K1 checks that the open-loop return formula reproduces the simulator; K23 gives, per
regime, the mean and spread of both estimates, their sign agreement and var(independent) /
var(paired) (about 850 for n = 1).

Usage
  python arenas/clean_corridor/experiments/pairing/variance.py --out-dir runs/pairing
writes <out-dir>/offline_variance.json (results/pairing/offline_variance.json).
"""
import os, sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..')))
from arenas.clean_corridor import controls as pc
from arenas.clean_corridor import clean_core as cc
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, L, REGIME_NAME

ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True)
OUT = ap.parse_args().out_dir; os.makedirs(OUT, exist_ok=True)
env = CleanCorridor(CleanConfig()); cfg = cc.Cfg(seed=0)
res = {}


import torch
def RefPol():
    p = cc.Policy()
    with torch.no_grad():
        p.mu.weight.zero_(); p.mu.bias.zero_()
    return p


def own_R(tp, tr):
    xi = tp['xi'][None, :]
    return pc.returns_open_loop(env, int(tp['regime']), np.array([tp['t_shock']]), np.array([tp['h']]),
                                np.array([tp['relu_tail']]), np.array([tp['k_eff']]), np.array([tp['w_exo']]),
                                xi, tr['act'][:, 0].astype(float), tr['act'][:, 1].astype(float))[0]


tapes = [env.make_tape(7_000_000 + i) for i in range(3000)]
trs, IS = cc.collect(env, tapes, RefPol(), np.random.RandomState(0), explore=False)
d_ref = max(abs(own_R(tp, tr) - IS[i]) for i, (tp, tr) in enumerate(zip(tapes, trs)))
pol = cc.Policy(); rng = np.random.RandomState(3)
tp2 = [env.make_tape(int(s)) for s in rng.randint(0, 400000, 512)]
tr2, IS2 = cc.collect(env, tp2, pol, rng, explore=True)
d_tr = max(abs(own_R(tp, tr) - IS2[i]) for i, (tp, tr) in enumerate(zip(tp2, tr2)))
res['K1'] = dict(maxabs_ref=float(d_ref), maxabs_explore=float(d_tr), pass_=bool(d_ref < 1e-3 and d_tr < 1e-3))
print('K1 open-loop return recomputation, max|diff| reference/exploring:', d_ref, d_tr)

thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
prng = np.random.RandomState(12345)
rows = []
t0 = time.time()
for i in idx:
    tp = tapes[i]; tr = trs[i]; reg = int(tp['regime']); ts = int(tp['t_shock'])
    A0 = tr['act'][:, 0].astype(float); P = tr['act'][:, 1].astype(float)
    for t in range(env.cfg.T):
        a0 = float(A0[t])
        for dv in (+cfg.probe_d, -cfg.probe_d):
            A1 = A0.copy(); A1[t] = float(np.clip(a0 + dv, 0, 1))
            gp = own_R(tp, dict(act=np.stack([A1, P], 1))) - IS[i]
            gs = []
            for n in (1, 4, 16):
                dr, _ = pc.tail_draws(env, prng, n, reg, tp['xi'], t, A0, P, thr)
                ref, _ = pc.tail_draws(env, prng, n - 1, reg, tp['xi'], t, A0, P, thr)
                if len(dr[0]) < n or len(ref[0]) < n - 1:
                    gs.append(np.nan); continue
                Ro = np.concatenate([[IS[i]], pc._R_of(env, reg, ref, A0, P)])
                gs.append(pc._R_of(env, reg, dr, A1, P).mean() - Ro.mean())
            rows.append((reg, int(t < ts), dv, gp, *gs))
rows = np.array(rows, float)
print(f'  {len(rows)} probe records, {time.time()-t0:.0f}s')
k23 = {}
for name, m in [('all', np.ones(len(rows), bool))] + \
        [(f'{REGIME_NAME[r]}', rows[:, 0] == r) for r in range(4)] + \
        [('L_pre_shock', (rows[:, 0] == L) & (rows[:, 1] == 1))]:
    if m.sum() < 5: continue
    R = rows[m]; gp = R[:, 3]; out = dict(n=int(m.sum()), mean_pair=float(gp.mean()), sd_pair=float(gp.std(ddof=1)))
    for j, n in zip((4, 5, 6), (1, 4, 16)):
        gi = R[:, j]; ok = np.isfinite(gi)
        d = gi[ok] - gp[ok]
        out[f'n{n}'] = dict(n_ok=int(ok.sum()), mean_ind=float(gi[ok].mean()),
                            mean_diff=float(d.mean()), se_diff=float(d.std(ddof=1) / np.sqrt(ok.sum())),
                            sd_ind=float(gi[ok].std(ddof=1)),
                            var_ratio=float(gi[ok].var(ddof=1) / max(gp[ok].var(ddof=1), 1e-12)),
                            sign_agree_pair=float((np.sign(gi[ok]) == np.sign(gp[ok])).mean()),
                            pass_nf_ind=float((gi[ok] > cfg.noise_mult * env.cfg.eps_v * cfg.probe_d).mean()),
                            pass_nf_pair=float((gp[ok] > cfg.noise_mult * env.cfg.eps_v * cfg.probe_d).mean()))
    k23[name] = out
    print(name, json.dumps(out, ensure_ascii=False))
res['K23'] = k23

json.dump(res, open(os.path.join(OUT, 'offline_variance.json'), 'w'), indent=1)
