"""Tolerance sweep in the corridor: how the probe tolerance interacts with counterfactual noise.

For noise sigma in SIGMAS (units of eps_v * probe_d) and tolerance multiplier noise_mult in NMS_MAIN
and NMS_NEG, or a self-calibrated multiplier (RULES: the noise SD is estimated from M_CAL pairs of
repeated probes, sigma_hat, then noise_mult = max(1.5, c * sigma_hat / u), 1.5 + c * sigma_hat / u or
c * sigma_hat / u), the fixed-policy evidence pool of gate_sweep.py is gated for every (n_min,
direction agreement) cell. Each cell stores regime counts (grid) and analytic right/wrong labels
and expected gains of the admitted records (vgrid, from expected_gain.py).

Stages
  check     copied code reproduces clean_core.harvest at two tolerances and noise levels
            -> <out-dir>/tolerance_check.json
  sweep     -> <out-dir>/tolerance_raw.json (results/gate_sweep/tolerance_raw.json)
  calseeds  the sweep draws the calibration noise from seed + 88888 at every harvest, so every pool
            sees the same draws. This stage repeats the self-calibrated rules on the 20,000-tape pool
            with CAL_SEEDS other calibration seeds (seed + 88888 + 1000 * j), gated at n_min 3 and
            direction agreement 0.7
            -> <out-dir>/tolerance_calseeds.json (results/gate_sweep/tolerance_calseeds.json)

Usage
  python arenas/clean_corridor/experiments/gate_sweep/tolerance.py all --out-dir runs/gate_sweep
"""
import os, sys, json, time, argparse
from collections import Counter
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')))
import numpy as np
from arenas.clean_corridor.experiments.gate_sweep import gate_sweep as E
from arenas.clean_corridor.experiments.gate_sweep import expected_gain as V
import arenas.clean_corridor.clean_core as cc
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig

SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 5.0]
NMS_MAIN = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
NMS_NEG = [12.0, 20.0, 50.0]
RULES = [(r, c) for r in ('max', 'add', 'pure') for c in (2.0, 3.0)]
M_CAL = 256
FIELDS = ['keys', 'ev', 'N', 'L', 'U', 'H', 'L_timed', 'L_late_or_speed', 'U_slow', 'U_speed', 'H_slow', 'H_speed', 'N_slow', 'N_speed']


def cfg_for(sigma, nm):
    cfg = E.make_cfg(probe_d=0.2, cf_noise=sigma); cfg.noise_mult = float(nm); return cfg


def sigma_hat(env, tapes, trs, IS, cfg, M=M_CAL, seed_offset=88888):
    u = env.cfg.eps_v * cfg.probe_d; sd = float(cfg.cf_noise) * u
    rng = np.random.RandomState(cfg.seed + seed_offset)
    thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    d2 = []
    for i in idx:
        tp = tapes[i]; tr = trs[i]; ts = int(tp['t_shock'])
        w_old = float(tr['vs'][:ts].mean()) if ts > 0 else 0.0
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); xi_t = float(tp['xi'][t]); ve_old = float(tr['vs'][t])
            for dv in (+cfg.probe_d, -cfg.probe_d):
                a_new = float(np.clip(a0 + dv, 0.0, 1.0))
                if abs(a_new - a0) < 1e-6: continue
                ve_new = float(np.clip(a_new + env.cfg.sigma_v * xi_t, 0.0, 1.0))
                if t < ts and ts > 0:
                    g_dis = env.shock(tp, w_old + (ve_new - ve_old) / ts) - env.shock(tp, w_old)
                else:
                    g_dis = 0.0
                g = env.cfg.eps_v * (ve_new - ve_old) + g_dis
                r1 = g + sd * rng.randn(); r2 = g + sd * rng.randn()
                d2.append((r1 - r2) ** 2)
                if len(d2) >= M:
                    return float(np.sqrt(np.mean(d2) / 2.0)), len(d2)
    return float(np.sqrt(np.mean(d2) / 2.0)) if d2 else 0.0, len(d2)


def nm_from_rule(rule, c, s_hat, u):
    if rule == 'max': return max(1.5, c * s_hat / u)
    if rule == 'add': return 1.5 + c * s_hat / u
    if rule == 'pure': return c * s_hat / u
    raise ValueError(rule)


_W = {}
def _init():
    env = CleanCorridor(CleanConfig())
    _W['env'] = env; _W['20k'] = E.data_20k(env); _W['b256'] = E.data_batch(env)


def _ser(c): return {'|'.join(map(str, kk)): v for kk, v in c.items()}


def run_job(job):
    scale, sigma, kind, param = job; env = _W['env']; t0 = time.time()
    u = env.cfg.eps_v * 0.2
    grid = {(k, d): dict.fromkeys(FIELDS, 0) for k in E.KMINS for d in E.DIRS}
    vgrid = {(k, d): Counter() for k in E.KMINS for d in E.DIRS}
    nms, shats, npairs = [], [], []; gate_check_bad = 0
    for bi, (tapes, trs, IS) in enumerate(_W[scale]):
        if kind == 'nm':
            nm = float(param)
        else:
            rule, c = param
            sh, npair = sigma_hat(env, tapes, trs, IS, E.make_cfg(probe_d=0.2, cf_noise=sigma))
            nm = nm_from_rule(rule, c, sh, u); shats.append(sh); npairs.append(npair)
        nms.append(nm)
        cfg = cfg_for(sigma, nm)
        cand, _ = E.candidates(env, tapes, trs, IS, cfg, tail_cond=True)
        sm = E.summarize_pool(cand); smv = V.summarize_values(cand)
        for (k, d) in grid:
            cnt = E.score_pool(sm, k, d)
            for f in FIELDS: grid[(k, d)][f] += cnt[f]
            for kk, s in smv.items():
                if s['n_seeds'] < k: continue
                if d > 0.0 and abs(s['sgmean']) < d: continue
                vgrid[(k, d)].update(s['cnt'])
        if scale == '20k' or bi < 3:
            ls = E.gate(cand, 3, 0.7); sc = E.score_pool(sm, 3, 0.7)
            if sc['keys'] != len(ls) or sc['ev'] != sum(len(l['regs']) for l in ls.values()): gate_check_bad += 1
    out = dict(scale=scale, sigma=sigma, kind=kind, param=list(param) if kind == 'cal' else float(param),
               nm_used=nms, sigma_hat=shats, n_pairs=npairs, gate_check_bad=gate_check_bad, secs=time.time() - t0,
               grid={f'{k}|{d}': v for (k, d), v in grid.items()},
               vgrid={f'{k}|{d}': _ser(c) for (k, d), c in vgrid.items()})
    return out


def jobs_all():
    J = []
    for sc in ('20k', 'b256'):
        for s in SIGMAS:
            for nm in NMS_MAIN + NMS_NEG: J.append((sc, s, 'nm', nm))
            for rc in RULES: J.append((sc, s, 'cal', rc))
    return J


def sweep(out_dir, nproc=4):
    import multiprocessing as mp
    t0 = time.time(); J = jobs_all(); res = []
    with mp.get_context('fork').Pool(nproc, initializer=_init) as pool:
        for r in pool.imap_unordered(run_job, J):
            res.append(r)
            print(f"[{len(res)}/{len(J)}] {r['scale']} s{r['sigma']} {r['kind']} {r['param']} {r['secs']:.0f}s", flush=True)
    res.sort(key=lambda r: (r['scale'], r['sigma'], r['kind'], str(r['param'])))
    json.dump(dict(pools=res, sigmas=SIGMAS, nms_main=NMS_MAIN, nms_neg=NMS_NEG, rules=RULES, M_cal=M_CAL,
                   kmins=E.KMINS, dirs=E.DIRS, nproc=nproc, secs=time.time() - t0),
              open(os.path.join(out_dir, 'tolerance_raw.json'), 'w'), indent=0)
    print(f'[SWEEP] done {time.time()-t0:.0f}s', flush=True)


CAL_SIGMAS = [0.5, 1.0, 1.5, 2.0, 5.0]
CAL_SEEDS = list(range(1, 21))
CAL_RULES = [('max', 2.0), ('max', 3.0), ('add', 2.0), ('add', 3.0)]


def calseeds(out_dir):
    env = CleanCorridor(CleanConfig()); t0 = time.time(); u = env.cfg.eps_v * 0.2
    (tapes, trs, IS), = E.data_20k(env)
    rows = []
    for sigma in CAL_SIGMAS:
        cfg0 = E.make_cfg(probe_d=0.2, cf_noise=sigma)
        for j in CAL_SEEDS:
            sh, npair = sigma_hat(env, tapes, trs, IS, cfg0, seed_offset=88888 + 1000 * j)
            for rule, c in CAL_RULES:
                nm = nm_from_rule(rule, c, sh, u)
                cand, _ = E.candidates(env, tapes, trs, IS, cfg_for(sigma, nm), tail_cond=True)
                cnt = E.score_pool(E.summarize_pool(cand), 3, 0.7)
                rows.append(dict(sigma=sigma, seed_j=j, rule=rule, c=c, sigma_hat=sh, n_pairs=npair, nm_used=nm,
                                 cell={f: cnt[f] for f in FIELDS}))
        print(f'[calseeds] sigma={sigma} done ({time.time()-t0:.0f}s)', flush=True)
    json.dump(dict(rows=rows, sigmas=CAL_SIGMAS, seeds=CAL_SEEDS, seed_offset='88888 + 1000 * j', rules=CAL_RULES,
                   gate=[3, 0.7], M_cal=M_CAL, secs=time.time() - t0),
              open(os.path.join(out_dir, 'tolerance_calseeds.json'), 'w'), indent=0)
    print(f'[calseeds] done {time.time()-t0:.0f}s', flush=True)


def ka(out_dir):
    env = CleanCorridor(CleanConfig()); t0 = time.time()
    d20 = E.data_20k(env); db = E.data_batch(env)[:5]
    out = []; ok = True
    for scale, data in (('20k', d20), ('b256', db)):
        for nm in (3.0, 6.0):
            for s in (0.0, 1.5):
                for arm in ('full', 'no-cross'):
                    cfg = cfg_for(s, nm); A = cc.ARMS[arm]; allok = True; msgs = []
                    for (tapes, trs, IS) in data:
                        st = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0, n_lessons=0, n_tail=0)
                        fz = cc.harvest(env, tapes, trs, IS, E.ConstHalf(), cfg, A, st)
                        cand, _ = E.candidates(env, tapes, trs, IS, cfg, tail_cond=A['tail_cond'])
                        km = cfg.k_min if A['cross_tape'] else 1; da = cfg.dir_agree if A['cross_tape'] else 0.0
                        same, msg = E.same_lessons(fz, E.gate(cand, km, da)); allok &= same; msgs.append(msg)
                    ok &= allok
                    out.append(dict(scale=scale, noise_mult=nm, sigma=s, arm=arm, identical=bool(allok), msg=msgs[:2]))
                    print(f'[check {scale}] nm={nm} sigma={s} {arm} -> {"IDENTICAL" if allok else "DIFFERENT"} {msgs[:2]}', flush=True)
    json.dump(dict(checks=out, all_ok=bool(ok), secs=time.time() - t0), open(os.path.join(out_dir, 'tolerance_check.json'), 'w'), indent=1)
    print(f'[check] all_ok={ok} ({time.time()-t0:.0f}s)', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['check', 'sweep', 'calseeds', 'all'])
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--nproc', type=int, default=4)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    if a.stage in ('check', 'all'):
        if not ka(a.out_dir): print('check failed: copied code does not reproduce clean_core.harvest'); sys.exit(1)
    if a.stage in ('sweep', 'all'):
        sweep(a.out_dir, a.nproc)
    if a.stage in ('calseeds', 'all'):
        calseeds(a.out_dir)


if __name__ == '__main__':
    main()
