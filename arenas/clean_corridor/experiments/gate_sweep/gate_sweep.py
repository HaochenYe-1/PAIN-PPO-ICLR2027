"""Gate sweep in the corridor: precision and recall of the cross-tape gate on a fixed evidence pool.

The behaviour policy is fixed at (v, p) = (0.5, 0.5). Candidates are built by tail screening and
same-tape replay (a copy of clean_core.harvest that also keeps step and shock time per record), then
scored for every (n_min, direction-agreement) pair in KMINS x DIRS, for several probe sizes, noise
levels, tail on/off and per-tape top-k limits (POOLS), at two scales: one pool of 20,000 tapes and
60 batches of 256 tapes. Each cell counts admitted keys and records by regime and by whether the
record's direction is the right one (an L slow-down before the shock).

Stages
  check   the copied candidate and gate code must reproduce clean_core.harvest exactly (counts
          fixed by the environment construction) -> <out-dir>/sweep_check.json
  sweep   the full grid -> <out-dir>/sweep_raw.json (results/gate_sweep/sweep_raw.json)

Usage
  python arenas/clean_corridor/experiments/gate_sweep/gate_sweep.py all --out-dir runs/gate_sweep
"""
import os, sys, json, time, argparse
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
import numpy as np, torch
import arenas.clean_corridor.clean_core as cc
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, NORMAL, L, U, H

CLS = {NORMAL: 'N', L: 'L', U: 'U', H: 'H'}
KMINS = [1, 2, 3, 4, 5, 6]
DIRS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


class ConstHalf:
    log_std = torch.zeros(2)
    def body(self, x): return x
    def mu(self, h): return torch.zeros(h.shape[0], 2)
    def act_np(self, o, explore, rng): return np.array([0.5, 0.5], np.float32)


def make_cfg(probe_d=0.2, cf_noise=0.0, k_min=3, dir_agree=0.7):
    cfg = cc.Cfg(n_updates=60)
    cfg.probe_d = probe_d; cfg.cf_noise = cf_noise; cfg.k_min = k_min; cfg.dir_agree = dir_agree
    return cfg


def data_20k(env):
    tapes = [env.make_tape(7_000_000 + i) for i in range(20000)]
    trs, IS = cc.collect(env, tapes, ConstHalf(), np.random.RandomState(0), explore=False)
    return [(tapes, trs, IS)]


def data_batch(env, n_batches=60, n=256):
    out = []
    for b in range(n_batches):
        tapes = [env.make_tape(9_000_000 + b * n + i) for i in range(n)]
        trs, IS = cc.collect(env, tapes, ConstHalf(), np.random.RandomState(b), explore=False)
        out.append((tapes, trs, IS))
    return out


def candidates(env, tapes, trs, IS, cfg, tail_cond=True, topk=None, noise_abs=None, tie='earliest'):
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    _cfn = float(cfg.cf_noise)
    _cfr = np.random.RandomState(cfg.seed + 77777) if _cfn > 0 else None
    _cfu = _cfn * (env.cfg.eps_v * cfg.probe_d if noise_abs is None else noise_abs)
    if tail_cond:
        thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    else:
        idx = np.arange(len(IS))
    cand = {}; n_probe = 0
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        ts = int(tp['t_shock'])
        w_old = float(tr['vs'][:ts].mean()) if ts > 0 else 0.0
        per_step = []
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
            xi_t = float(tp['xi'][t]); ve_old = float(tr['vs'][t])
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
                n_probe += 1
                if g > nf and (best is None or g > best[1]):
                    best = (a_new - a0, g)
            if best is not None:
                per_step.append((t, best[0], best[1], w))
        if topk is not None and len(per_step) > topk:
            _g = (lambda g: round(g, 9)) if tie == 'earliest' else (lambda g: g)
            keep = sorted(per_step, key=lambda r: (-_g(r[2]), r[0]))[:topk]
            keep = set(r[0] for r in keep)
            per_step = [r for r in per_step if r[0] in keep]
        for (t, dv, g, w) in per_step:
            cand.setdefault(cc.state_key(env, tp, t, w, cfg, None), []).append(
                (dv, g, int(tp['seed']), int(tp['regime']), int(t), ts))
    return cand, dict(n_tail=int(len(idx)), n_probe=n_probe)


def gate(cand, k_min, dir_agree):
    lessons = {}
    for k, rows in cand.items():
        seeds = {r[2] for r in rows}
        if len(seeds) < k_min: continue
        if dir_agree > 0.0:
            sg = np.array([np.sign(r[0]) for r in rows])
            if abs(sg.mean()) < dir_agree: continue
        wts = np.array([r[1] for r in rows]); dvs = np.array([r[0] for r in rows])
        lessons[k] = dict(dv=float((wts * dvs).sum() / max(wts.sum(), 1e-9)), n_tapes=len(seeds),
                          regs=[r[3] for r in rows], rows=rows)
    return lessons


def score_pool(cand, k_min, dir_agree):
    c = dict(keys=0, ev=0, N=0, L=0, U=0, H=0, L_timed=0, L_late_or_speed=0,
             U_slow=0, U_speed=0, H_slow=0, H_speed=0, N_slow=0, N_speed=0)
    for k, s in cand.items():
        if s['n_seeds'] < k_min: continue
        if dir_agree > 0.0 and abs(s['sgmean']) < dir_agree: continue
        c['keys'] += 1
        for f, v in s['cnt'].items(): c[f] += v
    return c


def summarize_pool(cand):
    out = {}
    for k, rows in cand.items():
        cnt = dict(ev=0, N=0, L=0, U=0, H=0, L_timed=0, L_late_or_speed=0,
                   U_slow=0, U_speed=0, H_slow=0, H_speed=0, N_slow=0, N_speed=0)
        for (dv, g, sd, reg, t, ts) in rows:
            cl = CLS[reg]; cnt['ev'] += 1; cnt[cl] += 1
            if cl == 'L':
                cnt['L_timed' if (t < ts and dv < 0) else 'L_late_or_speed'] += 1
            else:
                cnt[cl + ('_slow' if dv < 0 else '_speed')] += 1
        sg = np.array([np.sign(r[0]) for r in rows])
        out[k] = dict(n_seeds=len({r[2] for r in rows}), sgmean=float(sg.mean()), cnt=cnt)
    return out


def frozen_gt(env, data, arm_name, cfg):
    tot = {}; nkeys = 0
    for (tapes, trs, IS) in data:
        st = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0, n_lessons=0, n_tail=0)
        ls = cc.harvest(env, tapes, trs, IS, ConstHalf(), cfg, cc.ARMS[arm_name], st)
        nkeys += len(ls)
        for l in ls.values():
            for r in l['regs']: tot[CLS[r]] = tot.get(CLS[r], 0) + 1
    tot['events'] = sum(v for k, v in tot.items() if k in CLS.values()); tot['keys'] = nkeys
    return tot


def same_lessons(fz, mine):
    if set(fz) != set(mine): return False, f'keys differ: {len(fz)} vs {len(mine)}'
    for k in fz:
        a, b = fz[k], mine[k]
        if a['n_tapes'] != b['n_tapes'] or a['regs'] != b['regs'] or a['dv'] != b['dv']:
            return False, f'key {k} differs'
    return True, f'{len(fz)} keys identical'


def known_answer(out_dir):
    env = CleanCorridor(CleanConfig()); t0 = time.time()
    d20 = data_20k(env); db = data_batch(env)
    res = {'frozen_20k': {}, 'frozen_batch': {}, 'copy_vs_frozen': []}
    exp20 = {'severity': dict(events=39992, L=26539, U=6600, H=6853),
             'no-cross': dict(events=15993, L=12600, H=3393),
             'full': dict(events=12599, L=12599),
             'no-tail': dict(events=13064, L=13060, H=4),
             'shuffle': dict(events=15504, L=12242, H=3262)}
    ok = True
    for arm, e in exp20.items():
        g = frozen_gt(env, d20, arm, make_cfg()); res['frozen_20k'][arm] = g
        hit = all(g.get(k, 0) == v for k, v in e.items()) and all(g.get(c, 0) == e.get(c, 0) for c in 'NLUH')
        ok &= hit; print(f'[check 20k] {arm:<9} {g}  expected {e}  -> {"OK" if hit else "MISMATCH"}', flush=True)
    expb = {'full': dict(L=9243, H=338, U=0), 'no-cross': dict(L=9491, H=2467, U=0),
            'severity': dict(L=20865, H=3717, U=3286)}
    for arm, e in expb.items():
        g = frozen_gt(env, db, arm, make_cfg()); res['frozen_batch'][arm] = g
        hit = all(g.get(k, 0) == v for k, v in e.items())
        ok &= hit; print(f'[check b256] {arm:<9} {g}  expected {e}  -> {"OK" if hit else "MISMATCH"}', flush=True)
    checks = [dict(arm='full'), dict(arm='no-cross'), dict(arm='no-tail'), dict(arm='full', k_min=1),
              dict(arm='full', k_min=5), dict(arm='full', dir_agree=0.5), dict(arm='full', dir_agree=1.0),
              dict(arm='full', cf_noise=1.5), dict(arm='no-cross', cf_noise=5.0), dict(arm='full', probe_d=0.1),
              dict(arm='full', probe_d=0.3, cf_noise=1.5), dict(arm='no-tail', cf_noise=1.5)]
    for scale, data in (('20k', d20), ('b256', db[:5])):
        for ch in checks:
            arm = ch['arm']; kw = {k: v for k, v in ch.items() if k != 'arm'}
            cfg = make_cfg(**kw); A = cc.ARMS[arm]
            allok = True; msgs = []
            for (tapes, trs, IS) in data:
                st = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0, n_lessons=0, n_tail=0)
                fz = cc.harvest(env, tapes, trs, IS, ConstHalf(), cfg, A, st)
                cand, _ = candidates(env, tapes, trs, IS, cfg, tail_cond=A['tail_cond'])
                km = cfg.k_min if A['cross_tape'] else 1; da = cfg.dir_agree if A['cross_tape'] else 0.0
                mine = gate(cand, km, da)
                same, msg = same_lessons(fz, mine); allok &= same; msgs.append(msg)
                sc = score_pool(summarize_pool(cand), km, da)
                n_ev = sum(len(l['regs']) for l in mine.values())
                if sc['ev'] != n_ev or sc['keys'] != len(mine): allok = False; msgs.append('score_pool mismatch')
                cand20, _ = candidates(env, tapes, trs, IS, cfg, tail_cond=A['tail_cond'], topk=env.cfg.T)
                if cand20 != cand: allok = False; msgs.append('topk=T differs from all steps')
            ok &= allok
            res['copy_vs_frozen'].append(dict(scale=scale, check=ch, identical=bool(allok), msg=msgs[:2]))
            print(f'[check copy {scale}] {ch} -> {"IDENTICAL" if allok else "DIFFERENT"} {msgs[:2]}', flush=True)
    res['all_ok'] = bool(ok); res['secs'] = time.time() - t0
    json.dump(res, open(os.path.join(out_dir, 'sweep_check.json'), 'w'), indent=1)
    print(f'[check] all_ok={ok}  ({time.time()-t0:.0f}s)', flush=True)
    return ok


POOLS = ([dict(delta=d, sigma=s, tail=tl, topk=k, noise_abs=None)
          for d in (0.1, 0.2, 0.3) for s in (0.0, 1.5, 5.0) for tl in (True, False) for k in (None, 1, 3)]
         + [dict(delta=d, sigma=s, tail=True, topk=None, noise_abs=0.2) for d in (0.1, 0.3) for s in (1.5, 5.0)]
         + [dict(delta=0.2, sigma=s, tail=True, topk=k, noise_abs=None, tie='float') for s in (0.0, 1.5, 5.0) for k in (1, 3)]
         + [dict(delta=0.2, sigma=s, tail=True, topk=None, noise_abs=None) for s in (0.5, 1.0, 2.0, 3.0, 4.0, 8.0)])
_W = {}


def _init():
    env = CleanCorridor(CleanConfig())
    _W['env'] = env; _W['20k'] = data_20k(env); _W['b256'] = data_batch(env)


def _pool_name(p):
    return (f"d{p['delta']}_s{p['sigma']}_{'tail' if p['tail'] else 'all'}_"
            f"{'k'+str(p['topk']) if p['topk'] else 'every'}{'_abs' if p['noise_abs'] else ''}"
            f"{'_floattie' if p.get('tie') == 'float' else ''}")


def run_pool(args):
    scale, p = args; env = _W['env']; t0 = time.time()
    cfg = make_cfg(probe_d=p['delta'], cf_noise=p['sigma'])
    grid = {(k, d): dict(keys=0, ev=0, N=0, L=0, U=0, H=0, L_timed=0, L_late_or_speed=0, U_slow=0, U_speed=0,
                         H_slow=0, H_speed=0, N_slow=0, N_speed=0) for k in KMINS for d in DIRS}
    n_tail = 0; n_probe = 0
    for (tapes, trs, IS) in _W[scale]:
        cand, st = candidates(env, tapes, trs, IS, cfg, tail_cond=p['tail'], topk=p['topk'], noise_abs=p['noise_abs'],
                                tie=p.get('tie', 'earliest'))
        n_tail += st['n_tail']; n_probe += st['n_probe']
        sm = summarize_pool(cand)
        for (k, d) in grid:
            c = score_pool(sm, k, d)
            for f in c: grid[(k, d)][f] += c[f]
    return dict(scale=scale, pool=p, name=_pool_name(p), n_tail=n_tail, n_probe=n_probe, secs=time.time() - t0,
                grid={f'{k}|{d}': v for (k, d), v in grid.items()})


def sweep(out_dir, nproc=6):
    import multiprocessing as mp
    t0 = time.time()
    jobs = [(s, p) for s in ('20k', 'b256') for p in POOLS]
    jobs.sort(key=lambda j: -(10 if (j[0] == '20k' and not j[1]['tail']) else 1))
    res = []
    with mp.get_context('fork').Pool(nproc, initializer=_init) as pool:
        for r in pool.imap_unordered(run_pool, jobs):
            res.append(r); print(f"[{len(res)}/{len(jobs)}] {r['scale']} {r['name']} {r['secs']:.0f}s", flush=True)
    res.sort(key=lambda r: (r['scale'], r['name']))
    json.dump(dict(pools=res, kmins=KMINS, dirs=DIRS, secs=time.time() - t0, nproc=nproc),
              open(os.path.join(out_dir, 'sweep_raw.json'), 'w'), indent=0)
    print(f'[SWEEP] done {time.time()-t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['check', 'sweep', 'all'])
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--nproc', type=int, default=6)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    if a.stage in ('check', 'all'):
        if not known_answer(a.out_dir):
            print('check failed: the copied candidate/gate code does not reproduce clean_core.harvest'); sys.exit(1)
    if a.stage in ('sweep', 'all'):
        sweep(a.out_dir, a.nproc)


if __name__ == '__main__':
    main()
