"""Offline admission in the corridor: which evidence a rule admits, scored against the known regime.

The behaviour policy is fixed at (v, p) = (0.5, 0.5), so the evidence pool does not depend on training.
Three parts, each writing one JSON file into --out-dir:

  adm   20,000 tapes in one pool, then 60 batches of 256 tapes. For each admission rule of
        clean_core.harvest (full = tail + same-tape replay + cross-tape gate, no-cross, no-tail,
        severity only, shuffled keys) and n_min in {3, 2}: admitted records, share from regime L
        (precision), regime composition, and the tail base rate.          -> admission_batch.json
  exo   the same 20,000-tape scores for exogenous shares 0.1 ... 0.9 of all catastrophes, plus the
        recall of the full rule relative to severity-only and no-cross.   -> exo.json
  scr   screening rules matched in entry count to PAIN's gate (single record, random K, top-sum K,
        strongest-record K, PAIN) on 20 streams x 60 batches; every admitted (key, direction) is
        scored by how often that direction gains on 40,000 hold-out tapes.  -> screening_<env>.json

Usage
  python arenas/clean_corridor/experiments/offline_admission/offline_admission.py adm --out-dir runs/offline
  python .../offline_admission.py scr --env E3 --out-dir runs/offline
"""
import os, sys, json, time, copy, argparse, zlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')))
import arenas.clean_corridor.clean_core as cc
from arenas.clean_corridor.clean_core import state_key
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, L, H, U, REGIME_NAME

KS = (3, 2)
ENVS = {
    'E1': dict(), 'E2': dict(K_L=90.0, ts_fixed=19),
    'E3': dict(regime_probs=(0.55, 0.15, 0.075, 0.225)),
    'E4': dict(K_L=90.0, ts_fixed=19, regime_probs=(0.55, 0.15, 0.075, 0.225)),
}
RULES = ('single', 'rand-K', 'topsum-K', 'topmax-K', 'pain')
N_STREAM, N_BATCH, BATCH, N_HO = 20, 60, 256, 40000


class ConstHalf:
    """Reference behaviour policy: mean action 0.5 on both axes."""
    log_std = torch.zeros(2)
    def body(self, x): return x
    def mu(self, h): return torch.zeros(h.shape[0], 2)
    def act_np(self, o, explore, rng): return np.array([0.5, 0.5], np.float32)


def crc(*xs): return zlib.crc32('|'.join(str(x) for x in xs).encode()) & 0x7FFFFFFF


def cfg_k(k):
    c = cc.Cfg(n_updates=60); c.k_min = k
    return c


def gt_pool(env, n_tape):
    tapes = [env.make_tape(7_000_000 + i) for i in range(n_tape)]
    trs, IS = cc.collect(env, tapes, ConstHalf(), np.random.RandomState(0), explore=False)
    return tapes, trs, IS


def gt_score(env, tapes, trs, IS, cfg, arm_name):
    arm = cc.ARMS[arm_name]
    stats = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0, n_lessons=0, n_tail=0)
    lessons = cc.harvest(env, tapes, trs, IS, ConstHalf(), cfg, arm, stats)
    regs = np.array([r for ls in lessons.values() for r in ls['regs']])
    thr = np.quantile(IS, cfg.q_tail); tail_idx = np.where(IS <= thr)[0]
    n_true = int(sum(tapes[i]['regime'] == L for i in tail_idx))
    return dict(n_ev=int(len(regs)), prec=float((regs == L).mean()) if len(regs) else float('nan'),
                base=float(n_true / max(len(tail_idx), 1)), n_L=int((regs == L).sum()), n_keys=len(lessons),
                comp={REGIME_NAME[k]: int((regs == k).sum()) for k in range(4) if (regs == k).sum()})


def harvest_raw(env, tapes, trs, IS, cfg, stats):
    """Tail screening and same-tape replay; returns verified records and both raw probe gains per key."""
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    _cfn = float(getattr(cfg, 'cf_noise', 0.0))
    _cfr = np.random.RandomState(cfg.seed + 77777) if _cfn > 0 else None
    _cfu = _cfn * env.cfg.eps_v * cfg.probe_d
    thr = np.quantile(IS, cfg.q_tail); idx = np.where(IS <= thr)[0]
    stats['n_tail'] = len(idx)
    cand = {}
    probes = {}
    for i in idx:
        tp = tapes[i]; tr = trs[i]
        for t in range(env.cfg.T):
            a0 = float(tr['act'][t, 0]); w = float(tr['obs'][t, 0])
            ts = int(tp['t_shock']); xi_t = float(tp['xi'][t])
            ve_old = float(tr['vs'][t])
            w_old = float(tr['vs'][:ts].mean()) if ts > 0 else 0.0
            best = None; gpm = [None, None]
            for j, dv in enumerate((+cfg.probe_d, -cfg.probe_d)):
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
                gpm[j] = g
                if g > nf and (best is None or g > best[1]):
                    best = (a_new - a0, g)
            key = state_key(env, tp, t, w, cfg, None)
            probes.setdefault(key, []).append((gpm[0], gpm[1]))
            if best is None:
                stats['n_reject_verify'] += 1; continue
            cand.setdefault(key, []).append((best[0], best[1], int(tp['seed']), int(tp['regime'])))
    return cand, probes


def _gate(cand, kmin, dagr):
    """Cross-tape gate: at least kmin distinct tapes and direction agreement >= dagr."""
    lessons = {}
    for k, rows in cand.items():
        seeds = {r[2] for r in rows}
        if len(seeds) < kmin:
            continue
        if dagr > 0.0:
            sg = np.array([np.sign(r[0]) for r in rows])
            if abs(sg.mean()) < dagr:
                continue
        wts = np.array([r[1] for r in rows]); dvs = np.array([r[0] for r in rows])
        lessons[k] = dict(dv=float((wts * dvs).sum() / max(wts.sum(), 1e-9)),
                          n_tapes=len(seeds), regs=[r[3] for r in rows],
                          score=float(wts.sum()))
    return lessons


def select(cand, rule, cfg, sid, b):
    """Admitted {key: direction} of a screening rule; the matched rules admit as many entries as PAIN."""
    pain = _gate(cand, cfg.k_min, cfg.dir_agree)
    if rule == 'pain':
        return {k: int(np.sign(v['dv'])) for k, v in pain.items()}
    pool = _gate(cand, 1, 0.0)
    if rule == 'single':
        return {k: int(np.sign(v['dv'])) for k, v in pool.items()}
    K = len(pain); keys = list(pool.keys())
    if rule == 'rand-K':
        order = np.random.RandomState(crc(sid, b, 'rand')).permutation(len(keys))
    else:
        if rule == 'topsum-K':
            sc = np.array([pool[k]['score'] for k in keys])
        else:
            sc = np.array([max(r[1] for r in cand[k]) for k in keys])
        order = np.lexsort((np.arange(len(keys)), -sc))
    out = {}
    for j in order[:K]:
        k = keys[j]
        if rule == 'topmax-K':
            r = max(cand[k], key=lambda x: x[1]); out[k] = int(np.sign(r[0]))
        else:
            out[k] = int(np.sign(pool[k]['dv']))
    return out


def part_adm(out):
    env = CleanCorridor(CleanConfig())
    tapes, trs, IS = gt_pool(env, 20000)
    out['20k'] = {f'k{k}': {nm: gt_score(env, tapes, trs, IS, cfg_k(k), nm) for nm in ('severity', 'no-cross', 'full', 'no-tail', 'shuffle')} for k in KS}
    n = 256; tot = {f'k{k}': {arm: [0, 0, 0] for arm in ('full', 'no-cross', 'severity')} for k in KS}
    for b in range(60):
        tp = [env.make_tape(9_000_000 + b * n + i) for i in range(n)]
        tr, I = cc.collect(env, tp, ConstHalf(), np.random.RandomState(b), explore=False)
        for k in KS:
            for arm in tot[f'k{k}']:
                st = dict(n_probe=0, n_reject_verify=0, n_reject_ktape=0, n_reject_dir=0, n_lessons=0, n_tail=0)
                ls = cc.harvest(env, tp, tr, I, ConstHalf(), cfg_k(k), cc.ARMS[arm], st)
                regs = np.array([r for l_ in ls.values() for r in l_['regs']])
                for j, kk in enumerate((L, H, U)): tot[f'k{k}'][arm][j] += int((regs == kk).sum())
    out['batch256'] = {kk: {arm: dict(L=l, H=h, U=u, precision=l / max(l + h + u, 1)) for arm, (l, h, u) in v.items()} for kk, v in tot.items()}


def part_exo(out):
    DIS = 0.45; pts = []
    for exo in [0.1, 0.3, 0.5, 0.7, 0.9]:
        pL = DIS * (1 - exo); pU = pH = DIS * exo / 2.0
        env = CleanCorridor(CleanConfig(regime_probs=(1 - pL - pU - pH, pL, pU, pH)))
        tapes, trs, IS = gt_pool(env, 20000)
        rec = dict(exo=exo, pL=pL, pU=pU, pH=pH)
        for k in KS:
            rec[f'k{k}'] = {nm: gt_score(env, tapes, trs, IS, cfg_k(k), nm) for nm in ('severity', 'no-cross', 'full')}
            r = rec[f'k{k}']
            r['recall_full_over_severity_L'] = r['full']['n_L'] / max(r['severity']['n_L'], 1)
            r['recall_full_over_nocross_L'] = r['full']['n_L'] / max(r['no-cross']['n_L'], 1)
        pts.append(rec)
    out['points'] = pts


def part_scr(out, E):
    out['env'] = E
    env = CleanCorridor(CleanConfig(**ENVS[E])); cfg0 = cc.Cfg(n_updates=60, seed=600)
    cfgs = {k: copy.copy(cfg0) for k in KS}
    for k in KS: cfgs[k].k_min = k
    pol, explore = ConstHalf(), False
    ho_tapes = [env.make_tape(30_000_000 + i) for i in range(N_HO)]
    trs, IS = cc.collect(env, ho_tapes, pol, np.random.RandomState(4242), explore=explore)
    st = dict(n_probe=0, n_reject_verify=0, n_tail=0)
    _, ho_probes = harvest_raw(env, ho_tapes, trs, IS, cfg0, st)
    ho = {}
    for key, lst in ho_probes.items():
        gp = np.array([x[0] for x in lst if x[0] is not None]); gm = np.array([x[1] for x in lst if x[1] is not None])
        ho[key] = dict(n=len(lst), fp=float((gp > 0).mean()) if len(gp) else float('nan'),
                       fm=float((gm > 0).mean()) if len(gm) else float('nan'), np_=len(gp), nm=len(gm))
    per = {k: {r: dict(entries=0, ho_known=0, ho_sum=0.0, Lslow=0, per_batch_n=[]) for r in RULES} for k in KS}
    for sid in range(N_STREAM):
        rng = np.random.RandomState(crc(E, 'const', sid))
        for b in range(N_BATCH):
            tapes = [env.make_tape(10_000_000 + sid * 100_000 + b * BATCH + i) for i in range(BATCH)]
            trs, IS = cc.collect(env, tapes, pol, rng, explore=explore)
            st = dict(n_probe=0, n_reject_verify=0, n_tail=0)
            cand, _ = harvest_raw(env, tapes, trs, IS, cfg0, st)
            for k in KS:
                for r in RULES:
                    sel = select(cand, r, cfgs[k], sid, b); P = per[k][r]
                    P['entries'] += len(sel); P['per_batch_n'].append(len(sel))
                    for key, d in sel.items():
                        P['Lslow'] += int(int(key[0]) == L and d < 0)
                        h = ho.get(key)
                        if h is not None:
                            f = h['fm'] if d < 0 else h['fp']
                            if not np.isnan(f):
                                P['ho_known'] += 1; P['ho_sum'] += f
    out['rules'] = {f'k{k}': {r: dict(entries=P['entries'], entries_per_batch=float(np.mean(P['per_batch_n'])),
                                        ho_rep=P['ho_sum'] / max(P['ho_known'], 1), ho_known_frac=P['ho_known'] / max(P['entries'], 1),
                                        prec_Lslow=P['Lslow'] / max(P['entries'], 1))
                              for r, P in per[k].items()} for k in KS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['adm', 'exo', 'scr'])
    ap.add_argument('--env', default=None, choices=sorted(ENVS), help='screening setting (part scr)')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args(); t0 = time.time(); out = dict(part=a.part, ks=list(KS))
    if a.part == 'adm':
        part_adm(out); fn = 'admission_batch.json'
    elif a.part == 'exo':
        part_exo(out); fn = 'exo.json'
    else:
        if a.env is None: raise SystemExit('--env is required for part scr')
        part_scr(out, a.env); fn = f'screening_{a.env}.json'
    out['elapsed_s'] = round(time.time() - t0)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, fn), 'w'), indent=1, default=float)
    print(f'{fn} written, {out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
