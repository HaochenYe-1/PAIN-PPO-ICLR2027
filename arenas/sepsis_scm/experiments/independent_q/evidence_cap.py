"""Admission against the exact conditional gain as the evidence cap falls.

Same seeds, warm policy, verification pool (regenerated from build_lessons' seeds) and candidate list;
`arms.consolidate_verified_v2` is re-run with n_max in {40, 100, 300, 1500}, all other gates unchanged. Exact D of every
tested single-axis direction is reused from <out>/exact_<seed>.json (and re-checked against the DP); new two-axis targets
are computed with the same DP; death-probability differences with the same DP on the death indicator.
Writes <out>/nmax/nmax_<seed>.json. The admission code is not edited (a call recorder wraps verify_cross_tape).
Run (repository root):
  python -m arenas.sepsis_scm.experiments.independent_q.evidence_cap --out <run dir> --fork-dir <fork dir>
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_gain as L  # noqa: E402
from exact_gain import q_tables_reward  # noqa: E402

NMAX = (40, 100, 300, 1500)


def task(args):
    seed, out, fork_dir = args
    t0 = time.time()
    import torch
    from arenas.sepsis_scm import protocol as RR
    env = L.SepsisSCM(lam=L.LAM)
    pA, _, _ = RR.init_dists()
    F = json.load(open(os.path.join(out, f'formation_{seed}.json')))
    X = json.load(open(os.path.join(out, f'exact_{seed}.json')))
    pm_w = np.load(os.path.join(out, f'warm_{seed}.npz'))['pm_warm'].astype(np.float32)
    pol720 = pm_w[L.PROJ]
    cand = [tuple(int(v) for v in c) for c in F['cand']]
    # verification pool exactly as protocol.build_lessons (salt = 0)
    ver = env.make_tapes(100000, seed=[seed, 13], lazy=True)
    rng2 = np.random.default_rng([seed, 14])
    s0v = rng2.choice(L.N_STATES, size=100000, p=pA)
    vtrajs = [env.rollout(t, pol720, start=(0, int(s))) for t, s in zip(ver, s0v)]
    vindex = defaultdict(list)
    for i, tr in enumerate(vtrajs):
        seen = set()
        for t in range(len(tr['actions'])):
            s = int(tr['states'][t])
            k = L.A.state_key(s, 'proj')
            if k in seen:
                continue
            seen.add(k)
            vindex[k].append((i, t, s))
    pool_ok = all(len(vindex.get(int(k), [])) == v for k, v in F['pool']['visits'].items())
    t_pool = time.time() - t0

    # DP (same functions as the main analysis)
    pe = L.peff(pol720)
    Qw, _ = L.q_tables(env, pe)
    Qd, _ = q_tables_reward(env, pe, (env.term_reward < 0).astype(np.float64))
    rho = L.first_visit_all(env, pe, L.init_joint(pA))
    Dsingle = {(c['key'], c['axis'], int(v)): c['dir'][v]['D'] for c in X['candidates'] for v in ('0', '1')}
    Dlesson = {(l['key'], tuple(l['T'])): l['D'] for l in X['lessons']}
    stored_dir = {(c['key'], c['axis'], int(v)): c['dir'][v] for c in X['candidates'] for v in ('0', '1')}

    rec = []
    o_ver = L.A.verify_cross_tape

    def ver_w(env_, vtapes, vtrajs_, vindex_, pol, key, ax_target, n_max=64, rng=None, paired=True):
        r = o_ver(env_, vtapes, vtrajs_, vindex_, pol, key, ax_target, n_max=n_max, rng=rng, paired=paired)
        rec.append({'key': int(key), 'ax_target': [int(x) for x in ax_target], 'paired': bool(paired),
                    **{k: float(v) if isinstance(v, float) else int(v) for k, v in r.items()}})
        return r

    res = {'seed': seed, 'pool_visits_equal_recorded': bool(pool_ok), 'levels': {}}
    L.A.verify_cross_tape = ver_w
    try:
        for nm in NMAX:
            rec.clear()
            mem, st = L.A.consolidate_verified_v2(cand, env, ver, vtrajs, vindex, pol720, n_max=nm, z=1.645,
                                                  seed=seed, min_n=40)
            dirs = []
            for i, (k, j) in enumerate(cand):
                for v in (0, 1):
                    r = rec[2 * i + v]
                    solo = [-1, -1, -1]
                    solo[j] = v
                    assert r['key'] == k and r['ax_target'] == solo
                    fin = np.isfinite(r['mean'])
                    lcb = r['mean'] - 1.645 * (r['se'] if np.isfinite(r['se']) else 0.0) if fin else float('nan')
                    dirs.append({'key': k, 'axis': j, 'v': v, 'n': int(r['n']), 'mean': r['mean'], 'se': r['se'],
                                 'pass': bool(fin and r['n'] >= 40 and lcb > 0), 'D': Dsingle[(k, j, v)]})
            les, reuse_ok, n_new = [], True, 0
            for k, m in mem.items():
                T = np.asarray(m['ax_target'])
                auth = [j for j in range(3) if T[j] >= 0]
                Ddp = L.exact_override(Qw, rho[:, k], pe, T)[0]
                if len(auth) == 1:
                    Dre = Dsingle[(int(k), auth[0], int(T[auth[0]]))]
                elif (int(k), tuple(int(x) for x in T)) in Dlesson:
                    Dre = Dlesson[(int(k), tuple(int(x) for x in T))]
                else:
                    Dre, n_new = Ddp, n_new + 1
                reuse_ok = reuse_ok and (Dre == Ddp)
                les.append({'key': int(k), 'T': T.tolist(), 'n_j': int(min(m['k_ax'][j] for j in auth)),
                            'eff': float(m['eff']), 'D': float(Dre),
                            'D_death': L.exact_override(Qd, rho[:, k], pe, T)[0]})
            lv = {'n_max': nm, 'n_admitted': len(mem), 'lessons': les, 'directions': dirs, 'stats': st,
                  'reused_D_equal_DP': bool(reuse_ok), 'n_new_two_axis_D': n_new}
            if nm == 1500:
                ck = torch.load(os.path.join(fork_dir, f'fork_{seed}.pt'), weights_only=False)
                for m in mem.values():
                    m['rel'] = float(m.get('rel_calc', 1.0))
                    m['weight'] = m['rel']
                    m['weight_rel'] = m['rel']
                # build_lessons adds weight_peff from the seed's own median effect; compare the fields it does not touch
                rep = L.mem_equal({k: {f: v for f, v in m.items()} for k, m in mem.items()},
                                  {k: {f: v for f, v in m.items() if f != 'weight_peff'} for k, m in ck['mem'].items()})
                rep['field_mismatch'] = [x for x in rep['field_mismatch'] if x[1] != 'weight_peff']
                lv['mem_check_vs_fork'] = rep
                lv['dir_means_equal_exact_json'] = bool(all(
                    (d['n'] == stored_dir[(d['key'], d['axis'], d['v'])]['n']) and
                    ((d['mean'] == stored_dir[(d['key'], d['axis'], d['v'])]['mean']) or
                     (not np.isfinite(d['mean']) and not np.isfinite(stored_dir[(d['key'], d['axis'], d['v'])]['mean'])))
                    for d in dirs))
            res['levels'][str(nm)] = lv
    finally:
        L.A.verify_cross_tape = o_ver
    res['secs'], res['secs_pool'] = time.time() - t0, t_pool
    os.makedirs(os.path.join(out, 'nmax'), exist_ok=True)
    json.dump(L.jsonable(res), open(os.path.join(out, 'nmax', f'nmax_{seed}.json'), 'w'))
    m15 = res['levels']['1500']
    return (f"[N] seed={seed} pool_ok={pool_ok} admitted " +
            '/'.join(str(res['levels'][str(n)]['n_admitted']) for n in NMAX) +
            f" mem1500_keys={m15['mem_check_vs_fork']['keys_equal']} mismatch={len(m15['mem_check_vs_fork']['field_mismatch'])}"
            f" dirmeans={m15['dir_means_equal_exact_json']} reuse=" +
            ''.join('1' if res['levels'][str(n)]['reused_D_equal_DP'] else '0' for n in NMAX) +
            f" ({res['secs']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='51000-51023')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fork-dir', required=True)
    ap.add_argument('--workers', type=int, default=23)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    s0, s1 = (list(map(int, a.seeds.split('-'))) + [None])[:2]
    seeds = list(range(s0, (s1 if s1 is not None else s0) + 1))
    print(f'[nmax] {len(seeds)} seeds, workers={a.workers}, n_max={NMAX}', flush=True)
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(task, [(s, a.out, a.fork_dir) for s in seeds])):
            print(f'  [{i + 1}/{len(seeds)}] {msg}', flush=True)
    print(f'[done nmax] {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
