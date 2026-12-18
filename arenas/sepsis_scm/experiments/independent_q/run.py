"""Admitted corrections against the exact conditional gain: driver.

Stages (all CPU, single-threaded torch/BLAS, spawn pools; outputs only under --out):
  formation  re-run the warm start and build_lessons with call recorders; check that the memory stored at the
             retention fork (--fork-dir) is reproduced field by field
  exact      exact DP: lesson / tested-direction / single-realization event contrasts; two consistency checks
             (lambda = 1 gives D = 0; visit counts of the verification pool match the DP visit law)

Usage (from the repository root):
  python -m arenas.sepsis_scm.experiments.independent_q.run formation --seeds 51000-51023 --workers 24 \
      --fork-dir <fork dir> --out <out dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_gain as L  # noqa: E402


def seeds_of(s):
    a, b = (s.split('-') + [None])[:2]
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(',')]


def _env():
    from arenas.sepsis_scm import protocol as RR
    env = L.SepsisSCM(lam=L.LAM)
    pA, pB, _ = RR.init_dists()
    return env, pA, pB


# ════════════════════════════════════════════════════════════════════════════
def task_formation(args):
    seed, fork_dir, out = args
    F = L.formation_logged(seed, fork_json=os.path.join(fork_dir, f'fork_{seed}.json'),
                           fork_pt=os.path.join(fork_dir, f'fork_{seed}.pt'))
    np.savez(os.path.join(out, f'warm_{seed}.npz'), pm_warm=F['pm_warm'])
    json.dump(L.jsonable(F), open(os.path.join(out, f'formation_{seed}.json'), 'w'))
    mc = F['mem_check']
    return (f"[F] seed={seed} lessons={F['n_lesson']} warm_eval_match={F['warm_eval_match']} "
            f"mem_keys_equal={mc['keys_equal']} field_mismatch={len(mc['field_mismatch'])} "
            f"probes={F['n_probes']} events={len(F['events'])} cand={len(F['cand'])} "
            f"pol_is_warm={F['pool']['pol_is_warm']} ({F['secs']:.0f}s)")


# ════════════════════════════════════════════════════════════════════════════
_CACHE = {}


def seed_model(seed, out):
    key = seed
    if key in _CACHE:
        return _CACHE[key]
    _CACHE.clear()
    env, pA, pB = _env()
    pm_w = np.load(os.path.join(out, f'warm_{seed}.npz'))['pm_warm'].astype(np.float32)
    pol_w = pm_w[L.PROJ]
    pe_w = L.peff(pol_w)
    Qw, Vw = L.q_tables(env, pe_w)
    init = L.init_joint(pA)
    rho_w = L.first_visit_all(env, pe_w, init)
    M = dict(env=env, pA=pA, pm_w=pm_w, pol_w=pol_w, pe_w=pe_w, Qw=Qw, Vw=Vw, init=init, rho_w=rho_w)
    _CACHE[key] = M
    return M


def tail_support(events, k, j):
    tapes = {0: set(), 1: set()}
    gains = {0: [], 1: []}
    for e in events:
        if e['key'] == k and e['ax_target'][j] >= 0:
            v = int(e['ax_target'][j])
            tapes[v].add(e['tape_id'])
            gains[v].append(float(e['gains'][L.flip(e['a_bad'], j)]) if e['gains'][L.flip(e['a_bad'], j)] is not None
                            else float('nan'))
    return tapes, gains


def task_exact(args):
    seed, out = args
    t0 = time.time()
    F = json.load(open(os.path.join(out, f'formation_{seed}.json')))
    assert F['warm_eval_match'] and F['mem_check']['keys_equal'] and not F['mem_check']['field_mismatch'], \
        f'seed {seed}: formation did not reproduce the stored fork memory'
    for e in F['events']:
        e['gains'] = [None if (x is None or (isinstance(x, float) and np.isnan(x))) else x for x in e['gains']]
    M = seed_model(seed, out)
    env, Qw, Vw, pe_w = M['env'], M['Qw'], M['Vw'], M['pe_w']
    rho_w, init = M['rho_w'], M['init']
    mem = {int(k): v for k, v in F['mem'].items()}
    pvis = rho_w.sum(axis=(0, 2, 3))
    res = {'seed': seed}

    # ── visit probabilities vs the stored k_tapes / recorded pool visits; value vs pool mean return
    vis = {int(k): v for k, v in F['pool']['visits'].items()}
    nP = F['pool']['n']
    zs = []
    for k in range(L.N_PROJ):
        p = pvis[k]
        if p <= 0:
            assert vis.get(k, 0) == 0
            continue
        zs.append((vis.get(k, 0) - nP * p) / np.sqrt(nP * p * (1 - p)))
    zs = np.array(zs)
    stored_kt = {int(k): int(m['k_tapes']) for k, m in mem.items()}
    V0 = float((init * Vw[0]).sum())
    res['ka_e'] = {'n_keys': int(len(zs)), 'share_absz_gt_1.96': float((np.abs(zs) > 1.96).mean()),
                   'max_absz': float(np.abs(zs).max()), 'mean_z': float(zs.mean()),
                   'k_tapes_equal_pool_visits': bool(all(vis.get(k, 0) == v for k, v in stored_kt.items())),
                   'V0_exact': V0, 'pool_mean_return': F['pool']['mean_return'],
                   'z_V0': float((F['pool']['mean_return'] - V0) / (F['pool']['sd_return'] / np.sqrt(nP)))}

    # ── lambda = 1 SCM, exact D == 0 for every lesson key/target and its opposite
    env1 = L.SepsisSCM(lam=1.0)
    Q1, _ = L.q_tables(env1, pe_w)
    rho1 = L.first_visit_all(env1, pe_w, init)
    mx = 0.0
    for k, m in mem.items():
        if rho1[:, k].sum() <= 0:
            continue
        T = np.asarray(m['ax_target'])
        for TT in (T, np.where(T >= 0, 1 - T, -1)):
            mx = max(mx, abs(L.exact_override(Q1, rho1[:, k], pe_w, TT)[0]))
    del Q1, rho1, env1
    res['ka_b_lambda1_max_absD'] = mx

    # ── candidates (reconstructed from recorded verifier calls) and consistency with the stored memory
    rows, final = L.reconstruct_candidates(F)
    stored = {int(k): [int(x) for x in m['ax_target']] for k, m in mem.items()}
    assert final == stored, f'seed {seed}: reconstructed admission != stored memory'
    res['reconstruct_equal_stored'] = True
    events = F['events']

    # ── lessons
    les = []
    for k in sorted(stored):
        m = mem[k]
        T = np.asarray(m['ax_target'])
        auth = [j for j in range(3) if T[j] >= 0]
        D, pf, per = L.exact_override(Qw, rho_w[:, k], pe_w, T)
        Topp = np.where(T >= 0, 1 - T, -1)
        Dopp = L.exact_override(Qw, rho_w[:, k], pe_w, Topp)[0]
        ax = {}
        for j in auth:
            Tj = np.full(3, -1)
            Tj[j] = T[j]
            tp, gn = tail_support(events, k, j)
            ax[j] = {'D_single': L.exact_override(Qw, rho_w[:, k], pe_w, Tj)[0], 'eff_ax': float(m['eff_ax'][j]),
                     'k_ax': int(m['k_ax'][j]), 'r_dir': float(m['r_dir'][j]),
                     'tail_tapes_same': len(tp[int(T[j])]), 'tail_tapes_opp': len(tp[1 - int(T[j])]),
                     'tail_tapes_all': len(tp[0] | tp[1])}
        les.append({'key': k, 'T': T.tolist(), 'n_ax': len(auth), 'eff': float(m['eff']), 'clarity': float(m['clarity']),
                    'lcb': float(np.mean([m['r_dir'][j] * m['eff_ax'][j] for j in auth])),
                    'n_j': int(min(m['k_ax'][j] for j in auth)), 'k_tapes': int(m['k_tapes']),
                    'rel_calc': float(m['rel_calc']),
                    'pvis': float(pvis[k]), 'D': D, 'p_fire': pf, 'D_fire': (D / pf if pf > 0 else float('nan')),
                    'per_a0': {int(a0): [int(v[0]), v[1], v[2]] for a0, v in per.items()},
                    'D_opp': Dopp, 'axes': ax,
                    'tail_m': int(max(a['tail_tapes_all'] for a in ax.values())),
                    'tail_m_same': int(max(a['tail_tapes_same'] for a in ax.values()))})
    res['lessons'] = les

    # ── candidates: every tested (key, axis, direction) and the rejected set (tail direction)
    cands = []
    for r in rows:
        k, j = r['key'], r['axis']
        tp, gn = tail_support(events, k, j)
        nt = {v: len(tp[v]) for v in (0, 1)}
        if nt[0] != nt[1]:
            vt = 0 if nt[0] > nt[1] else 1
        else:
            m0, m1 = r['dir'][0]['mean'], r['dir'][1]['mean']
            vt = 0 if (np.isfinite(m0) and (not np.isfinite(m1) or m0 >= m1)) else 1
        Dd = {}
        for v in (0, 1):
            Tj = np.full(3, -1)
            Tj[j] = v
            Dd[v] = L.exact_override(Qw, rho_w[:, k], pe_w, Tj)[0] if rho_w[:, k].sum() > 0 else float('nan')
        cands.append({'key': k, 'axis': j, 'status': r['status'], 'pass_dir': r.get('pass_dir'), 'n': r['n'],
                      'dir': {str(v): {**r['dir'][v], 'D': Dd[v], 'tail_tapes': nt[v]} for v in (0, 1)},
                      'tail_dir': vt, 'tail_m': len(tp[0] | tp[1]), 'pvis': float(pvis[k])})
    res['candidates'] = cands

    # ── events: single-realization verified corrections; one row per distinct (key, a0, a1) contrast
    cache, n_ev = {}, {}
    for e in events:
        k, a0 = int(e['key']), int(e['a_bad'])
        g = e['gains']
        singles = [j for j in range(3) if g[L.flip(a0, j)] is not None and g[L.flip(a0, j)] > 1e-12]
        cons = [(L.flip(a0, j), j) for j in singles] if singles else [(int(e['a_best']), -1)]
        for a1, j in cons:
            ck = (k, a0, a1)
            if ck not in cache:
                cache[ck] = L.exact_pair(Qw, rho_w[:, k], a0, a1)
            n_ev[ck] = n_ev.get(ck, 0) + 1
    res['event_contrasts'] = [{'key': k, 'a0': a0, 'a1': a1, 'D_key': cache[(k, a0, a1)], 'n_events': n}
                              for (k, a0, a1), n in n_ev.items()]
    res['secs'] = time.time() - t0
    json.dump(L.jsonable(res), open(os.path.join(out, f'exact_{seed}.json'), 'w'))
    ke = res['ka_e']
    return (f"[X] seed={seed} max|D|(lam=1)={mx:.1e} visit |z|>1.96 share={ke['share_absz_gt_1.96']:.3f} "
            f"max|z|={ke['max_absz']:.2f} k_tapes==visits {ke['k_tapes_equal_pool_visits']} z_V0={ke['z_V0']:+.2f} "
            f"lessons={len(les)} candidates={len(cands)} events={sum(n_ev.values())} ({res['secs']:.0f}s)")


# ════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['formation', 'exact'])
    ap.add_argument('--seeds', default='51000-51023')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--fork-dir', default=None, help='retention fork points (fork_<seed>.pt, fork_<seed>.json); formation')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    seeds = seeds_of(a.seeds)
    if a.stage == 'formation':
        assert a.fork_dir is not None, '--fork-dir is required for the formation stage'
        tasks, fn = [(s, a.fork_dir, a.out) for s in seeds], task_formation
    else:
        tasks, fn = [(s, a.out) for s in seeds], task_exact
    print(f'[{a.stage}] {len(tasks)} tasks, workers={a.workers}', flush=True)
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(fn, tasks)):
            print(f'  [{i + 1}/{len(tasks)}] {msg}', flush=True)
    print(f'[done {a.stage}] {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
