# -*- coding: utf-8 -*-
"""Exact correctness of every admitted lesson of the paired memory (mem_cf) and the independent memory (mem_ind), by
dynamic programming (experiments/independent_q/exact_gain.py), the same estimand as learned_verifier/exact_value.py:
D_j = E_{first visit of key k_j} E_{a0 ~ warm}[Q(ov_j(a0)) - Q(a0)], continuation = warm policy,
initial law = build_lessons' (pAll, diabetes mixture independent of s0).
Reads seg/S3_<seed>.json (memory summaries) and seg/S3_<seed>_warm_pol.npz; writes exactD/exactD_<seed>.json.
Checks per seed: the npz policy hash equals the seg file's warm_pol_sha; the identity override (no axis set) gives
D = 0 exactly for every key (recorded as ka_identity_zero).
    python exact_value.py --run <dir> --workers 5
"""
import argparse
import json
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np


def one(args):
    seed, run = args
    from arenas.sepsis_scm.experiments.independent_q import exact_gain as E
    from arenas.sepsis_scm.experiments.independent_validation import lib as L
    from arenas.sepsis_scm import protocol as R
    r = json.load(open(os.path.join(run, 'seg', f'{L.TAG}_{seed}.json')))
    pol = np.load(os.path.join(run, 'seg', f'{L.TAG}_{seed}_warm_pol.npz'))['pol720']
    assert L.sha([pol]) == r['warm_pol_sha'], 'warm policy hash'
    env = E.SepsisSCM(lam=0.25)
    pAll = R.init_dists()[2]
    pe = E.peff(pol)
    Q, V = E.q_tables(env, pe)
    rho = E.first_visit_all(env, pe, E.init_joint(pAll))
    out = dict(seed=seed, ka_identity_zero=True)
    for nm in ('mem_cf', 'mem_ind'):
        rows = {}
        for k, m in r[nm].items():
            k = int(k)
            T = np.array(m['tgt'], dtype=np.int64)
            D, pf, _ = E.exact_override(Q, rho[:, k], pe, T)
            D0, _, _ = E.exact_override(Q, rho[:, k], pe, np.full(3, -1))
            if D0 != 0.0:
                out['ka_identity_zero'] = False
            rows[k] = dict(D=D, p_fire=pf, n_axes=int((T >= 0).sum()), eff=float(m['eff']), k_ax=m['k_ax'], tgt=m['tgt'])
        out[nm] = rows
    json.dump(E.jsonable(out), open(os.path.join(run, 'exactD', f'exactD_{seed}.json'), 'w'))
    return f"seed {seed}: cf {len(out['mem_cf'])} ind {len(out['mem_ind'])} identity-zero {out['ka_identity_zero']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--seeds', default='14000-14015')
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.run, 'exactD'), exist_ok=True)
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(min(a.workers, len(seeds))) as p:
        for msg in p.imap_unordered(one, [(s, a.run) for s in seeds]):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
