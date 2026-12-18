# -*- coding: utf-8 -*-
"""Exact conditional value difference D_j of every admitted lesson of every verifier, by dynamic programming
(experiments/independent_q/exact_gain.py: exact action probabilities of the rollout sampler, backward Q tables of the
tabular SCM, forward first-visit law of each projected key under the warm policy, initial law of build_lessons).
D_j = E_{first visit of k_j} E_{a0 ~ warm}[Q(ov_j(a0)) - Q(a0)], the population quantity that the paired verification
mean estimates. Also returns z = (same-hits exact mean - D) / se as an estimand check.

For every fitted verifier the file holds 'own' (its memory) and 'exact_vec' (the exact verifier's memory of the same
seed); the exact verifier itself holds 'own'. Precision of a verifier = share of its lessons with D > 0.

    python exact_value.py --run <run dir> --seeds 40000-40015 --workers 16
"""
import argparse
import glob
import json
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np


def one(args):
    seed, run = args
    import torch
    torch.set_num_threads(1)
    from arenas.sepsis_scm.experiments.independent_q import exact_gain as E
    from arenas.sepsis_scm.experiments.learned_verifier import replay as L
    from arenas.sepsis_scm import protocol as R
    from arenas.sepsis_scm.neural import NeuralPPOPain
    env = L.SepsisSCM(lam=L.LAM)
    pAll = R.init_dists()[2]
    ck = torch.load(os.path.join(run, 'warm', f'warm_{seed}.pt'), weights_only=False)
    ag = NeuralPPOPain(env, seed=seed, arm='none', lr=3e-3, arch='mlp64')
    ag.net.load_state_dict(ck['net'])
    _, pol = ag.policy_mat()
    pe = E.peff(pol)
    Q, V = E.q_tables(env, pe)
    rho = E.first_visit_all(env, pe, E.init_joint(pAll))
    files = sorted(glob.glob(os.path.join(run, 'arms', f'*_{seed}.json')))
    D_ = {f: json.load(open(f)) for f in files}
    exact = [d for d in D_.values() if d['verifier'] == 'exact']
    out = {}
    for f in files:
        d = D_[f]
        arm = d['verifier']
        if arm == 'none':
            continue
        sets = {'own': d.get('mem', {})}
        if arm != 'exact' and exact:
            sets['exact_vec'] = exact[0]['mem']
        res = {}
        for nm, mem in sets.items():
            rows = {}
            for k, m in mem.items():
                D, pf, _ = E.exact_override(Q, rho[:, int(k)], pe, np.array(m['tgt']))
                rows[k] = dict(D=D, p_fire=pf)
            res[nm] = rows
        # estimand check against the same-hits exact means recorded by the formation scoring
        sc = (d.get('formation') or {}).get('score', {}).get('lessons', {})
        z = []
        for k, v in sc.items():
            if v['exact_se'] == v['exact_se'] and v['exact_se'] > 0:
                z.append((v['exact_mean'] - res['own'][k]['D']) / v['exact_se'])
        res['z_same_hits_vs_D'] = z
        out[arm] = res
    json.dump(out, open(os.path.join(run, 'exactD', f'exactD_{seed}.json'), 'w'))
    n = sum(len(v['own']) for v in out.values())
    return f'seed {seed}: {n} lessons scored'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--seeds', default='40000-40015')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    lo, hi = (a.seeds.split('-') + [None])[:2]
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    os.makedirs(os.path.join(a.run, 'exactD'), exist_ok=True)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(min(a.workers, len(seeds))) as p:
        for msg in p.imap_unordered(one, [(s, a.run) for s in seeds]):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
