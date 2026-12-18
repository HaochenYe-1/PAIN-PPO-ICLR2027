# -*- coding: utf-8 -*-
"""Lower bound on the policy-class ceiling. Key-wise coordinate ascent over **deterministic** policies on the 144 keys
(proj) or the 720 observed states (full), evaluated on the same tapes for every candidate (common random numbers); the acceptance threshold
min_gain limits fitting to in-sample noise, and the reported number is on independent held-out tapes.
    PYTHONPATH=. python arenas/sepsis_scm/experiments/policy_class_ceiling/class_ceiling.py --seed 40000 --n-in 16000 \
        --sweeps 3 --min-gain 0.002 --out x.json
"""
import os, sys, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.getcwd())
import arenas.sepsis_scm.variants as C          # reads MED_OBS (proj / full)
import arenas.sepsis_scm.protocol as R, arenas.sepsis_scm.arms as A
from arenas.sepsis_scm.scm import SepsisSCM
from arenas.sepsis_scm.neural import NeuralPPOPain
import multiprocessing as mp

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=40000); ap.add_argument('--n-in', type=int, default=16000)
ap.add_argument('--n-out', type=int, default=8000); ap.add_argument('--sweeps', type=int, default=3)
ap.add_argument('--min-gain', type=float, default=0.002); ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--start', default='backbone', help='backbone | path to a json holding a policy matrix (start from that policy)')
ap.add_argument('--out', default='')
args = ap.parse_args()
torch.set_num_threads(1)
env = SepsisSCM(lam=0.25); pA, pB, pAll = R.init_dists()
proj = A._tables()['proj']; K = int(proj.max()) + 1
tapes = env.make_tapes(args.n_in, seed=[args.seed, 5151], lazy=True); rng = np.random.default_rng([args.seed, 5152]); s0 = rng.choice(720, size=args.n_in, p=pAll)
tapes2 = env.make_tapes(args.n_out, seed=[args.seed, 6161], lazy=True); rng = np.random.default_rng([args.seed, 6162]); s02 = rng.choice(720, size=args.n_out, p=pAll)


def evalpol(p, tp=tapes, ss=s0):
    outs = [env.rollout(t, p, start=(0, int(s))) for t, s in zip(tp, ss)]
    o = [x['outcome'] for x in outs]
    return float(np.mean([x['reward'] for x in outs])), float(np.mean([x == 'death' for x in o])), float(np.mean([x == 'discharge' for x in o]))


def keypol(actk):
    p = np.zeros((720, 8)); p[np.arange(720), actk[proj]] = 1.0; return p


def try_action(a):
    actk, k, act = a
    ak = actk.copy(); ak[k] = act; return act, evalpol(keypol(ak))[0]


if __name__ == '__main__':
    base = NeuralPPOPain(env, seed=args.seed, arm='none', lr=3e-3, arch='mlp64')
    for u in range(400): base.update(u, 256, p_init=pAll)
    _, pol = base.policy_mat()
    if args.start == 'backbone':
        start = pol
    else:
        start = np.array(json.load(open(args.start)))
    actk = np.zeros(K, dtype=int)
    for k in range(K):
        ss = np.where(proj == k)[0]; actk[k] = int(np.bincount(start[ss].argmax(1), minlength=8).argmax())
    r0 = evalpol(start); r0o = evalpol(start, tapes2, s02); cur = evalpol(keypol(actk))[0]
    print(f'seed {args.seed} obs={C.OBS} K={K}: start stochastic in {r0} out {r0o}; deterministic argmax in {cur:+.4f}', flush=True)
    vis = np.zeros(K)
    for t, s in zip(tapes[:3000], s0[:3000]):
        for st in env.rollout(t, start, start=(0, int(s)))['states'][:-1]: vis[proj[int(st)]] += 1
    order = np.argsort(-vis); hist = []
    with mp.Pool(args.workers) as pool:
        for sw in range(args.sweeps):
            t0 = time.time(); changed = 0
            for k in order:
                if vis[k] == 0: continue
                res = pool.map(try_action, [(actk, k, a) for a in range(8) if a != actk[k]])
                a_best, r_best = max(res, key=lambda x: x[1])
                if r_best > cur + args.min_gain:
                    actk[k] = a_best; cur = r_best; changed += 1
            ho = evalpol(keypol(actk), tapes2, s02); hist.append((sw, changed, cur, ho))
            print(f'  sweep {sw}: changed {changed}, in {cur:+.4f}, out {ho} ({time.time()-t0:.0f}s)', flush=True)
    out = {'seed': args.seed, 'obs': C.OBS, 'n_in': args.n_in, 'n_out': args.n_out, 'min_gain': args.min_gain,
           'start_in': r0, 'start_out': r0o, 'hist': hist, 'final_out': ho, 'actk': actk.tolist()}
    if args.out: json.dump(out, open(args.out, 'w'))
