# -*- coding: utf-8 -*-
"""Equal-interaction backbone for the sepsis evidence-budget segment (seeds 40000-40015).

The PPO backbone continues from the shared warm start until it has used as many episodes as PAIN-PPO, replays
included: n2' = 1600 + ceil((n_cf + 112,000) / 256) updates, where n_cf is the number of counterfactual replays of
the seed's exact memory construction and 112,000 = 12,000 proposal + 100,000 verification tapes. The training loop
is the backbone branch of the learned-verifier runs (learned_verifier/run.py) line for line; only its length changes,
with extra read-only evaluations (eval_family uses its own seeded streams and does not touch the agent, so the training
trajectory is unchanged).

Tasks (outputs only under --out):
  eb:<seed>[:<n2>]   equal-budget backbone -> eb/eb_<seed>.json  (an explicit n2 is a shortened check run,
                     written to smoke/eb_<seed>.json)

Inputs: --warm-dir <dir> with warm/warm_<seed>.{pt,json} and --ref-dir <dir> with arms/exact_<seed>.json (n_cf of the
exact memory construction) and arms/none_<seed>.json (1,600-update backbone, for the prefix check); both are the
output directory of the learned-verifier experiment.

usage: python run.py --tasks eb:40000,eb:40001 --warm-dir <dir> --ref-dir <dir> --out <dir> --workers 8
"""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# protocol of the evidence-budget segment (seeds 40000+), as in learned_verifier/warm.py
LAM, NEPS, RHO, SPILL, LR, ARCH = 0.25, 256, 0.05, 5.0, 3e-3, 'mlp64'
WARM, N2, NPROP, NVER = 400, 1600, 12000, 100000
EVAL_EVERY = 50


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def _dump(fp, obj):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    tmp = fp + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(jsonable(obj), f)
    os.replace(tmp, fp)


def _setup():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from arenas.sepsis_scm import protocol as R
    from arenas.sepsis_scm.scm import SepsisSCM
    from arenas.sepsis_scm.neural import NeuralPPOPain
    return torch, R, SepsisSCM, NeuralPPOPain


def budget(seed, ref_dir):
    """n_cf of the seed's exact memory construction; tapes = protocol 12,000 + 100,000."""
    d = json.load(open(os.path.join(ref_dir, 'arms', f'exact_{seed}.json')))
    n_cf = int(d['formation']['tel']['n_cf'])
    tapes = NPROP + NVER
    pain_total = (WARM + N2) * NEPS + n_cf + tapes
    extra = int(math.ceil((n_cf + tapes) / NEPS))
    n2p = N2 + extra
    bb_total = (WARM + n2p) * NEPS
    assert bb_total >= pain_total and bb_total - pain_total < NEPS
    return dict(n_cf=n_cf, tapes=tapes, pain_total=pain_total, extra_updates=extra, n2p=n2p, bb_total=bb_total,
                overshoot=bb_total - pain_total)


def load_warm(seed, warm_dir):
    torch, R, SepsisSCM, NeuralPPOPain = _setup()
    env = SepsisSCM(lam=LAM)
    pA, pB, pAll = R.init_dists()
    fpt = os.path.join(warm_dir, 'warm', f'warm_{seed}.pt')
    ck = torch.load(fpt, weights_only=False)
    base = NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH)
    base.net.load_state_dict(ck['net'])
    base.opt.load_state_dict(ck['opt'])
    meta = json.load(open(os.path.join(warm_dir, 'warm', f'warm_{seed}.json')))
    _, pol = base.policy_mat()
    assert _h(pol) == meta['pol_hash'], 'warm policy hash mismatch'
    sha_pt = hashlib.sha256(open(fpt, 'rb').read()).hexdigest()
    return env, pAll, ck, meta['pol_hash'], sha_pt


def train_loop(seed, env, pAll, ck, n2):
    """Backbone branch of learned_verifier/run.py, n2 updates, with a 50-update evaluation curve."""
    torch, R, SepsisSCM, NeuralPPOPain = _setup()
    ag = NeuralPPOPain(env, seed=seed, arm='none', lr=LR, arch=ARCH, spill_w=0.0, rho_P=RHO)
    ag.net.load_state_dict(copy.deepcopy(ck['net']))
    ag.opt.load_state_dict(copy.deepcopy(ck['opt']))
    ag.snapshot()
    ckp, curve, label_at = {}, [], {}
    bret, bsteps, beps = [], [], []
    n_upd = 0
    for u in range(n2):
        trajs = ag.update(1000 + u, NEPS, p_init=pAll)
        n_upd += 1
        beps.append(len(trajs))
        bsteps.append(int(sum(int(t['T']) for t in trajs)))
        bret.append(float(np.mean([t['reward'] for t in trajs])))
        if (u + 1) in (400, 800, 1600):
            ckp[u + 1] = R.eval_family(env, ag, pAll, seed)['mean_return']
        if (u + 1) % EVAL_EVERY == 0 or (u + 1) == n2:
            curve.append([u + 1, ckp[u + 1] if (u + 1) in ckp else R.eval_family(env, ag, pAll, seed)['mean_return']])
        if (u + 1) == 1600 and n2 > 1600:
            label_at[1600] = R.eval_family(env, ag, pAll, seed, label=True)
    e = R.eval_family(env, ag, pAll, seed, label=True)
    n_gP = int(sum(1 for d in ag.diag if d.get('g_teach', 0) > 0))
    out = dict(eval=e, ckpt=ckp, curve=curve, label_u1600=label_at.get(1600, e if n2 == 1600 else None),
               n_updates=n_upd, n_train_eps=int(sum(beps)), n_train_steps=int(sum(bsteps)),
               batch_return=bret, batch_steps=bsteps, teach_batches=n_gP, n_diag=len(ag.diag))
    return out


def ref_none(seed, ref_dir):
    return json.load(open(os.path.join(ref_dir, 'arms', f'none_{seed}.json')))['train']


def prefix_check(tr, ref):
    """u400/u800/u1600 evals and the u1600 label eval dict equal the 1,600-update backbone bit for bit."""
    ok_ck = all(float(tr['ckpt'][k]) == float(ref['ckpt'][str(k)]) for k in (400, 800, 1600))
    lab = tr['label_u1600']
    ok_lab = lab is not None and set(lab.keys()) == set(ref['eval'].keys()) and all(
        float(lab[k]) == float(ref['eval'][k]) for k in ref['eval'])
    diffs = {str(k): float(tr['ckpt'][k]) - float(ref['ckpt'][str(k)]) for k in (400, 800, 1600)}
    return dict(ok=bool(ok_ck and ok_lab), ok_ckpt=bool(ok_ck), ok_label=bool(ok_lab), ckpt_diff=diffs)


def env_info():
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                machine=platform.machine(), system=platform.system())


# ════════════════════════════════════════════════════════════════════════════════════════════════
def task(t):
    kind, rest, a = t
    seed = int(rest[0])
    T0 = time.time()
    env, pAll, ck, ph, sha_pt = load_warm(seed, a.warm_dir)
    ref = ref_none(seed, a.ref_dir)
    if kind == 'eb':
        b = budget(seed, a.ref_dir)
        smoke = len(rest) > 1
        n2 = int(rest[1]) if smoke else b['n2p']
        tr = train_loop(seed, env, pAll, ck, n2)
        pc = prefix_check(tr, ref) if n2 >= 1600 else None
        res = dict(seed=seed, smoke=smoke, budget=b, n2=n2, warm_pol_hash=ph, warm_pt_sha256=sha_pt,
                   protocol=dict(lam=LAM, warm=WARM, n_eps=NEPS, lr=LR, arch=ARCH, eval_n=1500, eval_every=EVAL_EVERY),
                   train=tr, prefix=pc, env=env_info(), secs=time.time() - T0)
        sub = 'smoke' if smoke else 'eb'
        _dump(os.path.join(a.out, sub, f'eb_{seed}.json'), res)
        return (f"[eb] seed={seed} n2={n2} upd={tr['n_updates']} eps={tr['n_train_eps']} final={tr['eval']['mean_return']:+.4f} "
                f"prefix_ok={pc['ok'] if pc else None} ({res['secs']:.0f}s)")
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--warm-dir', required=True)
    ap.add_argument('--ref-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    tasks = []
    for s in a.tasks.split(','):
        p = s.split(':')
        tasks.append((p[0], p[1:], a))
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    print(f"[equal_budget] {len(tasks)} tasks, workers={a.workers}, start {time.strftime('%F %T')}", flush=True)
    with ctx.Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as p:
        for msg in p.imap_unordered(task, tasks):
            print(time.strftime('%H:%M:%S'), msg, flush=True)
    print(f"[equal_budget] done {time.strftime('%F %T')}", flush=True)


if __name__ == '__main__':
    main()
