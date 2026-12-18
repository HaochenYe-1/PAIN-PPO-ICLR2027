"""Wall-clock cost of PAIN-PPO relative to its PPO backbone in the corridor.

Runs the backbone (plain PPO, arm 'no-teach') and the final PAIN-PPO arm (V@0.25, sigma 0) on one
seed, single thread, alternating for --reps repetitions, and prints the median time per update of
each and their ratio. Both runs use the same number of updates and the same evaluation, so the
ratio of totals equals the ratio of per-update times. PAIN-PPO also needs the backbone's
validation snapshots for its shadow anchor; the line 'pain incl. backbone' adds the backbone run
to the PAIN-PPO time for readers who count that run as part of the method's cost.

Needs torch (this is the only script under recompute/ that does).

Usage
  python arenas/clean_corridor/recompute/timing.py [--seed 200] [--reps 3] [--updates 60]
"""
import os, sys, io, time, argparse, contextlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
import numpy as np, torch
from arenas.clean_corridor.clean_core import Cfg, run
from arenas.clean_corridor.pain_update import PainCfg, run_pain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=200)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--updates', type=int, default=60)
    ap.add_argument('--neval', type=int, default=6000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    T = {'ppo': [], 'pain': [], 'pain incl. backbone': []}
    for rep in range(a.reps):
        c0 = Cfg(n_updates=a.updates, seed=a.seed); c0.n_eval = a.neval
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            b, _, (sn, vc) = run('no-teach', c0, verbose=False, save_snaps=True)
        tp = time.time() - t
        c = Cfg(n_updates=a.updates, seed=a.seed); c.n_eval = a.neval
        c.eta = 0.5; c.teach_anchor = 'mu'; c.spill_w = 2.0; c.cf_noise = 0.0
        t = time.time()
        r, _ = run_pain(c, PainCfg(rho_P=0.25), base_mean=b['val_mean'], shadow_snaps=sn, base_curve=vc)
        tq = time.time() - t
        T['ppo'].append(tp); T['pain'].append(tq); T['pain incl. backbone'].append(tp + tq)
        print(f'rep {rep}: ppo {tp:.2f}s  pain {tq:.2f}s  (pain CVaR {r["cvar"]:.3f})', flush=True)
    med = {k: float(np.median(v)) for k, v in T.items()}
    for k, v in med.items():
        print(f'{k:<22} total {v:7.2f}s   per update {1000 * v / a.updates:7.1f} ms')
    print(f'ratio pain / ppo                 {med["pain"] / med["ppo"]:.3f}')
    print(f'ratio pain incl. backbone / ppo  {med["pain incl. backbone"] / med["ppo"]:.3f}')


if __name__ == '__main__':
    main()
