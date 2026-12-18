"""Train corridor arms for one or more seeds and write one JSON file per seed.

Every seed first trains the plain-PPO backbone ('no-teach'); its per-update weights feed the shadow
anchor and its validation curve sets the mean budget of every other arm in the same file.

Usage
  python arenas/clean_corridor/launch/train.py --seeds 200 --arms 'V@0.25|0,VN@0.25|0' \
      --out-dir runs/main --name main
writes runs/main/main_200.json with keys 'no-teach', one key per arm (the arm string as given), 'meta'.

Arm strings ('|<sigma>' sets the counterfactual noise in units of eps_v * probe_d; default 0)
  PAIN-PPO (pain_update.py)
    V@<rho>|<s>          final algorithm with cap rho
    VN@<rho>|<s>         without the shadow anchor
    VT@<rho>|<s>         without tail screening (all episodes are screened)
    VX@<rho>|<s>         without the cross-tape gate (n_min 1, no direction agreement)
    VA@<rho>@<alpha>|<s> gain alpha_P on the Pain gradient
    VA@<rho>:<A>|<s>     direction-agreement threshold A
    REF, ETA:<eta>, NS:<n_scale>, SAT1, TW:<up>/<down>
                         one-at-a-time sensitivity around the final configuration (rho 0.25)
    KA, KB               known answers: empty memory / zero cap; both must equal F:snap-only bit for bit
  Component controls (controls.py; rho 0.25)
    V, sev, fema, shuf, noguard, keepall, randK, topmaxK, thin, dense, indep<n>
  Teachers on PAIN-PPO's memory (supervised.py)
    C:supA16, C:fema-style
  Baselines (clean_core.run)
    F:snap-only, F:cvar-ppo, F:supervised
Environments (--env): D default; B binding (K_L 90, shock at step 19); M mixed regimes;
BM both; X<share> exogenous share of catastrophes (e.g. X0.5).
"""
import os, sys, io, json, argparse, contextlib, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
from arenas.clean_corridor.clean_core import Cfg, run
from arenas.clean_corridor.env_clean import CleanConfig
from arenas.clean_corridor.pain_update import PainCfg, run_pain
from arenas.clean_corridor.controls import run_control
from arenas.clean_corridor.supervised import run_supervised

RHO = 0.25
CONTROLS = ('V', 'sev', 'fema', 'shuf', 'noguard', 'keepall', 'randK', 'topmaxK', 'thin', 'dense')


def env_cfg_of(name):
    if name == 'D': return None
    if name == 'B': return CleanConfig(K_L=90.0, ts_fixed=19)
    if name == 'M': return CleanConfig(regime_probs=(0.55, 0.15, 0.075, 0.225))
    if name == 'BM': return CleanConfig(K_L=90.0, ts_fixed=19, regime_probs=(0.55, 0.15, 0.075, 0.225))
    if name.startswith('X'):
        exo = float(name[1:]); DIS = 0.45
        pL = DIS * (1 - exo); pU = pH = DIS * exo / 2.0
        return CleanConfig(regime_probs=(1 - pL - pU - pH, pL, pU, pH))
    raise KeyError(name)


def pain_spec(arm):
    """PAIN-PPO arm -> (PainCfg, Cfg overrides)."""
    if arm.startswith('VN@'):
        return PainCfg(rho_P=float(arm[3:])), dict(spill_w=0.0)
    if arm.startswith('VT@'):
        return PainCfg(rho_P=float(arm[3:])), dict(q_tail=1.0)
    if arm.startswith('VX@'):
        return PainCfg(rho_P=float(arm[3:]), n_min=1), dict(dir_agree=0.0)
    if arm.startswith('VA@') and ':' in arm:
        rho, a = arm[3:].split(':')
        return PainCfg(rho_P=float(rho)), dict(dir_agree=float(a))
    if arm.startswith('VA@'):
        rho, alpha = arm[3:].split('@')
        return PainCfg(rho_P=float(rho), alpha_P=float(alpha)), {}
    if arm.startswith('V@'):
        return PainCfg(rho_P=float(arm[2:])), {}
    if arm == 'REF':
        return PainCfg(rho_P=RHO), {}
    if arm.startswith('ETA:'):
        x = float(arm[4:]); return PainCfg(rho_P=RHO, eta=x), {}
    if arm.startswith('NS:'):
        x = float(arm[3:]); return PainCfg(rho_P=RHO, n_scale=x), {}
    if arm == 'SAT1':
        return PainCfg(rho_P=RHO, sat_one=True), {}
    if arm.startswith('TW:'):
        up, dn = (float(v) for v in arm[3:].split('/')); return PainCfg(rho_P=RHO, tw_up=up, tw_down=dn), {}
    if arm == 'KB':
        return PainCfg(rho_P=0.0), dict(spill_w=0.0)
    if arm == 'KA':
        return PainCfg(rho_P=0.5, force_empty=True), dict(spill_w=0.0)
    raise KeyError(arm)


def control_spec(arm):
    """Control arm -> (admission rule, PainCfg, Cfg overrides)."""
    if arm == 'V':
        return 'pain', PainCfg(rho_P=RHO), {}
    if arm == 'keepall':
        return arm, PainCfg(rho_P=RHO, n_min=1), dict(dir_agree=0.0)
    if arm == 'noguard':
        return arm, PainCfg(rho_P=RHO, n_min=1, n_scale=1e-9), dict(dir_agree=0.0)
    if arm in CONTROLS or arm.startswith('indep'):
        return arm, PainCfg(rho_P=RHO), {}
    raise KeyError(arm)


def base_cfg(seed, neval, nupd, sigma):
    c = Cfg(n_updates=nupd, seed=seed); c.n_eval = neval
    c.eta = 0.5; c.teach_anchor = 'mu'; c.spill_w = 2.0; c.cf_noise = sigma
    return c


def apply(c, over):
    for k, v in over.items():
        if not hasattr(c, k): raise KeyError(k)
        setattr(c, k, v)


def run_arm(job, seed, neval, nupd, ecfg, b, sn, vc):
    arm, sigma = (job.split('|')[0], float(job.split('|')[1])) if '|' in job else (job, 0.0)
    c = base_cfg(seed, neval, nupd, sigma)
    kw = dict(base_mean=b['val_mean'], shadow_snaps=sn, base_curve=vc)
    if arm.startswith('F:'):
        fa = arm[2:]
        c.spill_w = (0.0 if fa in ('snap-only', 'cvar-ppo') else 2.0)
        if fa == 'cvar-ppo': c.cvar_lam = 0.1; c.cvar_q = 0.20
        with contextlib.redirect_stdout(io.StringIO()):
            r, _ = run(fa, c, verbose=False, env_cfg=ecfg, **kw)
        r['spill_w'] = c.spill_w
        return r
    if arm.startswith('C:'):
        if ecfg is not None: raise ValueError('teachers run in the default environment only')
        r = run_supervised(arm[2:], c, n_min=2, **kw)
        r['spill_w'] = c.spill_w
        if r['exec']['count'] == 0: r['VOID'] = 'teaching never applied'
        return r
    if arm in CONTROLS or arm.startswith('indep'):
        adm, pcfg, over = control_spec(arm)
        apply(c, over)
        r, _ = run_control(c, pcfg, adm, env_cfg=ecfg, **kw)
    else:
        pcfg, over = pain_spec(arm)
        apply(c, over)
        r, _ = run_pain(c, pcfg, env_cfg=ecfg, **kw)
    r['cfg_overrides'] = over; r['spill_w'] = c.spill_w; r['q_tail'] = c.q_tail; r['dir_agree'] = c.dir_agree
    if r['exec']['count'] == 0 and arm not in ('KA', 'KB'):
        r['VOID'] = 'correction never applied'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', required=True, help='comma-separated seeds or ranges, e.g. 200-239')
    ap.add_argument('--arms', required=True, help='comma-separated arm strings')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--name', required=True, help='file prefix: <out-dir>/<name>_<seed>.json')
    ap.add_argument('--env', default='D')
    ap.add_argument('--neval', type=int, default=6000, help='evaluation tapes')
    ap.add_argument('--updates', type=int, default=60, help='PPO updates')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ecfg = env_cfg_of(a.env)
    jobs = a.arms.split(',')
    seeds = []
    for x in a.seeds.split(','):
        lo, _, hi = x.partition('-')
        seeds += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    for s in seeds:
        t0 = time.time(); out = {}
        c0 = Cfg(n_updates=a.updates, seed=s); c0.n_eval = a.neval
        with contextlib.redirect_stdout(io.StringIO()):
            b, _, (sn, vc) = run('no-teach', c0, verbose=False, env_cfg=ecfg, save_snaps=True)
        out['no-teach'] = b
        for job in jobs:
            t1 = time.time()
            r = run_arm(job, s, a.neval, a.updates, ecfg, b, sn, vc)
            r['secs'] = time.time() - t1
            out[job] = r
        out['meta'] = dict(seed=s, env=a.env, arms=a.arms, neval=a.neval, updates=a.updates, secs=time.time() - t0)
        path = os.path.join(a.out_dir, f'{a.name}_{s}.json')
        json.dump(out, open(path, 'w'), default=float)
        void = [j for j in jobs if out[j].get('VOID')]
        print(f'seed {s}: {len(jobs)} arms, {time.time() - t0:.0f}s -> {path}' + (f' | never applied: {void}' if void else ''), flush=True)


if __name__ == '__main__':
    main()
