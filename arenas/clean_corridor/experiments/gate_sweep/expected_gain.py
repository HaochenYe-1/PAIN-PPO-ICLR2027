"""Analytic expected gain of a probe in the corridor (used to label admitted records as right or wrong).

exp_gain(regime, t, dv): expected return change of moving the speed by dv at step t, averaged over the
executed-speed noise, the shock time and (for regime L) the catastrophe size. Only regime L has
leverage, and only before the shock. summarize_values(cand) labels every record of a candidate pool
with this value and counts right/wrong records per key; it feeds the tolerance sweep.
"""
import os, sys
from collections import Counter
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')))
import numpy as np
from scipy.stats import norm
from arenas.clean_corridor.experiments.gate_sweep import gate_sweep as E
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, NORMAL, L, U, H

ENVC = CleanConfig()
TS = np.arange(ENVC.T // 2 - ENVC.ts_noise, ENVC.T // 2 + ENVC.ts_noise + 1)
E_RELU = 2 * (norm.pdf(ENVC.tail_m0) - norm.sf(ENVC.tail_m0))
P_TRIG = 2 * norm.sf(ENVC.tail_m0)
_XI = np.linspace(-12, 12, 480001); _W = norm.pdf(_XI); _W /= _W.sum()


def e_dve(dv):
    a = 0.5
    return float((_W * (np.clip(np.clip(a + dv, 0, 1) + ENVC.sigma_v * _XI, 0, 1)
                        - np.clip(a + ENVC.sigma_v * _XI, 0, 1))).sum())


def lev(t):
    return float(np.mean([(1.0 / s) if t < s else 0.0 for s in TS]))


def exp_gain(reg, t, dv, cond=False):
    ed = e_dve(dv)
    if reg == L:
        er = E_RELU / P_TRIG if cond else E_RELU
        return ed * (ENVC.eps_v - ENVC.K_L * er * lev(t))
    return ed * ENVC.eps_v


_CACHE = {}
def exp_gain_c(reg, t, dv, cond=False):
    k = (reg, t, round(dv, 9), cond)
    if k not in _CACHE: _CACHE[k] = exp_gain(reg, t, dv, cond)
    return _CACHE[k]


def summarize_values(cand):
    out = {}
    for k, rows in cand.items():
        cnt = Counter()
        for (dv, g, sd, reg, t, ts) in rows:
            cl = E.CLS[reg]; v = exp_gain_c(reg, t, dv); vc = exp_gain_c(reg, t, dv, cond=True)
            cnt[('ev',)] += 1; cnt[('ok', cl)] += int(v > 0); cnt[('okc', cl)] += int(vc > 0); cnt[('n', cl)] += 1
            cnt[('wrong', cl, 'slow' if dv < 0 else 'speed')] += int(v <= 0)
            cnt[('val', cl, round(v, 6))] += 1
            cnt[('near0',)] += int(abs(v) < 0.002)
        wts = np.array([r[1] for r in rows]); dvs = np.array([r[0] for r in rows])
        ldv = float((wts * dvs).sum() / max(wts.sum(), 1e-9))
        kv = float(np.mean([exp_gain_c(r[3], r[4], np.sign(ldv) * abs(r[0])) for r in rows]))
        cnt[('keys',)] += 1; cnt[('key_ok',)] += int(kv > 0); cnt[('ev_in_wrongkey',)] += len(rows) * int(kv <= 0)
        sg = np.array([np.sign(r[0]) for r in rows])
        out[k] = dict(n_seeds=len({r[2] for r in rows}), sgmean=float(sg.mean()), cnt=cnt)
    return out
