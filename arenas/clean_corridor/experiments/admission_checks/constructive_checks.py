"""Corridor: the three constructive facts, measured on 200,000 tapes (seeds 7,000,000 + i).

  1  severity carries no information about the regime: P(L | severity quintile) equals the prior
  2  U has zero leverage: max |shock(w=0) - shock(w=1)| is exactly 0
  3  the sign of d shock / d w flips with the unobserved h on H tapes and never flips on L tapes

Usage
  python arenas/clean_corridor/experiments/admission_checks/constructive_checks.py OUT.json
(results/admission_checks/constructive_checks.json).
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..')))
from arenas.clean_corridor.env_clean import CleanCorridor, CleanConfig, NORMAL, L, U, H
env = CleanCorridor(CleanConfig()); c = env.cfg
N = 200_000
tapes = [env.make_tape(7_000_000 + i) for i in range(N)]
reg = np.array([tp['regime'] for tp in tapes]); rt = np.array([tp['relu_tail'] for tp in tapes])
dis = (reg != NORMAL) & (rt > 0)                                    # tapes on which a disaster fired
prior = float((reg[dis] == L).mean())
q = np.quantile(rt[dis], [0, .2, .4, .6, .8, 1.0])
post = []
for a, b in zip(q[:-1], q[1:]):
    m = dis & (rt >= a) & (rt <= b); post.append(float((reg[m] == L).mean()))
out = {'n_tapes': N, 'n_disaster': int(dis.sum()), 'prior_P_L': prior,
       'severity_quintile_edges': [float(x) for x in q], 'P_L_given_quintile': post}
uU = [abs(env.shock(tp, 0.0) - env.shock(tp, 1.0)) for tp in tapes if tp['regime'] == U][:2000]
out['U_max_abs_shock_diff_w0_w1'] = float(max(uU))
def sgn(tp): return float(np.sign(env.shock(tp, 1.0) - env.shock(tp, 0.0)))
sL = [sgn(tp) for tp in tapes if tp['regime'] == L and tp['t_shock'] > 0 and tp['relu_tail'] > 0][:3000]
sH = [sgn(tp) for tp in tapes if tp['regime'] == H and tp['t_shock'] > 0 and tp['relu_tail'] > 0]
out['L_sign_mean'] = float(np.mean(sL)); out['L_pos_neg'] = [int(sum(s > 0 for s in sL)), int(sum(s < 0 for s in sL))]
out['H_sign_mean'] = float(np.mean(sH)); out['H_pos_neg'] = [int(sum(s > 0 for s in sH)), int(sum(s < 0 for s in sH))]
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
