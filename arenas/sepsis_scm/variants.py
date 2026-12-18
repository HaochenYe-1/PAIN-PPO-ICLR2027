"""Variants of the shared protocol, selected by environment variables at import time.

Import this module after setting the variables and before building agents (worker processes
started with spawn must set them too):

  MED_N_MAX        cap on verification tapes per candidate in consolidate_verified_v2 (default 1500)
  MED_OBS          'proj' (default): 144 projected observations, glucose not visible;
                   'full': the 720 observed states with 16 features (glucose visible); memory keys = observed states
  MED_SAVE_POLICY  '1': eval_family(..., label=True) also returns the final policy matrix and the memory targets
"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import arenas.sepsis_scm.arms as A
import arenas.sepsis_scm.protocol as R

N_MAX = int(os.environ.get('MED_N_MAX', '1500'))
_orig_consolidate = A.consolidate_verified_v2


def _consolidate_nmax(*a, **k):
    k['n_max'] = N_MAX
    return _orig_consolidate(*a, **k)


A.consolidate_verified_v2 = _consolidate_nmax
R.A.consolidate_verified_v2 = _consolidate_nmax        # protocol.A is the same module object

OBS = os.environ.get('MED_OBS', 'proj')                  # 'proj': upstream proj_obs (144 keys, glucose hidden); 'full': 720 observed states (glucose visible)
if OBS == 'full':
    # The upstream simulator has 720 observed states (including 5 glucose levels); only the diabetes
    # component is truly hidden. By default neural.py uses the upstream proj_obs (144 keys, glucose
    # marginalised out). Here the policy input becomes 720 states x 16 features
    # (hr 3 / sysbp 3 / o2 2 / glucose 5 / abx / vaso / vent) and memory keys are the observed states.
    # Only module-level constants are replaced.
    import arenas.sepsis_scm.neural as NB
    from sepsisSimDiabetes.State import State
    _N = 720
    _feat = np.zeros((_N, 16), np.float32)
    for _s in range(_N):
        _st = State(state_idx=_s, idx_type='obs', diabetic_idx=0)
        _f = np.zeros(16, np.float32)
        _f[_st.hr_state] = 1.0; _f[3 + _st.sysbp_state] = 1.0; _f[6 + _st.percoxyg_state] = 1.0
        _f[8 + _st.glucose_state] = 1.0
        _f[13] = _st.antibiotic_state; _f[14] = _st.vaso_state; _f[15] = _st.vent_state
        _feat[_s] = _f
    _proj = np.arange(_N, dtype=np.int32)
    A._tables()['proj'] = _proj                              # memory key = observed state (state_key reads this table)
    NB.N_PROJ, NB.N_FEAT, NB.FEAT, NB.PROJ = _N, 16, _feat, _proj
    NB.FEAT_T, NB.ONEHOT_T = torch.tensor(_feat), torch.eye(_N)
    NB.LOW_OX_KEY = _feat[:, 6] < 0.5; NB.LOW_OX_STATE = NB.LOW_OX_KEY[_proj]
    R.FEAT, R.FEAT_T, R.PROJ, R.N_PROJ = NB.FEAT, NB.FEAT_T, NB.PROJ, NB.N_PROJ   # protocol imports these names directly
    R.LOW_OX_KEY, R.LOW_OX_STATE = NB.LOW_OX_KEY, NB.LOW_OX_STATE

# Optional: store each arm's final policy matrix (720x8) with the evaluation (for offline per-key optimality checks)
if os.environ.get('MED_SAVE_POLICY', '0') == '1':
    _orig_eval_family = R.eval_family

    def _eval_family_with_policy(env, agent, p_init, seed, label=False, **kw):
        out = _orig_eval_family(env, agent, p_init, seed, label=label, **kw)
        if label:
            if os.environ.get('MED_SAVE_POLICY', '0') == '1':
                out['policy'] = np.round(agent.policy_mat()[1], 4).tolist()
            if getattr(agent, 'mem', None):
                out['mem'] = {int(k): [int(v) for v in np.asarray(m['ax_target']).tolist()] for k, m in agent.mem.items()}
        return out
    R.eval_family = _eval_family_with_policy
