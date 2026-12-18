"""PAIN: Paired Attribution of Improvable Negatives.

A self-contained reference implementation of the correction layer that PAIN-PPO
adds to PPO: counterfactually verified corrections (three gates), a persistent
correction memory, one-sided constraints on stored states, and a relative-norm
capped gradient correction. The PPO objective, reward, critic and advantage
estimator are left unchanged.

Modules
-------
replay      counterfactual replay interface and paired gains (Section 2.2)
verify      Gate 1 (tail screening) and Gate 2 (paired verification), Section 3.1 / Appendix H
memory      Gate 3, the four record rules, authorization, strengths and weights (Appendix H)
constraint  one-sided constraints and L_P (Section 3.2)
update      the capped correction g_final = g_A + g_corr (Section 3.3)
actions     bounded residual action parameterization (Appendix H)
ppo         glue for one iteration of PAIN-PPO (Algorithm 1)
"""
from .actions import BoundedResidualMap
from .constraint import (constraint_loss, continuous_constraint_loss, continuous_psi,
                         discrete_constraint_loss, discrete_psi)
from .memory import (ConstraintSet, CorrectionMemory, Entry, MemoryConfig, Record, StatisticalAgreement,
                     agreement_score, entry_strength, forgetting_rate, statistical_agreement)
from .ppo import Decision, PainPPO, pain_ppo_step
from .replay import FunctionReplay, ReplayInterface, check_replay_consistency, paired_gains
from .update import UpdateInfo, capped_correction, compose, pain_backward
from .verify import (VerifiedCorrection, axis_probes, excess_gains, select_tail, verify_continuous,
                     verify_decision, verify_discrete)

__version__ = "1.0.0"

__all__ = [
    "BoundedResidualMap",
    "constraint_loss", "continuous_constraint_loss", "continuous_psi", "discrete_constraint_loss", "discrete_psi",
    "ConstraintSet", "CorrectionMemory", "Entry", "MemoryConfig", "Record", "StatisticalAgreement",
    "agreement_score", "entry_strength", "forgetting_rate", "statistical_agreement",
    "Decision", "PainPPO", "pain_ppo_step",
    "FunctionReplay", "ReplayInterface", "check_replay_consistency", "paired_gains",
    "UpdateInfo", "capped_correction", "compose", "pain_backward",
    "VerifiedCorrection", "axis_probes", "excess_gains", "select_tail", "verify_continuous",
    "verify_decision", "verify_discrete",
]
