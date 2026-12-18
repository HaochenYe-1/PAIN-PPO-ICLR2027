"""Policy utilities: value iteration on the marginal MDP and an epsilon-greedy behaviour policy.

The diabetes component of the state is unobserved, so a policy can only read the 720 observed
states. The "physician" behaviour policy is the optimal policy of the MDP obtained by
marginalising the hidden component under its prior. This is not the POMDP optimum; it is a
stated behaviour-policy baseline.
"""
import numpy as np
from .scm import N_STATES, N_ACTIONS


def value_iteration(env, discount=0.99, tol=1e-10, max_iter=5000):
    """Value iteration on the marginal MDP. Terminal states are absorbing with V=0; reward is received on entering the next state."""
    P = env.marginal_tx()                       # (8, 720, 720)
    rvec = env.term_reward                      # (720,)
    term = env.is_term
    # Entering s' yields r(s'); no future value after termination.
    # Accelerate BLAS raises spurious divide/overflow/invalid warnings on these matmuls
    # (inputs and outputs are finite and agree with einsum to 3.3e-16), so they are silenced.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        Rsa = P @ rvec                          # (8, 720)  expected immediate reward
        Pnt = P * (~term)[None, None, :]        # terminal states have no continuation value
        V = np.zeros(N_STATES)
        for _ in range(max_iter):
            Q = Rsa + discount * (Pnt @ V)      # (8, 720)
            Vn = Q.max(axis=0)
            Vn[term] = 0.0
            if np.abs(Vn - V).max() < tol:
                V = Vn
                break
            V = Vn
        Q = Rsa + discount * (Pnt @ V)
    assert np.isfinite(V).all() and np.isfinite(Q).all()
    return V, Q.T                               # V:(720,)  Q:(720,8)


def eps_greedy(Q, eps):
    """Epsilon-greedy behaviour policy (row-stochastic matrix)."""
    pol = np.full((N_STATES, N_ACTIONS), eps / N_ACTIONS)
    pol[np.arange(N_STATES), Q.argmax(axis=1)] += 1.0 - eps
    return pol


def softmax_policy(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def uniform_policy():
    return np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS)
