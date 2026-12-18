"""Smoke test of the usage example: exact replay control and run-to-run determinism."""
import importlib
import os
import sys

import torch

EXAMPLES = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))


def _load():
    if EXAMPLES not in sys.path:
        sys.path.insert(0, EXAMPLES)
    return importlib.import_module("noisy_hazard")


def test_example_is_deterministic_and_replay_is_exact():
    ex = _load()
    torch.set_num_threads(1)
    p1, m1, _, (ok, n) = ex.train(seed=3, use_pain=True, n_updates=6, log_every=3)
    p2, m2, _, _ = ex.train(seed=3, use_pain=True, n_updates=6, log_every=3)
    assert n > 0 and ok == n
    assert ex.digest(p1) == ex.digest(p2)
    assert [r["key"] for r in m1.summary(6)] == [r["key"] for r in m2.summary(6)]
    assert len(m1) > 0


def test_example_first_update_matches_ppo_while_memory_is_empty():
    ex = _load()
    torch.set_num_threads(1)
    p_pain, _, _, _ = ex.train(seed=4, use_pain=True, n_updates=1, log_every=1)
    p_ppo, _, _, _ = ex.train(seed=4, use_pain=False, n_updates=1, log_every=1)
    for a, b in zip(p_pain.parameters(), p_ppo.parameters()):
        assert torch.equal(a, b)
