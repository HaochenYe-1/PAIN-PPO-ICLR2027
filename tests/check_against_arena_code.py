"""Numerical equivalence of the reference ``pain`` package and the arena code of this repository.

This script is not collected by pytest. Run it from any directory::

    python tests/check_against_arena_code.py [--maze-upstream DIR] [--perturb rho|eta|z]

It imports the arena code from ``arenas/`` of this repository, gives the arena
and the reference implementation the same synthetic inputs, and prints the
largest absolute difference of every compared quantity. Tolerance 0 means
bit-for-bit equality is required; a relative tolerance is used only where an
arena rescales a float32 vector in a different but equivalent order. Only the
parts that an arena and the paper's specification share are compared. Nothing
is written next to the arena code: bytecode writing is turned off, and helper
files go to a temporary directory that is removed at the end.

An arena whose dependencies are missing is skipped with a one-line message. The
Guarded Maze runs inside the upstream code built by
``arenas/guarded_maze/setup_rcap.sh`` (default location
``arenas/guarded_maze/rcap``; another location can be given with
``--maze-upstream``) and needs the packages pinned in
``arenas/guarded_maze/requirements_maze.txt``.

Negative control: ``--perturb rho`` (or ``eta``, ``z``) multiplies that setting
of the reference by 1.1. Every check that depends on it must then fail and every
other check must pass; the script reports whether this holds.

Configurations compared (the final configuration of each arena):

* Clean Corridor (``arenas/clean_corridor/pain_update.py``): ``PainCfg``
  defaults (``rho_P = 0.25``, ``eta = 0.5``, ``alpha_P = 1000``, ``n_min = 2``,
  ``n_scale = 2``), mean-budget throttle at 1, no shadow anchor
  (``spill_w = 0``). ``pain_terms`` (one-sided constraint), ``pain_update``
  (capped composition, global clip 1.0), and ``build_memory`` on records for
  which its rule and the paper's coincide (one record per tape, one direction
  per key).
* Sepsis simulator (``arenas/sepsis_scm``): ``NeuralPPOPain`` with
  ``rho_P = 0.05``, ``eta_teach = 0.5``, ``alpha_teach = 1000`` and no snapshot
  KL anchor (``spill_w = 0``): ``_teach_grad``, ``_arbitrate``, the full
  ``update`` step, and the statistical admission gate of
  ``arms.consolidate_verified_v2``.
* Guarded Maze (``arenas/guarded_maze/src``): ``PainPPO`` with
  ``config/policy/PainPPO.yaml`` (``rho_P = 1``, ``eta = 0.5``,
  ``alpha_teach = 1000``, ``max_grad_norm = 1``) on the upstream environment,
  rollout memory, advantage estimate and PPO loss: ``capped_correction``, the
  one-sided constraint of ``optimize_model``, the full ``optimize_model`` step
  with and without a teaching set, and the same step through
  ``retention_hooks.RetentionHooks`` as ``main_ret.py`` installs it (no fork
  variables set).

Not compared: gates 1 and 2 of the memory refresh (tail selection, the paired
replays and their excess gains; ``pain.verify`` and ``pain.replay``) in every
arena; of gate 3, everything except the corridor's ``build_memory`` and the
sepsis statistical admission gate listed above (the memory refresh of the
Guarded Maze is not compared at all); the Guarded Maze fork protocol; the
corridor's shadow anchor and throttle, and its normalization of the Pain loss,
which divides by the weight of all memory entries, pending and demoted ones
included (here the denominator is the weight of the entries passed in; see
``arenas/clean_corridor/README.md``); the sepsis snapshot KL anchor;
``build_memory`` on records where the corridor rule and the paper's differ.
"""
from __future__ import annotations

import argparse
import filecmp
import importlib
import importlib.util
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import traceback
import warnings
from types import SimpleNamespace

import numpy as np
import torch

sys.dont_write_bytecode = True      # no bytecode next to the arena code or the package
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from pain import (CorrectionMemory, MemoryConfig, Record, compose, constraint_loss, continuous_psi,
                  discrete_psi, entry_strength, pain_backward, statistical_agreement)

CORRIDOR = "arenas/clean_corridor/pain_update.py"
SEPSIS = "arenas/sepsis_scm"
MAZE_SRC = "arenas/guarded_maze/src"
MAZE_UPSTREAM = "arenas/guarded_maze/rcap"
FORK_VARS = ("FORK_AT", "FORK_BACKBONE", "FORK_PAIN", "FORK_RHO", "FORK_ETA_NEW", "SNAP_DIR", "SNAP_FORK")

RESULTS = []        # (arena, item, max abs diff, tolerance, passed, reference settings the check depends on)
PERTURB = {"rho": 1.0, "eta": 1.0, "z": 1.0}


def rho_(x):
    """The reference's cap ``rho_P`` (changed only by the negative control)."""
    return x * PERTURB["rho"]


def eta_(x=0.5):
    """The reference's margin ``eta`` (changed only by the negative control)."""
    return x * PERTURB["eta"]


def z_(x=1.645):
    """The reference's ``z`` of the statistical gate (changed only by the negative control)."""
    return x * PERTURB["z"]


class Missing(Exception):
    """An arena dependency is not available; the arena is skipped."""


# ----------------------------------------------------------------------------- utilities
def _flat(xs):
    if isinstance(xs, torch.Tensor):
        return xs.detach().reshape(-1).double()
    return torch.cat([x.detach().reshape(-1).double() for x in xs])


def record(arena, item, a, b, tol, relative=False, uses=()):
    """Compare ``a`` (reference) with ``b`` (arena). With ``relative=True`` the tolerance
    applies to max|a - b| / max|a| (float32 rounding of a rescaled vector)."""
    fa, fb = _flat(a), _flat(b)
    diff = float((fa - fb).abs().max()) if fa.numel() else 0.0
    scale = float(fa.abs().max()) if fa.numel() else 0.0
    rel = diff / scale if scale > 0 else diff
    ok = fa.shape == fb.shape and (rel if relative else diff) <= tol
    RESULTS.append((arena, item, diff, tol, ok, tuple(uses)))
    kind = "relative " if relative else ""
    print(f"  [{'PASS' if ok else 'FAIL'}] {item}: max|diff| = {diff:.3e}, relative {rel:.1e} "
          f"({kind}tolerance {tol:.0e})")


def record_draws(arena, item, pairs, tol, relative=False, uses=()):
    """Several (reference, arena) pairs: report the worst absolute and the worst relative difference."""
    absd, reld = 0.0, 0.0
    for ref, out in pairs:
        d = float((_flat(ref) - _flat(out)).abs().max())
        m = float(_flat(ref).abs().max())
        absd, reld = max(absd, d), max(reld, d / m if m > 0 else d)
    ok = (reld if relative else absd) <= tol
    RESULTS.append((arena, item, absd, tol, ok, tuple(uses)))
    kind = "relative " if relative else ""
    print(f"  [{'PASS' if ok else 'FAIL'}] {item}: max|diff| = {absd:.3e}, relative {reld:.1e} "
          f"({kind}tolerance {tol:.0e})")


def record_bool(arena, item, ok, detail, uses=()):
    RESULTS.append((arena, item, 0.0 if ok else float("nan"), 0.0, bool(ok), tuple(uses)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {item}: {detail}")


def note(text):
    print(f"  [info] {text}")


class RecordingOptimizer:
    """Stands in for the arena optimizer: records the gradients it would apply, never moves parameters."""

    def __init__(self, params):
        self.params = list(params)
        self.steps = []

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps.append([p.grad.detach().clone() for p in self.params])


class ClipRecorder:
    """Records the gradients just before every call of ``clip_grad_norm_``."""

    def __init__(self):
        self.calls = []
        self._orig = None

    def __enter__(self):
        self._orig = torch.nn.utils.clip_grad_norm_
        orig = self._orig

        def wrapped(parameters, max_norm, *a, **k):
            ps = list(parameters)
            self.calls.append([p.grad.detach().clone() for p in ps if p.grad is not None])
            return orig(ps, max_norm, *a, **k)

        torch.nn.utils.clip_grad_norm_ = wrapped
        return self

    def __exit__(self, *exc):
        torch.nn.utils.clip_grad_norm_ = self._orig
        return False


def grads_of(params):
    return [p.grad.detach().clone() for p in params]


def import_or_missing(name):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise Missing(exc.name or str(exc)) from None


# ----------------------------------------------------------------------------- corridor
def corridor_ts(n_entries, per_entry, dyadic, seed):
    g = torch.Generator().manual_seed(seed)
    J = torch.repeat_interleave(torch.arange(n_entries), torch.as_tensor(per_entry))
    n = int(J.numel())
    O = torch.randn(n, 6, generator=g)
    mu0 = torch.rand(n, generator=g) * 0.8 + 0.1
    sign = torch.where(torch.rand(n_entries, generator=g) < 0.5, -1.0, 1.0)
    dv = (sign * (0.05 + 0.35 * torch.rand(n_entries, generator=g)))[J]
    tgt = torch.clamp(mu0 + dv, 0.0, 1.0)
    d = tgt - mu0
    if dyadic:
        w = torch.randint(1, 16, (n_entries,), generator=g).float() / 16.0
    else:
        w = 0.05 + 0.9 * torch.rand(n_entries, generator=g)
    den = float(sum(float(x) for x in w))
    ts = dict(O=O, J=J, absd=d.abs(), sgn=torch.sign(d), mu0=mu0, n_entries=n_entries, w_auth=w, n_states=n,
              Rconf=torch.ones(n_entries), kreg=torch.zeros(n_entries, dtype=torch.long),
              kn=torch.full((n_entries,), 2, dtype=torch.long), lev=torch.zeros(n, dtype=torch.bool))
    cnt = torch.bincount(J, minlength=n_entries).float()
    row_w = w[J] / cnt[J]
    return ts, tgt, row_w, den


def corridor_ppo_loss(policy, trs, cfg):
    """The corridor's PPO loss (same expression as its update), rebuilt here as the caller's PPO loss."""
    O = torch.as_tensor(np.concatenate([tr["obs"] for tr in trs]), dtype=torch.float32)
    A = torch.as_tensor(np.concatenate([tr["act"] for tr in trs]), dtype=torch.float32)
    R = np.concatenate([np.full(len(tr["rew"]), tr["IS"], np.float32) for tr in trs])
    Rt = torch.as_tensor(R, dtype=torch.float32)
    with torch.no_grad():
        oldlp = policy.dist(O).log_prob(A).sum(-1)
        base = policy.v(O).squeeze(-1)
    adv = Rt - base
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    d = policy.dist(O)
    lp = d.log_prob(A).sum(-1)
    ratio = (lp - oldlp).exp()
    loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
    loss = loss - cfg.ent * d.entropy().sum(-1).mean()
    loss = loss + ((policy.v(O).squeeze(-1) - Rt) ** 2).mean() * 0.5
    return loss


def load_corridor():
    if not os.path.isfile(os.path.join(ROOT, CORRIDOR)):
        raise Missing(CORRIDOR)
    return SimpleNamespace(pu=import_or_missing("arenas.clean_corridor.pain_update"),
                           core=import_or_missing("arenas.clean_corridor.clean_core"),
                           env=import_or_missing("arenas.clean_corridor.env_clean"))


def check_corridor(m, tmp):
    pu, core = m.pu, m.core
    pc = pu.PainCfg()
    final = (pc.rho_P, pc.eta, pc.alpha_P, pc.n_min, pc.n_scale)
    record_bool("corridor", "final configuration: PainCfg defaults (rho_P, eta, alpha_P, n_min, n_scale)",
                final == (rho_(0.25), eta_(0.5), 1000.0, 2, 2.0), f"{final}", uses=("rho", "eta"))
    cfg = core.Cfg(epochs=1, spill_w=0.0)

    torch.manual_seed(0)
    policy = core.Policy()
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(0.5 * torch.randn_like(p))
    names = [n for n, _ in policy.named_parameters()]
    params = list(policy.parameters())
    actor = [p for n, p in zip(names, params) if not n.startswith("v.")]
    critic = [p for n, p in zip(names, params) if n.startswith("v.")]

    # (1) constraint values and L_P
    for label, per, dyadic, tol in (("one state per entry, dyadic weights", [1] * 12, True, 0.0),
                                    ("one state per entry, random weights", [1] * 12, False, 1e-7),
                                    ("several states per entry", [1, 3, 2, 4, 1, 2, 5, 1], False, 1e-7)):
        ts, tgt, row_w, den = corridor_ts(len(per), per, dyadic, seed=len(per) + int(dyadic))
        z, psi, hinge, _, cnt, lp_arena = pu.pain_terms(policy, ts, pc, den)
        psi_ref = continuous_psi(z.detach()[:, None], ts["mu0"][:, None], tgt[:, None], eta_(0.5))
        lp_ref = constraint_loss(psi_ref, row_w)
        record("corridor", f"psi ({label})", psi_ref, psi, 0.0, uses=("eta",))
        record("corridor", f"L_P ({label})", lp_ref, lp_arena, tol, uses=("eta",))

    # (2) pain_update: composed gradient before and after the global clip
    rng = np.random.default_rng(1)
    trs = [dict(obs=rng.normal(size=(10, 6)).astype(np.float32), act=rng.random((10, 2)).astype(np.float32),
                rew=np.zeros(10, np.float32), IS=float(rng.normal() * 10)) for _ in range(8)]

    def arena_step(ts, den, pcfg):
        opt = RecordingOptimizer(params)
        tel = dict(steps=[])
        with ClipRecorder() as rec:
            pu.pain_update(policy, opt, trs, cfg, pcfg, ts, 1.0, None, den, tel)
        return rec.calls[0], opt.steps[0], tel

    def ref_step(ts, tgt, row_w, alpha, rho, empty=False):
        for p in params:
            p.grad = None
        loss_a = corridor_ppo_loss(policy, trs, cfg)
        lp = None
        if not empty:
            z = torch.sigmoid(policy.mu(policy.body(ts["O"])))[:, :1]
            lp = constraint_loss(continuous_psi(z, ts["mu0"][:, None], tgt[:, None], eta_(0.5)), row_w)
        info = pain_backward(loss_a, lp, actor, alpha=alpha, rho=rho_(rho), other_params=critic)
        pre = grads_of(params)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return pre, grads_of(params), info

    # empty memory: the arena's plain PPO branch
    pre_a, post_a, _ = arena_step(None, 0.0, pc)
    pre_r, post_r, _ = ref_step(None, None, None, 1000.0, 0.25, empty=True)
    record("corridor", "empty memory: gradient before clip (plain PPO branch)", pre_r, pre_a, 0.0)
    record("corridor", "empty memory: gradient after clip", post_r, post_a, 0.0)

    for label, per, dyadic, alpha, tol in (("cap binds, dyadic weights", [1] * 12, True, 1000.0, 0.0),
                                           ("cap binds, random weights", [1] * 12, False, 1000.0, 1e-6),
                                           ("cap binds, several states per entry", [1, 3, 2, 4, 1, 2, 5, 1], False,
                                            1000.0, 1e-6),
                                           ("cap does not bind", [1] * 12, True, 1e-4, 0.0)):
        ts, tgt, row_w, den = corridor_ts(len(per), per, dyadic, seed=7 + len(per) + int(dyadic))
        pre_a, post_a, tel = arena_step(ts, den, pu.PainCfg(alpha_P=alpha))
        pre_r, post_r, info = ref_step(ts, tgt, row_w, alpha, 0.25)
        s = tel["steps"][0]
        uses = ("rho", "eta") if s["bind"] else ("eta",)
        record("corridor", f"g_final before clip ({label}; binds={bool(s['bind'])})", pre_r, pre_a, tol,
               relative=tol > 0, uses=uses)
        record("corridor", f"g_final after clip ({label})", post_r, post_a, tol, relative=tol > 0, uses=uses)
        record("corridor", f"||g_A||, ||g_P||, ||g_corr|| ({label})",
               torch.tensor([info.ppo_norm, info.pain_norm, info.correction_norm], dtype=torch.float64),
               torch.tensor([s["gA"], s["gP"], s["gcorr"]], dtype=torch.float64), max(tol, 1e-9) * 10, uses=uses)

    # (3) build_memory on the records for which the corridor's rule and the paper's coincide:
    #     one record per tape, all records of a key with the same sign.
    env = m.env.CleanCorridor(m.env.CleanConfig())
    nf = cfg.noise_mult * env.cfg.eps_v * cfg.probe_d
    s_P = env.cfg.eps_v * cfg.probe_d
    rng = np.random.default_rng(5)
    cand = {}
    for k in range(40):
        n_t = int(rng.integers(1, 6))
        sgn = cfg.probe_d if rng.random() < 0.5 else -cfg.probe_d
        cand[("key", k)] = [(sgn, float(nf + rng.exponential(0.3)), 1000 * k + i, 0) for i in range(n_t)]
    mem_a = pu.build_memory(cand, nf, cfg, pc, env)
    mem_r = CorrectionMemory(MemoryConfig(n_min=2, a_min=0.7, n_directions=2, n_scale=2.0),
                             key_fn=lambda s: s, discrete=False)
    for key, rows in cand.items():
        for dv, g, sd, _ in rows:
            mem_r.observe(Record(state=key, realization=sd, factual=np.array([0.5]), target=np.array([0.5 + dv]),
                                 strength=1.0 - math.exp(-max(0.0, g - nf) / s_P), gain=g), u=0)
    keys = list(cand)
    record("corridor", "build_memory: n_j", torch.tensor([mem_r[k].n for k in keys], dtype=torch.float64),
           torch.tensor([mem_a[k]["n"] for k in keys], dtype=torch.float64), 0.0)
    record("corridor", "build_memory: P_j", torch.tensor([mem_r.strength(mem_r[k]) for k in keys]),
           torch.tensor([mem_a[k]["P"] for k in keys]), 1e-12)
    record("corridor", "build_memory: authorized",
           torch.tensor([float(mem_r.is_authorized(mem_r[k])) for k in keys]),
           torch.tensor([float(mem_a[k]["authorized"]) for k in keys]), 0.0)
    record("corridor", "build_memory: corrective displacement",
           torch.tensor([float((mem_r[k].target - mem_r[k].factual)[0]) for k in keys]),
           torch.tensor([mem_a[k]["dv"] for k in keys]), 1e-12)


# ----------------------------------------------------------------------------- sepsis
def load_sepsis():
    if not os.path.isfile(os.path.join(ROOT, SEPSIS, "neural.py")):
        raise Missing(f"{SEPSIS}/neural.py")
    return SimpleNamespace(neural=import_or_missing("arenas.sepsis_scm.neural"),
                           arms=import_or_missing("arenas.sepsis_scm.arms"),
                           scm=import_or_missing("arenas.sepsis_scm.scm"))


def check_sepsis(m, tmp):
    neural, arms = m.neural, m.arms
    BITS, N_ACT = arms.BITS, neural.N_ACTIONS
    d0 = neural.NeuralPPOPain(env=None)
    final = (d0.rho_P, d0.eta_teach, d0.alpha_teach)
    record_bool("sepsis", "final configuration: NeuralPPOPain defaults (rho_P, eta_teach, alpha_teach)",
                final == (rho_(0.05), eta_(0.5), 1000.0), f"{final}", uses=("rho", "eta"))

    torch.manual_seed(0)
    ag = neural.NeuralPPOPain(env=None, seed=0, arm="pain", rho_P=0.05, alpha_teach=1000.0, spill_w=0.0,
                              teach_on=True, eta_teach=0.5, epochs=1)
    with torch.no_grad():
        for p in ag.net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    rng = np.random.default_rng(6)
    mem = {}
    for k in rng.choice(neural.N_PROJ, size=20, replace=False):
        t = np.full(3, -1, np.int8)
        axes = rng.choice(3, size=int(rng.integers(1, 3)), replace=False)
        t[axes] = rng.integers(0, 2, size=axes.size)
        rel = float(rng.uniform(0.0, 1.0))
        mem[int(k)] = {"ax_target": t, "rel": rel, "weight": float(rng.uniform(0.1, 1.0))}
    for k, rel in zip(list(mem)[:2], (0.01, 0.04)):          # below the arena's evidence filter (0.05)
        mem[k]["rel"] = rel
    ag.mem = mem
    rows, masks, w = [], [], []
    for k, e in mem.items():                    # the authorized entries and their verified action sets S_j
        t = e["ax_target"]
        ok = np.array([np.all(BITS[a][t >= 0] == t[t >= 0]) for a in range(N_ACT)])
        if ok.all() or not ok.any() or e["rel"] <= ag.use_thresh:
            continue
        rows.append(k)
        masks.append(ok)
        w.append(e["weight"])
    note(f"{len(rows)} of {len(mem)} synthetic entries teach (the others fail the arena's evidence filter)")
    params = list(ag.net.parameters())

    def ref_pain_loss():
        logits, _ = ag.net(ag.X[torch.tensor(rows)])
        probs = torch.softmax(logits, -1)
        M = torch.tensor(np.array(masks))
        psi = discrete_psi(probs, M, eta_(0.5))
        return constraint_loss(psi, torch.tensor(w, dtype=torch.float32)), (probs * M).sum(-1)

    # (1) teaching gradient g_P
    gp_arena = ag._teach_grad()
    lp, p_set = ref_pain_loss()
    gp_ref = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1)
                        for x, p in zip(torch.autograd.grad(lp, params, allow_unused=True), params)])
    record("sepsis", "g_P of _teach_grad (one-sided set constraint, weighted)", gp_ref, gp_arena, 1e-6,
           relative=True, uses=("eta",))
    record("sepsis", "mean p(S_j) on the taught states", torch.tensor([float(p_set.detach().mean())]),
           torch.tensor([ag._last_pS]), 0.0)

    # (2) _arbitrate against Eq. (4)
    g = torch.Generator().manual_seed(7)
    for label, alpha, tol, uses in (("cap binds", 1000.0, 1e-6, ("rho",)), ("cap does not bind", 1e-7, 0.0, ())):
        pairs = []
        ag.alpha_teach = alpha
        for _ in range(50):
            ga = torch.randn(gp_arena.numel(), generator=g) * float(torch.rand(1, generator=g))
            gp = torch.randn(gp_arena.numel(), generator=g) * float(torch.rand(1, generator=g))
            out, _ = ag._arbitrate(ga, gp)
            ref, _ = compose(ga, gp, alpha, rho_(0.05))
            pairs.append((ref, out))
        record_draws("sepsis", f"_arbitrate vs Eq. (4), 50 random draws ({label})", pairs, tol,
                     relative=tol > 0, uses=uses)
    ag.alpha_teach = 1000.0
    ga = torch.randn(gp_arena.numel(), generator=g)
    out, _ = ag._arbitrate(ga, None)
    record("sepsis", "_arbitrate with no memory returns g_A", ga, out, 0.0)

    # (3) the full update step (one epoch) against pain_backward
    trajs = []
    for _ in range(30):
        T = int(rng.integers(3, 12))
        trajs.append({"states": rng.integers(0, m.scm.N_STATES, T + 1).astype(np.int32),
                      "actions": rng.integers(0, N_ACT, T).astype(np.int8),
                      "reward": float(rng.choice([-1.0, 0.0, 1.0]))})

    def arena_update(memory):
        ag.mem = memory
        ag.opt = RecordingOptimizer(params)
        ag.collect = lambda n_eps, batch_id, p_init=None: (None, trajs, None)
        with ClipRecorder() as rec:
            ag.update(0, len(trajs))
        return rec.calls[0], ag.opt.steps[0]

    def ref_update(use_pain):
        S = torch.tensor([int(neural.PROJ[int(tr["states"][t])]) for tr in trajs for t in range(len(tr["actions"]))])
        Ac = torch.tensor([int(tr["actions"][t]) for tr in trajs for t in range(len(tr["actions"]))])
        R = torch.tensor([tr["reward"] for tr in trajs for _ in range(len(tr["actions"]))], dtype=torch.float32)
        X = ag.X[S]
        with torch.no_grad():
            logp0 = torch.log_softmax(ag.net(X)[0], -1)[torch.arange(len(S)), Ac]
        for p in params:
            p.grad = None
        lp_ = ref_pain_loss()[0] if use_pain else None
        logits, v = ag.net(X)
        logp = torch.log_softmax(logits, -1)[torch.arange(len(S)), Ac]
        adv = R - v.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = torch.exp(logp - logp0)
        l_pi = -torch.min(ratio * adv, torch.clamp(ratio, 1 - ag.clip, 1 + ag.clip) * adv).mean()
        l_v = torch.nn.functional.mse_loss(v, R)
        ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
        loss = l_pi + 0.5 * l_v - ag.ent * ent
        info = pain_backward(loss, lp_, params, alpha=1000.0, rho=rho_(0.05))
        pre = grads_of(params)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return pre, grads_of(params), info

    pre_a, post_a = arena_update({})
    pre_r, post_r, _ = ref_update(False)
    record("sepsis", "update with empty memory: gradient before clip", pre_r, pre_a, 0.0)
    record("sepsis", "update with empty memory: gradient after clip", post_r, post_a, 0.0)
    pre_a, post_a = arena_update(mem)
    pre_r, post_r, info = ref_update(True)
    record("sepsis", f"update g_final before clip (rho_P = 0.05; binds={info.cap_binding})", pre_r, pre_a, 1e-6,
           relative=True, uses=("rho", "eta"))
    record("sepsis", "update g_final after clip", post_r, post_a, 1e-6, relative=True, uses=("rho", "eta"))

    # (4) statistical admission gate of consolidate_verified_v2 (n >= 40, one-sided 95% bound)
    class ReplayStub:
        def rollout(self, tape, pol, force_t=None, force_a=None, start=None):
            return {"reward": tape["d"]}

    agree, total, n_pass_a, n_pass_r, strength_diff = 0, 0, 0, 0, 0.0
    a_pol = 0                                        # bit of axis 0 is 0, so the target value 1 always changes the action
    for _ in range(600):
        n = int(rng.integers(2, 400))
        p_fire = float(rng.uniform(0.02, 1.0))
        mu = float(rng.normal(0.0, 0.3))
        d = np.where(rng.random(n) < p_fire, np.sign(rng.normal(mu, 1.0, n)), 0.0)
        vtapes = [{"d": float(x)} for x in d]
        vtrajs = [{"actions": np.array([a_pol], np.int8), "reward": 0.0} for _ in range(n)]
        vindex = {7: [(i, 0, 0) for i in range(n)]}
        mem_v2, _ = arms.consolidate_verified_v2([(7, 0)], ReplayStub(), vtapes, vtrajs, vindex, None,
                                                 n_max=4000, z=1.645, min_n=40)
        pass_a = 7 in mem_v2 and int(mem_v2[7]["ax_target"][0]) == 1
        pass_r = n >= 40 and statistical_agreement(d, z_(1.645)).passed
        agree += int(pass_a == pass_r)
        total += 1
        n_pass_a += int(pass_a)
        n_pass_r += int(pass_r)
        if pass_a and pass_r:
            strength_diff = max(strength_diff, abs(mem_v2[7]["rel_calc"] - entry_strength(1.0, n, 40.0)))
    record_bool("sepsis", "statistical gate: admitted / rejected", agree == total,
                f"{agree}/{total} synthetic candidates decided alike (admitted: arena {n_pass_a}, "
                f"reference {n_pass_r})", uses=("z",))
    record("sepsis", "P_j = 1 - exp(-n/40) of admitted candidates", torch.tensor([strength_diff]), torch.zeros(1),
           1e-15)


# ----------------------------------------------------------------------------- maze
def load_maze(upstream):
    missing = [n for n in ("tensordict", "torchrl", "hydra", "omegaconf", "wandb", "gymnasium")
               if importlib.util.find_spec(n) is None]
    if not os.path.isfile(os.path.join(upstream, "policies", "PPO.py")):
        missing.append("the upstream code built by setup_rcap.sh")
    if missing:
        raise Missing(", ".join(missing))
    src = os.path.join(ROOT, MAZE_SRC)
    sys.path.insert(0, upstream)
    sys.path.insert(0, src)
    mods = SimpleNamespace(omegaconf=import_or_missing("omegaconf"), hydra_utils=import_or_missing("hydra.utils"),
                           tensordict=import_or_missing("tensordict"), torchrl=import_or_missing("torchrl"))
    # Deprecation notices of the third-party training framework are not part of the check. torchrl installs
    # a filter of its own on import, so these filters are set after it.
    warnings.simplefilter("ignore", DeprecationWarning)
    warnings.simplefilter("ignore", FutureWarning)
    mods.ppo = import_or_missing("policies.PPO")
    mods.memory = import_or_missing("utils.replay_memory")
    mods.pain = import_or_missing("PainPPO")
    mods.hooks = import_or_missing("retention_hooks")
    mods.src, mods.upstream = src, upstream
    for mod in (mods.pain, mods.hooks):
        if os.path.dirname(os.path.abspath(mod.__file__)) != os.path.abspath(src):
            raise RuntimeError(f"{mod.__name__} was not imported from {MAZE_SRC}")
    return mods


def check_maze(m, tmp):
    OmegaConf, TensorDict = m.omegaconf.OmegaConf, m.tensordict.TensorDict
    src, up = m.src, m.upstream
    pairs = [("policies/PainPPO.py", "PainPPO.py"), ("retention_hooks.py", "retention_hooks.py"),
             ("config/policy/PainPPO.yaml", "config/policy/PainPPO.yaml")]
    same = all(os.path.isfile(os.path.join(up, a)) and filecmp.cmp(os.path.join(up, a), os.path.join(src, b),
                                                                    shallow=False) for a, b in pairs)
    note("the built upstream tree holds copies identical to src/ (PainPPO.py, retention_hooks.py, PainPPO.yaml)"
         if same else "the built upstream tree holds older copies of src/ files; the checks use src/ "
                      "(rebuild with setup_rcap.sh before training)")

    def load(path):
        c = OmegaConf.load(path)
        if "defaults" in c:
            del c["defaults"]
        return c

    env_cfg = OmegaConf.merge(load(os.path.join(up, "config/env/common.yaml")),
                              load(os.path.join(up, "config/env/guarded_maze_cesor.yaml")))
    pol_cfg = OmegaConf.merge(load(os.path.join(up, "config/policy/common.yaml")),
                              load(os.path.join(src, "config/policy/PainPPO.yaml")))
    kw = {k: v for k, v in OmegaConf.to_container(pol_cfg).items() if k not in ("_target_", "env", "device")}
    np.random.seed(int(kw["seed"]))
    random.seed(int(kw["seed"]))
    env = m.hydra_utils.instantiate(env_cfg, seed=int(kw["seed"]))      # as launch/train.sh: +env.seed=SEED
    dev = torch.device("cpu")
    policy = m.pain.PainPPO(env=env, device=dev, **kw)
    final = (policy.rho_P, policy.eta, policy.alpha_teach, policy.max_grad_norm)
    record_bool("maze", "final configuration: src/config/policy/PainPPO.yaml (rho_P, eta, alpha_teach, "
                        "max_grad_norm)", final == (rho_(1.0), eta_(0.5), 1000.0, 1.0), f"{final}",
                uses=("rho", "eta"))

    # (1) capped_correction against Eq. (4)
    capped = m.pain.capped_correction
    g = torch.Generator().manual_seed(2)
    for label, alpha, kind, uses in (("cap binds", 1000.0, "rand", ("rho",)), ("cap does not bind", 1e-3, "rand", ()),
                                     ("g_P = 0", 1000.0, "zero_p", ()), ("g_A = 0", 1000.0, "zero_a", ())):
        draws = []
        for _ in range(50):
            ga = torch.randn(4000, generator=g) * float(torch.rand(1, generator=g)) * 3
            gp = torch.randn(4000, generator=g) * float(torch.rand(1, generator=g))
            if kind == "zero_p":
                gp = torch.zeros(4000)
            if kind == "zero_a":
                ga = torch.zeros(4000)
            out = capped(ga, gp, policy.rho_P, alpha)
            ref, _ = compose(ga, gp, alpha, rho_(1.0))
            draws.append((ref, out))
        rel = label == "cap binds"
        record_draws("maze", f"capped_correction vs Eq. (4), 50 random draws ({label})", draws,
                     1e-6 if rel else 0.0, relative=rel, uses=uses)

    # (2) the one-sided discrete constraint, taken verbatim from optimize_model
    text = open(os.path.join(src, "PainPPO.py"), encoding="utf-8").read().splitlines()
    line_pa = next(ln.strip() for ln in text if ln.strip().startswith("_pa = F.softmax(logits, -1).gather("))
    line_lp = next(ln.strip() for ln in text if ln.strip().startswith("lp = (torch.clamp(self.eta - _pa"))
    helper_dir = os.path.join(tmp, "maze_helper")
    os.makedirs(helper_dir, exist_ok=True)
    with open(os.path.join(helper_dir, "maze_constraint_lines.py"), "w", encoding="utf-8") as fh:
        fh.write("import torch\nimport torch.nn.functional as F\nfrom types import SimpleNamespace\n\n\n"
                 "def onesided(logits, EA, eta):\n"
                 "    self = SimpleNamespace(_EA=EA, eta=eta)\n"
                 f"    {line_pa}\n    {line_lp}\n    return lp, _pa\n")
    sys.path.insert(0, helper_dir)
    lines = importlib.import_module("maze_constraint_lines")
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(37, 4, generator=g) * 2
    ea = torch.randint(0, 4, (37,), generator=g)
    lp_a, pa = lines.onesided(logits, ea, policy.eta)
    psi = discrete_psi(torch.softmax(logits, -1), ea, eta_(0.5))
    record("maze", "psi = eta - p(a*) on the taught states", psi, policy.eta - pa, 0.0, uses=("eta",))
    record("maze", "L_P = mean [eta - p(a*)]_+^2 (equal weights)", constraint_loss(psi), lp_a, 0.0, uses=("eta",))

    # (3) one batch from the upstream rollout loop, advantage estimate and replay buffer
    memory = m.memory.ReplayMemory(frames_per_batch=600, device=dev)
    full = False
    while not full:
        total = 0.0
        state, info = env.reset()
        state = torch.tensor(state, device=dev)
        mask = torch.tensor(info["mask"], dtype=torch.bool, device=dev)
        done = False
        while not done:
            action, logp = policy.select_action(state.unsqueeze(0), mask.unsqueeze(0))
            nxt, reward, done, info = env.step(action=action.item())
            nxt = torch.tensor(nxt, device=dev)
            nmask = torch.tensor(info["mask"], dtype=torch.bool, device=dev)
            total += reward
            memory.append_frame(TensorDict({
                "observation": state.unsqueeze(0), "action": action, "sample_log_prob": logp,
                "next": {"observation": nxt.unsqueeze(0),
                         "reward": torch.tensor([reward], dtype=torch.float32, device=dev),
                         "mask": nmask.unsqueeze(0), "done": torch.tensor([done], dtype=torch.bool, device=dev)},
                "mask": mask.unsqueeze(0)}, [1]))
            state, mask = nxt, nmask
        full = memory.finish_episode(final_return=total)
    data = memory.get_tensordict()
    m.ppo.PPO.preprocess_batch(policy, data)          # the upstream advantage estimate only
    view = data.reshape(-1)
    policy.replay_buffer.empty()
    policy.replay_buffer.extend(view.cpu())
    sub = policy.replay_buffer.sample(256)
    rng = np.random.default_rng(8)
    idx = torch.as_tensor(rng.choice(int(view.shape[0]), size=12, replace=False))
    ex = view["observation"][idx].to(torch.float32).clone()     # teaching set: 12 visited states
    ea = torch.as_tensor(rng.integers(0, 4, size=12), dtype=torch.int64)
    ps = list(policy.loss_module.parameters())
    note(f"batch of {int(view.shape[0])} frames, minibatch of 256, teaching set of {len(ea)} visited states")

    def arena_opt():
        for p in ps:
            p.grad = None
        policy.optimizer = RecordingOptimizer(ps)
        with ClipRecorder() as rec, torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            policy.optimize_model(sub)
        return rec.calls[0], policy.optimizer.steps[0]

    def ref_opt(teach, rho):
        for p in ps:
            p.grad = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            lv = policy.loss_module(sub)
            la = lv["loss_objective"] + lv["loss_critic"] + lv["loss_entropy"]
            lp = None
            if teach:
                lp = constraint_loss(discrete_psi(torch.softmax(policy.policy_net(ex), -1), ea, eta_(0.5)))
            info = pain_backward(la, lp, ps, alpha=1000.0, rho=rho_(rho))
        pre = grads_of(ps)
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        return pre, grads_of(ps), info

    # (4) empty teaching set: the upstream PPO step
    policy._EX = policy._EA = None
    pre_a, post_a = arena_opt()
    pre_r, post_r, _ = ref_opt(False, 1.0)
    record("maze", "empty teaching set (upstream PPO step): gradient before clip", pre_r, pre_a, 0.0)
    record("maze", "empty teaching set (upstream PPO step): gradient after clip", post_r, post_a, 0.0)

    # (5) the full optimize_model step against pain_backward
    policy._EX, policy._EA = ex, ea
    for label, rho, tol in (("rho_P = 1, cap binds", 1.0, 1e-6), ("cap does not bind", 1e9, 0.0)):
        policy.rho_P = rho
        pre_a, post_a = arena_opt()
        pre_r, post_r, info = ref_opt(True, rho)
        uses = ("rho", "eta") if rho == 1.0 else ("eta",)
        record("maze", f"optimize_model g_final before clip ({label}; binds={info.cap_binding})", pre_r, pre_a,
               tol, relative=tol > 0, uses=uses)
        record("maze", f"optimize_model g_final after clip ({label})", post_r, post_a, tol, relative=tol > 0,
               uses=uses)
    policy.rho_P = 1.0

    # (6) the same step through the hooks that main_ret.py installs (no fork variables set)
    saved = {k: os.environ.pop(k) for k in FORK_VARS if k in os.environ}
    original = m.pain.capped_correction
    try:
        hooks = m.hooks.RetentionHooks(policy)
        pre_a, post_a = arena_opt()
        pre_r, post_r, info = ref_opt(True, 1.0)
        record("maze", f"optimize_model with RetentionHooks installed: g_final before clip "
                       f"(binds={info.cap_binding})", pre_r, pre_a, 1e-6, relative=True, uses=("rho", "eta"))
        record("maze", "optimize_model with RetentionHooks installed: g_final after clip", post_r, post_a, 1e-6,
               relative=True, uses=("rho", "eta"))
        note(f"the hooks' telemetry wrapper saw {hooks.c_calls} call(s) of capped_correction")
    finally:
        m.pain.capped_correction = original
        os.environ.update(saved)


# ----------------------------------------------------------------------------- main
def _clean(text, paths):
    """Replace absolute paths in an error report with their repository-relative or neutral forms."""
    for p, rep in paths:
        text = text.replace(p, rep)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare the reference pain package with the arena code of this "
                                             "repository.")
    ap.add_argument("--maze-upstream", metavar="DIR",
                    help=f"the Guarded Maze upstream tree built by setup_rcap.sh (default: {MAZE_UPSTREAM})")
    ap.add_argument("--perturb", choices=sorted(PERTURB),
                    help="negative control: multiply this setting of the reference by 1.1")
    args = ap.parse_args(argv)
    if args.perturb:
        PERTURB[args.perturb] = 1.1
    upstream = os.path.abspath(args.maze_upstream) if args.maze_upstream else os.path.join(ROOT, MAZE_UPSTREAM)
    torch.set_num_threads(1)
    print(f"python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}")
    if args.perturb:
        print(f"negative control: the reference's {args.perturb} is multiplied by 1.1")
    tmp = tempfile.mkdtemp(prefix="pain_arena_check_")
    paths = [(upstream, "<maze upstream>"), (ROOT + os.sep, ""), (tmp, "<tmp>"), (os.path.expanduser("~"), "~")]
    arenas = (("Clean Corridor", "corridor", CORRIDOR, load_corridor, check_corridor,
               "arenas/clean_corridor/README.md"),
              ("Sepsis simulator", "sepsis", SEPSIS + "/neural.py", load_sepsis, check_sepsis,
               "arenas/sepsis_scm/README.md"),
              ("Guarded Maze", "maze", MAZE_SRC + "/PainPPO.py", lambda: load_maze(upstream), check_maze,
               "arenas/guarded_maze/README.md, Setup"))
    status = {}
    try:
        for title, key, path, loader, check, readme in arenas:
            try:
                mods = loader()
            except Missing as exc:
                print(f"{title}: skipped, missing {exc} (see {readme})")
                status[key] = "skipped"
                continue
            print(f"{title} ({path})")
            status[key] = "run"
            try:
                check(mods, tmp)
            except Exception as exc:  # an API change must show up as a failure, not as a crash of the script
                print(_clean(traceback.format_exc(), paths), end="")
                record_bool(key, "check ran to completion", False, _clean(f"{type(exc).__name__}: {exc}", paths))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    for title, key, *_ in arenas:
        rs = [r for r in RESULTS if r[0] == key]
        if status.get(key) == "skipped":
            print(f"{title}: skipped")
        else:
            print(f"{title}: {sum(r[4] for r in rs)}/{len(rs)} checks passed")
    if not RESULTS:
        print("no arena could be checked")
        return 1
    if not args.perturb:
        n_fail = sum(1 for r in RESULTS if not r[4])
        print(f"total: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
        return 0 if n_fail == 0 else 1
    dep = [r for r in RESULTS if args.perturb in r[5]]
    other = [r for r in RESULTS if args.perturb not in r[5]]
    unexpected = [r for r in dep if r[4]] + [r for r in other if not r[4]]
    print(f"negative control ({args.perturb} x 1.1): {sum(not r[4] for r in dep)}/{len(dep)} checks that depend on "
          f"{args.perturb} fail, {sum(r[4] for r in other)}/{len(other)} other checks pass")
    for r in unexpected:
        print(f"  unexpected: [{r[0]}] {r[1]} ({'passed' if r[4] else 'failed'})")
    return 0 if dep and not unexpected else 1


if __name__ == "__main__":
    sys.exit(main())
