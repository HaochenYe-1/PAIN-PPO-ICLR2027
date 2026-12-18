"""Numerical check of the shared-parameter separation: Table 1 of the paper (Appendix C.2).

Model: two equally likely contexts s1 and s2, binary actions, parameters theta = (x, y),
    pi(1|s1) = l(4x),   pi(1|s2) = l(y - x),   l(z) = 1 / (1 + exp(-z)),
    J(theta) = (pi(1|s1) + pi(1|s2)) / 2.
Population ascent gradient (exact state-value baseline, unnormalized advantages):
    g(x, y) = (a(x) - b(z), b(z)),   a(x) = 2 l'(4x),   b(z) = l'(z) / 2,   z = y - x.
PPO:       theta <- theta + eta * g(theta).
PAIN-PPO:  theta <- theta + eta * (g(theta) + Gamma * e_x). The verified constraint 4x >= 0 is
           already in memory (post-verification dynamics), and
           Gamma = min(kappa * (-x), rho_P * ||g(theta)||) if x < 0, else 0,
           with the teaching cap rho_P = 1 and kappa = 32 * alpha_P * w / (w + eps_num).
Both runs start from (-2, 0) and take 10,000 updates with the constant step size 0.1.
The discovery protocol (sampling, paired replay, two-support rule) is not simulated.

The script prints the final values of both runs and compares them with Table 1 at its printed
precision: three decimals, and three significant digits for the PPO value of pi(1|s1). It writes
both trajectories to runs/theory/separation_numcheck_trajectories.csv under the repository root
(or to --out), so by default it does not overwrite the shipped file. Row t holds the parameters and
probabilities after t updates and, for PAIN-PPO, the correction Gamma of update t and whether it
was at the cap; row 0 is the initial point. The script needs only the Python standard library and
runs in under a second.

The file shipped as theory/results/separation_numcheck_trajectories.csv holds the trajectories of
the default run, written with Python 3.13 on macOS. Python 3.9 on the same machine rounds
math.hypot (used in the cap) differently in the last bit, so its file differs from the shipped one
by at most 1e-13 in some PAIN-PPO entries; other platforms can differ in the same way through
math.exp. The printed final values and the table are the same.

Usage, from the repository root:
    python theory/separation_numcheck.py                 # Table 1
    python theory/separation_numcheck.py --no-teaching   # negative control: PAIN-PPO equals PPO,
                                                         # so its three comparisons are MISMATCH
"""

import argparse
import csv
import math
import os

X0, Y0 = -2.0, 0.0
ETA = 0.1
ROUNDS = 10000
RHO_P = 1.0

# Table 1 as printed in the paper
PAPER = {
    "PPO": ("1.86e-08", "0.999", "0.499"),
    "PAIN-PPO": ("0.999", "0.997", "0.998"),
}


def logistic(z):
    return 1.0 / (1.0 + math.exp(-z))


def dlogistic(z):
    s = logistic(z)
    return s * (1.0 - s)


def population_gradient(x, y):
    z = y - x
    a = 2.0 * dlogistic(4.0 * x)
    b = 0.5 * dlogistic(z)
    return a - b, b


def probs(x, y):
    p1 = logistic(4.0 * x)
    p2 = logistic(y - x)
    return p1, p2, 0.5 * (p1 + p2)


def correction(x, gx, gy, kappa):
    if kappa <= 0.0 or x >= 0.0:
        return 0.0, False
    cap = RHO_P * math.hypot(gx, gy)
    teach = kappa * (-x)
    if teach >= cap:
        return cap, True
    return teach, False


def run(kappa, rounds=ROUNDS, eta=ETA):
    x, y = X0, Y0
    rows = []
    for t in range(rounds):
        gx, gy = population_gradient(x, y)
        gamma, capped = correction(x, gx, gy, kappa)
        x = x + eta * (gx + gamma)
        y = y + eta * gy
        rows.append((t + 1, x, y, gamma, capped))
    return rows


def kappa_from(alpha_p, w, eps_num):
    if alpha_p == 0.0 or w == 0.0:
        return 0.0
    if math.isinf(alpha_p):
        return math.inf
    # w / (w + eps_num), written so that extreme finite inputs cannot overflow into nan
    ratio = 1.0 / (1.0 + eps_num / w)
    return 32.0 * (alpha_p * ratio)


def printed(v, sci):
    return f"{v:.2e}" if sci else f"{v:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alpha-p", type=float, default=1.0,
                        help="nominal correction strength alpha_P (default 1; inf = always at the cap)")
    parser.add_argument("--weight", type=float, default=1.0, help="memory weight w (default 1)")
    parser.add_argument("--eps-num", type=float, default=1e-8, help="numerical epsilon (default 1e-8)")
    parser.add_argument("--no-teaching", action="store_true",
                        help="negative control: disable the correction (kappa = 0)")
    parser.add_argument("--out", default=None,
                        help="CSV path (default: runs/theory/separation_numcheck_trajectories.csv)")
    args = parser.parse_args()
    if not (args.alpha_p >= 0.0
            and math.isfinite(args.weight) and args.weight >= 0.0
            and math.isfinite(args.eps_num) and args.eps_num >= 0.0):
        parser.error("--alpha-p must be >= 0 (inf allowed); --weight and --eps-num must be finite and >= 0")

    kappa = 0.0 if args.no_teaching else kappa_from(args.alpha_p, args.weight, args.eps_num)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out = args.out or os.path.join(root, "runs", "theory", "separation_numcheck_trajectories.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    ppo = run(0.0)
    pain = run(kappa)

    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["round",
                    "ppo_x", "ppo_y", "ppo_pi1_s1", "ppo_pi1_s2", "ppo_J",
                    "pain_x", "pain_y", "pain_pi1_s1", "pain_pi1_s2", "pain_J",
                    "pain_correction", "pain_cap_active"])
        x, y = X0, Y0
        w.writerow([0] + [repr(v) for v in (x, y) + probs(x, y)]
                   + [repr(v) for v in (x, y) + probs(x, y)] + [repr(0.0), 0])
        for (t, xa, ya, _, _), (_, xb, yb, gam, capped) in zip(ppo, pain):
            w.writerow([t]
                       + [repr(v) for v in (xa, ya) + probs(xa, ya)]
                       + [repr(v) for v in (xb, yb) + probs(xb, yb)]
                       + [repr(gam), int(capped)])

    print(f"kappa = {kappa!r}, rounds = {ROUNDS}, step size = {ETA}, init = ({X0}, {Y0})")
    print(f"{'Method':<9} {'pi(1|s1)':>10} {'pi(1|s2)':>10} {'J':>10}")
    final = {}
    for name, rows in (("PPO", ppo), ("PAIN-PPO", pain)):
        _, x, y, _, _ = rows[-1]
        final[name] = probs(x, y)
        p1, p2, j = final[name]
        s1 = f"{p1:.2e}" if p1 < 1e-3 else f"{p1:.6f}"
        print(f"{name:<9} {s1:>10} {p2:>10.6f} {j:>10.6f}")

    print("Compared with Table 1 at its printed precision:")
    n_match = n_bad = 0
    for name in ("PPO", "PAIN-PPO"):
        for col, value, paper in zip(("pi(1|s1)", "pi(1|s2)", "J"), final[name], PAPER[name]):
            ours = printed(value, sci="e" in paper)
            ok = ours == paper
            n_match += ok
            n_bad += not ok
            print(f"  {name:<9} {col:<9} {ours:>9}   paper {paper:>9}   {'match' if ok else 'MISMATCH'}")
    print(f"{n_match} match, {n_bad} MISMATCH")

    n_cap = sum(r[4] for r in pain)
    n_act = sum(1 for r in pain if r[3] > 0.0)
    print(f"PAIN-PPO correction active in {n_act} rounds, at the cap in {n_cap} rounds")
    print(f"trajectories: {os.path.relpath(out, root)}")


if __name__ == "__main__":
    main()
