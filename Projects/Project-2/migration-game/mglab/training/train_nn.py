"""Train the NN policy (agents/6_nn) with OpenAI-style evolution strategies vs a pool + self-play.

python -m mglab.training.train_nn --gens 700 --name run1               # from scratch
python -m mglab.training.train_nn --gens 400 --name ft --init mglab/training/nn_theta.npy --install
"""

import argparse
import os
import shutil
import time

import numpy as np

from .. import AGENTS_DIR, EXPS_DIR
from ..runner import timestamp
from .nnpolicy import NPARAM, export_onnx, init, nn_policy
from .policies import aggressor, catch_up, const, prop, rule, zero
from .simcore import P, run
from env import load_params  # noqa: E402  (course module)

p = P(load_params())
N = int(p.turns)
rng = np.random.default_rng(1)

RULE_BEST = [4.5, 1, 0.5, 0.0, 0.22, 0.9, 19, 0.3, 0.05]
POOL = {
    "zero": lambda: zero(p),
    "prop30": lambda: prop(p, 0.3),
    "prop03": lambda: prop(p, 0.03),
    "catch": lambda: catch_up(p),
    "rule": lambda: rule(p, RULE_BEST),
    "rule_meek": lambda: rule(p, [1.0, 1, 0.3, 0.0, 0.3, 0.5, 10, 0.2, 0.05]),
    "aggr": lambda: aggressor(p),
    "aggr_hi": lambda: aggressor(p, 20.0, 0.3, 0.7),
    "aggr_lo": lambda: aggressor(p, 3.0, 0.05, 0.3),
    "c05": lambda: const(p, 0.5),
    # strong defenders: close the whole payoff gap, never give up early (like MPC agents)
    "defender": lambda: rule(p, [3.0, 1, 1.0, 0.05, 0.02, 0.9, 10, 0.3, 0.1]),
    "defender2": lambda: rule(p, [6.0, 1, 0.8, 0.0, 0.05, 0.8, 15, 0.4, 0.2]),
}
KEYS = list(POOL)


def fitness(thetas, hall):
    """thetas: (K, NPARAM). Returns (K,) mean tournament-weighted score."""
    K = thetas.shape[0]
    me = nn_policy(p, thetas, N)
    tot = np.zeros(K)
    wsum = 0.0
    S, _ = run([me], K, p)
    tot += 1.0 * S[:, 0]
    wsum += 1.0
    # pairs against every pool member (+ self, + hall of fame)
    opp_list = [POOL[k_]() for k_ in KEYS] + [
        nn_policy(p, np.tile(h, (K, 1)), N) for h in hall
    ]
    for opp in opp_list:
        S, _ = run([me, opp], K, p)
        tot += S[:, 0]
        wsum += 1.0
    S, _ = run([me, nn_policy(p, thetas, N)], K, p)
    tot += S[:, 0]
    wsum += 1.0
    # multi-player mixes, seat of the NN rotates
    for _ in range(4):
        nplay = int(rng.choice([3, 4, 6, 8, 8, 8]))
        seats = [POOL[KEYS[j]]() for j in rng.integers(len(KEYS), size=nplay - 1)]
        if hall and rng.random() < 0.5:
            seats[0] = nn_policy(p, np.tile(hall[rng.integers(len(hall))], (K, 1)), N)
        pos = int(rng.integers(nplay))
        seats.insert(pos, me)
        S, _ = run(seats, K, p)
        tot += 2.0 * S[:, pos]
        wsum += 2.0
    return tot / wsum


def train(gens, out, init_path=None):
    os.makedirs(out, exist_ok=True)
    theta = np.load(init_path) if init_path else init(rng)
    sigma, lr, half = (
        (0.05, 0.015, 24) if init_path else (0.08, 0.03, 24)
    )  # smaller steps when fine-tuning
    m_adam, v_adam = np.zeros(NPARAM), np.zeros(NPARAM)
    hall, best_f = [], -1e9
    t0 = time.time()
    for g in range(gens):
        eps = rng.standard_normal((half, NPARAM))
        pop = np.concatenate([theta + sigma * eps, theta - sigma * eps, theta[None]])
        f = fitness(pop, hall)
        fp, fm, f0 = f[:half], f[half : 2 * half], f[-1]
        ranks = np.argsort(np.argsort(np.concatenate([fp, fm]))) / (2 * half - 1) - 0.5
        grad = ((ranks[:half] - ranks[half:])[:, None] * eps).sum(0) / (half * sigma)
        grad -= 0.002 * theta
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * grad**2
        theta = theta + lr * (m_adam / (1 - 0.9 ** (g + 1))) / (
            np.sqrt(v_adam / (1 - 0.999 ** (g + 1))) + 1e-8
        )
        if f0 > best_f:
            best_f = f0
            np.save(os.path.join(out, "theta_best.npy"), pop[-1])
        if g % 25 == 24:
            hall.append(theta.copy())
            hall = hall[-3:]
        if g % 10 == 0 or g == gens - 1:
            np.save(os.path.join(out, "theta.npy"), theta)
            print(
                f"gen {g} f0={f0:.3f} max={f.max():.3f} best={best_f:.3f} t={time.time() - t0:.0f}s",
                flush=True,
            )
    np.save(os.path.join(out, "theta.npy"), theta)
    export_onnx(theta, os.path.join(out, "model.onnx"))
    return theta


def main():
    ap = argparse.ArgumentParser(
        prog="python -m mglab.training.train_nn",
        description="Train the 6_nn policy with evolution strategies; "
        "results (theta.npy, model.onnx, log) go to exps/training/<name>-nn/.",
    )
    ap.add_argument("--gens", type=int, default=700)
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--init",
        help="start from these weights (.npy), e.g. mglab/training/nn_theta.npy (fine-tune)",
    )
    ap.add_argument(
        "--install",
        action="store_true",
        help="copy the final model.onnx into agents/6_nn/",
    )
    args = ap.parse_args()
    out = os.path.join(EXPS_DIR, "training", f"{args.name or timestamp()}-nn")
    train(args.gens, out, args.init)
    print(f"saved in {os.path.relpath(out)}/")
    if args.install:
        shutil.copy2(
            os.path.join(out, "model.onnx"),
            os.path.join(AGENTS_DIR, "6_nn", "model.onnx"),
        )
        shutil.copy2(
            os.path.join(out, "theta.npy"),
            os.path.join(os.path.dirname(__file__), "nn_theta.npy"),
        )
        print(
            "installed into agents/6_nn/model.onnx (weights kept in mglab/training/nn_theta.npy)"
        )


if __name__ == "__main__":
    main()
