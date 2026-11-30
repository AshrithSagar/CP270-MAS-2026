"""Train the NN policy with OpenAI-style evolution strategies against a pool + self-play (dev only).

    python dev/train_nn.py GENERATIONS OUT_DIR
Saves best params (npy) and model.onnx into OUT_DIR every few generations.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)  # migration-game/
import numpy as np
from nnpolicy import NPARAM, init, nn_policy
from policies import aggressor, catch_up, const, prop, rule, zero
from simcore import P, run

from env import load_params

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


def main(gens, out):
    os.makedirs(out, exist_ok=True)
    theta = np.load(os.environ["NN_INIT"]) if os.environ.get("NN_INIT") else init(rng)
    sigma, lr, half = (
        (0.05, 0.015, 24) if os.environ.get("NN_INIT") else (0.08, 0.03, 24)
    )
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


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
