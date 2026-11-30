"""ES search for the parametric rule against a mixed opponent pool (dev only)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)  # migration-game/
import numpy as np
from policies import *
from simcore import P, run

from env import load_params

p = P(load_params())
rng = np.random.default_rng(0)

POOL = [
    lambda: zero(p),
    lambda: prop(p, 0.3),
    lambda: prop(p, 0.05),
    lambda: prop(p, 0.01),
    lambda: catch_up(p),
    lambda: const(p, 0.5),
    lambda: const(p, 2.0),
    lambda: aggressor(p),
    lambda: aggressor(p, 20.0, 0.3, 0.7),
    lambda: aggressor(p, 3.0, 0.05, 0.3),
]


def evaluate(th, hall, B=8, reps=1):
    """Mean score of rule(th) over formats single / pairs / 8-player against pool + hall."""
    me = rule(p, th)
    tot, cnt = 0.0, 0
    opps = POOL + [(lambda h=h: rule(p, h)) for h in hall]
    # single
    S, _ = run([me], 1, p)
    tot += S[0, 0]
    cnt += 1
    for o in opps:
        S, _ = run([me, o()], 1, p)
        tot += S[0, 0]
        cnt += 1
    # self pair
    S, _ = run([me, rule(p, th)], 1, p)
    tot += S[0, 0]
    cnt += 1
    # 8-player mixes
    for r in range(reps * 8):
        seats = [me] + [opps[j]() for j in rng.integers(len(opps), size=7)]
        S, _ = run(seats, 1, p)
        tot += S[0, 0] * 2
        cnt += 2
    return tot / cnt


if __name__ == "__main__":
    th = np.array([4.5, 1, 0.5, 0.0, 0.22, 0.9, 19, 0.3, 0.05])
    sig = (RULE_HI - RULE_LO) * 0.15
    hall = []
    best = (evaluate(th, hall), th)
    for gen in range(int(sys.argv[1]) if len(sys.argv) > 1 else 30):
        cands = [
            np.clip(best[1] + sig * rng.standard_normal(len(th)), RULE_LO, RULE_HI)
            for _ in range(12)
        ]
        vals = [evaluate(c, hall) for c in cands]
        j = int(np.argmax(vals))
        cur = evaluate(best[1], hall)
        if vals[j] > cur:
            best = (vals[j], cands[j])
        else:
            best = (cur, best[1])
            sig *= 0.9
        if gen % 5 == 4:
            hall.append(best[1].copy())
            hall = hall[-4:]
        print(
            gen,
            round(best[0], 3),
            dict(zip(RULE_NAMES, np.round(best[1], 3))),
            flush=True,
        )
