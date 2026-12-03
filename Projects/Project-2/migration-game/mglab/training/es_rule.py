"""Evolution-strategy search of the rule parameters (agents/5_rule) against a mixed opponent pool.

python -m mglab.training.es_rule --gens 30 [--name NAME]
"""

import argparse
import json
import os

import numpy as np

from .. import EXPS_DIR
from ..runner import timestamp
from .policies import (
    RULE_HI,
    RULE_LO,
    RULE_NAMES,
    aggressor,
    catch_up,
    const,
    prop,
    rule,
    zero,
)
from .simcore import P, run
from env import load_params  # noqa: E402  (course module)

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


def main():
    ap = argparse.ArgumentParser(
        prog="python -m mglab.training.es_rule",
        description="ES search of the 5_rule parameters; best ones go to exps/training/<name>-rule/.",
    )
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    out = os.path.join(EXPS_DIR, "training", f"{args.name or timestamp()}-rule")
    os.makedirs(out, exist_ok=True)
    th = np.array([4.5, 1, 0.5, 0.0, 0.22, 0.9, 19, 0.3, 0.05])
    sig = (RULE_HI - RULE_LO) * 0.15
    hall = []
    best = (evaluate(th, hall), th)
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
        for gen in range(args.gens):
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
            line = f"{gen} {best[0]:.3f} " + json.dumps(
                dict(zip(RULE_NAMES, np.round(best[1], 3).tolist()))
            )
            print(line, flush=True)
            log.write(line + "\n")
    with open(os.path.join(out, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(dict(zip(RULE_NAMES, best[1].tolist())), f, indent=2)
    print(
        f"saved in {os.path.relpath(out)}/  (copy the values into PARAMS of agents/5_rule/main.py)"
    )


if __name__ == "__main__":
    main()
