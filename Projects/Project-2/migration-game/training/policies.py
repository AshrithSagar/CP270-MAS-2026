"""Batched policies for search/training (training code, not used by the agents at run time). Each policy: f(obs, i) -> (B,) incentives."""

import numpy as np


def fbar(p, s):
    return p.a * s * s + p.b * s + p.c


def zero(p):
    return lambda o, i: np.zeros(o["x"].shape[0])


def prop(p, f=0.3):
    return lambda o, i: f * o["budgets"][:, i]


def const(p, c):
    return lambda o, i: np.full(o["x"].shape[0], c)


def catch_up(p):
    def f(o, i):
        x, ld = o["x"], o["lastIncentives"]
        n = x.shape[1] - 1
        if n == 1:
            return np.zeros(x.shape[0])
        oth = np.stack(
            [fbar(p, x[:, j + 1]) + ld[:, j] for j in range(n) if j != i], 1
        ).max(1)
        return np.minimum(
            np.maximum(0.0, oth - fbar(p, x[:, i + 1])), o["budgets"][:, i]
        )

    return f


# ---- parametric rule -------------------------------------------------------
RULE_NAMES = [
    "open_d",
    "open_T",
    "gap_k",
    "gap_c",
    "giveup_x",
    "cap_f",
    "end_L",
    "end_f",
    "late_x",
]
RULE_LO = np.array([0.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
RULE_HI = np.array([20.0, 10.0, 2.0, 0.5, 0.5, 1.0, 20.0, 1.0, 1.0])


def rule(p, th):
    th = np.clip(np.asarray(th, float), RULE_LO, RULE_HI)
    open_d, open_T, gap_k, gap_c, giveup_x, cap_f, end_L, end_f, late_x = th
    N = int(p.turns)

    def f(o, i):
        x, m, bud, ld, k = o["x"], o["m"], o["budgets"], o["lastIncentives"], o["turn"]
        B, n = m.shape
        xi = x[:, i + 1]
        my = fbar(p, xi)
        if n > 1:
            oth = np.stack(
                [fbar(p, x[:, j + 1]) + ld[:, j] for j in range(n) if j != i], 1
            ).max(1)
        else:
            oth = np.zeros(B)
        best = np.maximum(oth, 0.0)  # outside option pays 0
        need = np.maximum(0.0, gap_k * (best - my) + gap_c)
        d = np.minimum(need, cap_f * bud[:, i])
        d = np.where(xi < giveup_x, 0.0, d)
        if k < open_T:
            d = np.full(B, open_d)
        rem = N - k
        if rem <= end_L:
            # spend end_f of money over the remaining turns, if share is not already large
            burst = end_f * np.maximum(m[:, i], 0) / (p.h * (xi + p.e) * max(rem, 1))
            d = np.where(xi < late_x, np.maximum(d, burst), d)
        return np.minimum(d, bud[:, i])

    return f


def aggressor(p, open_d=12.0, margin=0.15, cap_f=0.5):
    def f(o, i):
        x, ld, bud = o["x"], o["lastIncentives"], o["budgets"]
        B, n = o["m"].shape
        if o["turn"] == 0:
            return np.minimum(np.full(B, open_d), bud[:, i])
        if n > 1:
            oth = np.stack(
                [fbar(p, x[:, j + 1]) + ld[:, j] for j in range(n) if j != i], 1
            ).max(1)
        else:
            oth = np.zeros(B)
        d = np.maximum(0.0, np.maximum(oth, 0.0) - fbar(p, x[:, i + 1]) + margin)
        return np.minimum(d, cap_f * bud[:, i])

    return f
