"""Batched numpy re-implementation of env/dynamics.py for fast strategy search (training code, not used by the agents at run time).

B games run in parallel, all with the same n and turn counter. Fixed-step RK4 per turn
(step count adapts to the payoff spread), same equations, budget rule and score as the env.
"""

import numpy as np


class P:
    def __init__(self, d):
        self.__dict__.update({k: d[k] for k in d})


def rhs(X, M, D, p):
    xp = X[:, 1:]
    base = p.a * xp * xp + p.b * xp + p.c
    F = np.concatenate((np.zeros((X.shape[0], 1)), base + D), axis=1)
    gain = np.maximum(F[:, :, None] - F[:, None, :], 0.0)
    dX = np.einsum("bjl,bl->bj", gain, X) - X * gain.sum(axis=1)
    dM = p.r * xp * base - (xp + p.e) * D
    return dX, dM


def budgets(X, M, p):
    den = p.h * (X[:, 1:] + p.e)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(den > 0, M / den, p.maxIncentive)
    return np.clip(cap, 0.0, p.maxIncentive)


def advance(X, M, D, p, min_steps=4, max_steps=40):
    xp = X[:, 1:]
    F = np.concatenate(
        (np.zeros((X.shape[0], 1)), p.a * xp * xp + p.b * xp + p.c + D), axis=1
    )
    spread = float(np.max(F.max(1) - F.min(1))) if len(F) else 0.0
    steps = int(min(max_steps, max(min_steps, np.ceil(3.0 * p.h * (1.0 + spread) * 4))))
    dt = p.h / steps
    for _ in range(steps):
        a1, b1 = rhs(X, M, D, p)
        a2, b2 = rhs(X + 0.5 * dt * a1, M + 0.5 * dt * b1, D, p)
        a3, b3 = rhs(X + 0.5 * dt * a2, M + 0.5 * dt * b2, D, p)
        a4, b4 = rhs(X + dt * a3, M + dt * b3, D, p)
        X = X + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        M = M + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        X = np.maximum(X, 0.0)
        X = X / X.sum(1, keepdims=True)
    return X, M


class BatchGame:
    def __init__(self, B, n, p):
        self.B, self.n, self.p = B, n, p
        x0 = p.initialShare0
        self.X = np.tile(np.concatenate([[x0], np.full(n, (1 - x0) / n)]), (B, 1))
        self.M = np.full((B, n), float(p.initialMoney))
        self.S = np.zeros((B, n))
        self.lastD = np.zeros((B, n))
        self.turn = 0
        self.N = int(p.turns)

    @property
    def done(self):
        return self.turn >= self.N

    def obs(self):
        return {
            "x": self.X,
            "m": self.M,
            "budgets": budgets(self.X, self.M, self.p),
            "lastIncentives": self.lastD,
            "turn": self.turn,
            "scores": self.S,
        }

    def step(self, D):
        p = self.p
        D = np.clip(
            np.nan_to_num(D, nan=0.0, posinf=1e9), 0.0, budgets(self.X, self.M, p)
        )
        self.X, self.M = advance(self.X, self.M, D, p)
        self.lastD = D
        if self.turn < self.N - 1:
            self.S += p.w1 * self.X[:, 1:] + p.w2 * self.M
        else:
            self.S += p.w3 * self.X[:, 1:] + p.w4 * self.M
        self.turn += 1


def run(policies, B, p, seats=None):
    """policies: list of n callables f(obs, i) -> (B,) incentives for seat i. Returns scores (B, n)."""
    n = len(policies)
    g = BatchGame(B, n, p)
    while not g.done:
        o = g.obs()
        D = np.stack([pol(o, i) for i, pol in enumerate(policies)], axis=1)
        g.step(D)
    return g.S, g
