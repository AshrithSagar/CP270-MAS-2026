"""Team 3: model-based lookahead agent.

Every turn the agent simulates the game itself (numpy only, same dynamics as env/dynamics.py)
for a grid of candidate incentives. All candidates are simulated together as one batch. A candidate
is held for HORIZON turns while the other players keep their last incentives. Each candidate is
scored by the score the agent would collect over those turns plus an estimate of the score still
to come (the value of its share and money at the end of the horizon). The incentive with the best
estimate is played.

The decision has a wall-clock budget (TIME_BUDGET) well below actTimeout. If it runs out, the agent
falls back to repeating its last incentive, so it never misses the deadline.
"""

import time

import numpy as np

HORIZON = 10  # turns a candidate incentive is held in the simulation
STEPS = 6  # minimum RK4 steps per turn in the internal integrator
MAX_STEPS = 60  # cap on the RK4 steps per turn (large payoff spreads need more steps)
COARSE = 17  # grid points on [0, budget] in the first search
FINE = 9  # grid points around the best coarse point in the second search
MONEY_VALUE = 4.0  # multiplier on the value of money (tuned: 3-4 best in tournaments)
TIME_BUDGET = 0.25  # seconds per decision; actTimeout is 0.5 s


def _rhs(Z, D, P):
    """Right-hand side of the stacked ODE (x, m) for a batch of candidates.

    Z has one row per candidate: [x_0..x_n, m_1..m_n]; D holds the incentives of the same rows.
    Same equations as env.dynamics (Smith dynamic and money ODE).
    """
    n = D.shape[1]
    X = Z[:, : n + 1]
    xp = X[:, 1:]
    base = P["a"] * xp * xp + P["b"] * xp + P["c"]
    F = np.concatenate((np.zeros((X.shape[0], 1)), base + D), axis=1)
    # gain[c, j, l] = [F_j - F_l]_+
    gain = np.maximum(F[:, :, None] - F[:, None, :], 0.0)
    inflow = np.einsum("cjl,cl->cj", gain, X)  # sum_l x_l [F_j - F_l]_+
    outflow = X * gain.sum(axis=1)  # x_j sum_l [F_l - F_j]_+
    dm = P["r"] * xp * base - (xp + P["e"]) * D
    return np.concatenate((inflow - outflow, dm), axis=1)


def _advance(X, M, D, P):
    """Integrate one turn of length h with RK4 for every candidate row at once."""
    n = M.shape[1]
    Z = np.concatenate((X, M), axis=1)
    xp = X[:, 1:]
    F = np.concatenate(
        (np.zeros((X.shape[0], 1)), P["a"] * xp * xp + P["b"] * xp + P["c"] + D), axis=1
    )
    spread = float(np.max(F.max(axis=1) - F.min(axis=1)))
    steps = int(
        min(MAX_STEPS, max(STEPS, np.ceil(1.0 * P["h"] * (1.0 + spread) * X.shape[1])))
    )  # stable for many players
    dt = P["h"] / steps
    for _ in range(steps):
        k1 = _rhs(Z, D, P)
        k2 = _rhs(Z + 0.5 * dt * k1, D, P)
        k3 = _rhs(Z + 0.5 * dt * k2, D, P)
        k4 = _rhs(Z + dt * k3, D, P)
        Z = Z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        Xn = np.maximum(Z[:, : n + 1], 0.0)
        Z[:, : n + 1] = Xn / Xn.sum(axis=1, keepdims=True)
    return Z[:, : n + 1], Z[:, n + 1 :]


def _value(x_i, m_i, s, N, P):
    """Estimated score from state s on: running terms still to come plus the terminal term."""
    remaining = max(N - 1 - s, 0)  # running states after s (states s+1..N-1)
    return (
        remaining * (P["w1"] * x_i + P["w2"] * MONEY_VALUE * m_i)
        + P["w3"] * x_i
        + P["w4"] * MONEY_VALUE * m_i
    )


def _scores(x, m, i, cands, others, k, N, P):
    """Score estimate for each candidate incentive of this player, held for HORIZON turns."""
    C = len(cands)
    X = np.tile(x, (C, 1))
    M = np.tile(m, (C, 1))
    D = np.tile(others, (C, 1))
    D[:, i] = cands
    total = np.zeros(C)
    turns = min(HORIZON, N - k)
    for t in range(turns):
        X, M = _advance(X, M, D, P)
        s = k + t + 1
        if s <= N - 1:
            total += P["w1"] * X[:, i + 1] + P["w2"] * MONEY_VALUE * M[:, i]
        else:
            total += P["w3"] * X[:, i + 1] + P["w4"] * MONEY_VALUE * M[:, i]
    end_s = k + turns
    if end_s < N:
        # still turns to play: value the state we end in (its running term is already counted)
        total += _value(X[:, i + 1], M[:, i], end_s, N, P)
    return total


def agent(observation, configuration, action=None):
    """Return the incentive for this turn chosen by the lookahead."""
    started = time.perf_counter()
    i = observation.agentIndex
    k = observation.turn
    budgets = np.array(observation.budgets, dtype=float)
    cap = float(budgets[i])
    if cap <= 0.0:
        return 0.0
    # fallback if the search is cut short: repeat last turn's incentive (clipped to the budget)
    fallback = min(max(float(observation.lastIncentives[i]), 0.0), cap)
    try:
        P = {
            key: float(getattr(configuration, key))
            for key in ("a", "b", "c", "e", "r", "h", "w1", "w2", "w3", "w4")
        }
        N = int(configuration.turns)
        x = np.array(observation.x, dtype=float)
        m = np.array(observation.m, dtype=float)
        others = np.array(observation.lastIncentives, dtype=float)

        if action is not None:
            action.value = fallback
        grid = np.linspace(0.0, cap, COARSE)
        values = _scores(x, m, i, grid, others, k, N, P)
        best = int(np.argmax(values))
        if action is not None:
            action.value = float(grid[best])
        if time.perf_counter() - started > TIME_BUDGET:
            return float(grid[best])
        lo = grid[max(best - 1, 0)]
        hi = grid[min(best + 1, COARSE - 1)]
        fine = np.linspace(lo, hi, FINE)
        fine_values = _scores(x, m, i, fine, others, k, N, P)
        d = float(fine[int(np.argmax(fine_values))])
        return d if np.isfinite(d) else fallback
    except (ArithmeticError, ValueError, FloatingPointError):
        return fallback


####################################
