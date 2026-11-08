"""Team 5: model-based lookahead agent.

Every turn the agent simulates the game itself (numpy only, same dynamics as env/dynamics.py)
for a grid of candidate incentives. A candidate is held for HORIZON turns while the other players
keep their last incentives. Each candidate is scored by the score the agent would collect over
those turns plus an estimate of the score still to come (the value of its share and money at the
end of the horizon). The incentive with the best estimate is played.
"""

import numpy as np

HORIZON = 10  # turns a candidate incentive is held in the simulation
STEPS = 6  # minimum RK4 steps per turn in the internal integrator
MAX_STEPS = 60  # cap on the RK4 steps per turn
COARSE = 17  # grid points on [0, budget] in the first search
FINE = 9  # grid points around the best coarse point in the second search
MONEY_VALUE = 4.0  # multiplier on the value of money (tuned: 3-4 best in tournaments)


def _smith(x, F):
    """Smith dynamic V_F(x), same as env.dynamics.smith."""
    gain = np.maximum(F[:, None] - F[None, :], 0.0)
    return gain @ x - x * gain.sum(axis=0)


def _rhs(z, d, P):
    """Right-hand side of the stacked ODE (x, m) with constant incentives d."""
    n = d.shape[0]
    x = z[: n + 1]
    xp = x[1:]
    base = P["a"] * xp * xp + P["b"] * xp + P["c"]
    F = np.concatenate(([0.0], base + d))
    dm = P["r"] * xp * base - (xp + P["e"]) * d
    return np.concatenate((_smith(x, F), dm))


def _advance(x, m, d, P):
    """Integrate one turn of length h with RK4; return the new (x, m).

    The step is shrunk when payoffs differ a lot (large incentives make the Smith flows fast),
    so the explicit integrator stays stable. The population is kept on the simplex.
    """
    n = m.shape[0]
    z = np.concatenate((x, m))
    F = np.concatenate(([0.0], P["a"] * x[1:] ** 2 + P["b"] * x[1:] + P["c"] + d))
    spread = float(F.max() - F.min())
    steps = int(min(MAX_STEPS, max(STEPS, np.ceil(2.0 * P["h"] * (1.0 + spread)))))
    dt = P["h"] / steps
    for _ in range(steps):
        k1 = _rhs(z, d, P)
        k2 = _rhs(z + 0.5 * dt * k1, d, P)
        k3 = _rhs(z + 0.5 * dt * k2, d, P)
        k4 = _rhs(z + dt * k3, d, P)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        z[: n + 1] = np.maximum(z[: n + 1], 0.0)
        z[: n + 1] /= z[: n + 1].sum()
    return z[: n + 1], z[n + 1 :]


def _value(x_i, m_i, s, N, P):
    """Estimated score from state s on: running terms still to come plus the terminal term."""
    remaining = max(N - 1 - s, 0)  # running states after s (states s+1..N-1)
    return (
        remaining * (P["w1"] * x_i + P["w2"] * MONEY_VALUE * m_i)
        + P["w3"] * x_i
        + P["w4"] * MONEY_VALUE * m_i
    )


def _simulate_hold(x, m, i, d_mine, others, k, N, P):
    """Score estimate if this player holds d_mine for HORIZON turns (others keep theirs)."""
    d = others.copy()
    d[i] = d_mine
    xs, ms = x, m
    total = 0.0
    steps = min(HORIZON, N - k)
    for t in range(steps):
        xs, ms = _advance(xs, ms, d, P)
        s = k + t + 1
        if s <= N - 1:
            total += P["w1"] * xs[i + 1] + P["w2"] * ms[i] * MONEY_VALUE
        else:
            total += P["w3"] * xs[i + 1] + P["w4"] * ms[i] * MONEY_VALUE
    end_s = k + steps
    if end_s < N:
        # still turns to play: value the state we end in, excluding the running term already counted
        total += _value(xs[i + 1], ms[i], end_s, N, P)
    return total


def agent(observation, configuration):
    """Return the incentive for this turn chosen by the lookahead."""
    P = {
        key: float(getattr(configuration, key))
        for key in ("a", "b", "c", "e", "r", "h", "w1", "w2", "w3", "w4")
    }
    N = int(configuration.turns)
    i = observation.agentIndex
    k = observation.turn
    x = np.array(observation.x, dtype=float)
    m = np.array(observation.m, dtype=float)
    budgets = np.array(observation.budgets, dtype=float)
    others = np.array(observation.lastIncentives, dtype=float)
    cap = float(budgets[i])
    if cap <= 0.0:
        return 0.0

    def score(d_mine):
        return _simulate_hold(x, m, i, d_mine, others, k, N, P)

    grid = np.linspace(0.0, cap, COARSE)
    values = [score(g) for g in grid]
    best = int(np.argmax(values))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, COARSE - 1)]
    fine = np.linspace(lo, hi, FINE)
    fine_values = [score(g) for g in fine]
    return float(fine[int(np.argmax(fine_values))])


####################################
