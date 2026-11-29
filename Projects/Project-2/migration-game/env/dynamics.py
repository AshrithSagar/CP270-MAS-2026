"""Game dynamics of the Migration game, an incentivized population game (see rules.md).

This module only contains the mathematics of the game: payoffs, the Smith
dynamic, the money ODE, the integration of one turn (scipy solve_ivp), the budget rule and a
small `Game` class that plays turns and keeps the score. It knows nothing about
agents, submissions or tournaments; those are built on top of it later.

Notation (lists/arrays are 0-based):
    n         number of players
    x         population state, length n + 1; x[0] is the outside option and
              x[i] is the share of player i (i = 1..n)
    m         money, length n; m[i - 1] belongs to player i
    d         incentives, length n; d[i - 1] belongs to player i

x, m, d (and F) are always numpy float arrays; the Game class creates them that
way, so the functions below use them directly without converting.

All parameter values are read from params.json (see load_params).
Dependencies: numpy and scipy.
"""

import json
import math
import os

import numpy as np
from scipy.integrate import solve_ivp


# Directory of this file; params.json is looked up next to it by default.
HERE = os.path.dirname(os.path.abspath(__file__))

# Names of the parameters the dynamics need. Their VALUES live in params.json only.
REQUIRED_KEYS = [
    "a", "b", "c", "e", "r", "h", "turns", "w1", "w2", "w3", "w4",
    "initialMoney", "initialShare0", "maxIncentive", "odeMethod", "rtol", "atol",
    "logSamplesPerTurn",
]


def load_params(path=None, overrides=None):
    """Read the parameters from params.json.

    params.json groups the parameters (payoffs, money, time, ...); the groups only
    organise the file, so they are flattened into one dict {name: value}.
    `overrides` (a dict) replaces single values afterwards,
    e.g. load_params(overrides={"turns": 10}).

    Raises ValueError if a required parameter is missing or a name appears twice.
    """
    path = path or os.path.join(HERE, "params.json")
    with open(path, encoding="utf-8") as f:
        groups = json.load(f)
    params = {}
    for group in groups.values():
        for key, value in group.items():
            if key in params:
                raise ValueError(f"parameter {key!r} appears twice in {path}")
            params[key] = value
    if overrides:
        params.update(overrides)
    missing = [k for k in REQUIRED_KEYS if k not in params]
    if missing:
        raise ValueError(f"missing parameters in {path}: {missing}")
    return params

####################################


def base_payoffs(x, p):
    """Base payoffs Fbar_i(x) = a x_i^2 + b x_i + c of the players i = 1..n.

    Returns an array of length n (the outside option is not included).
    """
    xp = x[1:]
    return p["a"] * xp**2 + p["b"] * xp + p["c"]

####################################


def payoffs(x, d, p):
    """Full payoff vector F of length n + 1.

    F_0 = 0 (outside option) and F_i = Fbar_i(x) + d_i for the players.
    """
    return np.concatenate([[0.0], base_payoffs(x, p) + d])

####################################


def smith(x, F):
    """Smith dynamic V_F(x) (array of length n + 1).

        V_j = sum_l x_l [F_j - F_l]_+  -  x_j sum_l [F_l - F_j]_+

    Mass flows from every strategy l to every better strategy j at a rate equal
    to the payoff difference. The entries of V sum to zero, so the total mass is
    preserved.
    """
    # gain[j, l] = [F_j - F_l]_+ : rate at which an agent playing l switches to j
    gain = np.maximum(F[:, None] - F[None, :], 0.0)
    inflow = gain @ x                   # sum_l x_l [F_j - F_l]_+
    outflow = x * gain.sum(axis=0)      # x_j sum_l [F_l - F_j]_+
    return inflow - outflow

####################################


def money_rate(x, d, p):
    """Rate of change of the money, dm_i/dt = r x_i Fbar_i(x) - (x_i + e) d_i.

    The first term is the revenue earned from the player's share, the second the
    cost of paying the incentive d_i to the share x_i plus the fixed part e.
    Returns an array of length n.
    """
    xp = x[1:]
    return p["r"] * xp * base_payoffs(x, p) - (xp + p["e"]) * d

####################################


def vector_field(t, z, d, p):
    """Right-hand side of the coupled ODE for the stacked state z = (x, m).

    `t` is the time (unused, the ODE is autonomous; solve_ivp passes it anyway).
    The incentives d are held constant (they only change between turns).
    """
    n = len(d)
    x = z[: n + 1]
    return np.concatenate([smith(x, payoffs(x, d, p)), money_rate(x, d, p)])

####################################


def integrate_turn(x, m, d, p):
    """Integrate the population and the money over one turn of length h.

    Uses scipy.integrate.solve_ivp with the method and tolerances from params.json
    (odeMethod, rtol, atol) and constant incentives d. At the end of the turn,
    round-off is removed from the population state (x >= 0 and sum(x) = 1). The
    money is not clipped and may become negative (see rules.md).

    Besides the end state, the solution is also evaluated at logSamplesPerTurn + 1
    equally spaced times 0, h/S, ..., h within the turn (for the match log).

    Returns (x_next, m_next, traj) where x_next, m_next are numpy arrays and the
    trajectory (solution as a function of time during the turn) is
    traj = {"t": times within the turn, shape (S+1,),
            "x": population states, shape (S+1, n+1),
            "m": money, shape (S+1, n)}.
    """
    n = len(m)
    t_samples = np.linspace(0.0, p["h"], int(p["logSamplesPerTurn"]) + 1)
    sol = solve_ivp(
        vector_field, (0.0, p["h"]), np.concatenate([x, m]), args=(d, p),
        method=p["odeMethod"], rtol=p["rtol"], atol=p["atol"], t_eval=t_samples,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    z = sol.y[:, -1]                    # state at t = h (t_eval always ends at h)
    # remove round-off from the population state
    x_next = np.maximum(z[: n + 1], 0.0)
    x_next /= x_next.sum()
    traj = {"t": sol.t, "x": sol.y[: n + 1].T, "m": sol.y[n + 1:].T}
    return x_next, z[n + 1:], traj

####################################


def budgets(x, m, p):
    """Largest admissible incentive of every player at state (x(k), m(k)).

    Budget rule: 0 <= h (x_i + e) d_i <= m_i and d_i <= maxIncentive, so
        budget_i = min(maxIncentive, m_i / (h (x_i + e))), and at least 0.
    If h (x_i + e) = 0 (possible only when e = 0 and x_i = 0) the cap is maxIncentive.
    Returns an array of length n.
    """
    xp = x[1:]
    denom = p["h"] * (xp + p["e"])
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(denom > 0, m / denom, p["maxIncentive"])
    return np.clip(cap, 0.0, p["maxIncentive"])

####################################


def clip_incentives(actions, caps):
    """Turn the raw actions of the players into admissible incentives.

    A number is clipped to [0, cap_i] (this is not an error; +inf becomes cap_i).
    Anything that is not a usable number (None, NaN, a string, a list, ...) is
    unusable and is replaced by 0.

    Returns (d, failed): an array of incentives and a list of booleans (True = unusable).
    """
    d = np.zeros(len(caps))
    failed = []
    for i, (a, cap) in enumerate(zip(actions, caps)):
        ok = isinstance(a, (int, float, np.integer, np.floating)) and not isinstance(a, bool)
        ok = ok and not math.isnan(a)
        if ok:
            d[i] = min(max(float(a), 0.0), cap)
        failed.append(not ok)
    return d, failed

####################################


class Game:
    """One game between n players with the rules of rules.md.

    Usage:
        game = Game(n=3, load_params(overrides={"turns": 20}))
        while not game.done:
            game.step([0.0, 0.1, 0.2])
        print(game.scores)

    Attributes:
        x, m       current population state x(k) and money m(k)
        turn       current turn k (0-based, 0..N-1); equals N after the game
        scores     score of each player so far
        timeouts   number of turns in which each player exceeded its time limit so far
        errors     number of turns in which each player had no usable action for another
                   reason (exception, not a number, crashed, not loaded) so far
        last_d     incentives applied in the previous turn
        last_traj  trajectory (state vs time) during the previous turn: {"t", "x", "m"} sampled at
                   logSamplesPerTurn + 1 times (absolute time t), None at turn 0
        done       True after the last turn
    """

    def __init__(self, n, params=None):
        """Create a game with n players.

        `params` is a parameter dict from load_params(); if omitted, params.json is read.
        """
        if n < 1:
            raise ValueError("need at least one player")
        self.n = n
        self.p = params if params is not None else load_params()
        self.reset()

    ####################################

    def reset(self):
        """Put the game back to its initial state x(0), m(0) at turn 0."""
        n, p = self.n, self.p
        # outside option gets initialShare0, the rest is split equally among the players
        x0 = float(p["initialShare0"])
        if not 0.0 <= x0 <= 1.0:
            raise ValueError("initialShare0 must be between 0 and 1")
        self.x = np.concatenate([[x0], np.full(n, (1.0 - x0) / n)])
        self.m = np.full(n, float(p["initialMoney"]))
        self.turn = 0
        self.scores = np.zeros(n)
        self.timeouts = np.zeros(n, dtype=int)
        self.errors = np.zeros(n, dtype=int)
        self.last_d = np.zeros(n)
        self.last_traj = None
        self.done = False

    ####################################

    def budgets(self):
        """Largest admissible incentive of every player in the current turn."""
        return budgets(self.x, self.m, self.p)

    ####################################

    def observation(self):
        """The observation shared with all agents at the start of the current turn.

        Field names follow rules.md. Values are plain Python lists (copies), so an
        agent cannot change the game state, and they can later be sent as JSON.
        The per-agent field `agentIndex` is added by the code that calls the agents.
        """
        return {
            "turn": self.turn,
            "x": self.x.tolist(),
            "m": self.m.tolist(),
            "budgets": self.budgets().tolist(),
            "lastIncentives": self.last_d.tolist(),
            "scores": self.scores.tolist(),
            "timeouts": self.timeouts.tolist(),
            "errors": self.errors.tolist(),
        }

    ####################################

    def step(self, actions, timed_out=None):
        """Play one turn with the raw actions of the n players.

        `timed_out` (optional, one boolean per player) tells which players exceeded
        their time limit in this turn; the runner knows this, the game does not.

        1. clip the actions to the budgets (unusable actions are replaced by d = 0),
           and count the timeouts and the errors (unusable actions of players that
           did not time out),
        2. integrate the dynamics over the turn, giving x(k+1), m(k+1),
        3. update the score with the state at the end of the turn:
           w1 x_i(k+1) + w2 m_i(k+1) if this was not the last turn (k < N - 1),
           w3 x_i(N) + w4 m_i(N) if it was the last turn (k = N - 1).
        """
        if self.done:
            raise RuntimeError("the game is over; call reset()")
        if len(actions) != self.n:
            raise ValueError(f"expected {self.n} actions, got {len(actions)}")
        p = self.p
        d, failed = clip_incentives(actions, self.budgets())
        timed_out = np.zeros(self.n, dtype=bool) if timed_out is None else np.array(timed_out, dtype=bool)
        self.timeouts += timed_out
        self.errors += np.array(failed, dtype=bool) & ~timed_out
        self.x, self.m, traj = integrate_turn(self.x, self.m, d, p)
        traj["t"] = traj["t"] + self.turn * p["h"]      # absolute time: turn k starts at kh
        self.last_d = d
        self.last_traj = traj
        if self.turn < p["turns"] - 1:
            # running score with the state at the end of the turn
            self.scores += p["w1"] * self.x[1:] + p["w2"] * self.m
        else:
            # last turn: terminal score only
            self.scores += p["w3"] * self.x[1:] + p["w4"] * self.m
            self.done = True
        self.turn += 1

    ####################################

####################################
