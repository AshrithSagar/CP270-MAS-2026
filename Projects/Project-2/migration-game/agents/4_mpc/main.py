"""Team 4: model-predictive control (MPC) with learned opponent models.

Each turn the agent does three things:

1. LEARN   Fit a simple model of every opponent from what it has played so far:
               d_j = beta_j . [1, gap_j, budget_j, last_d_j]     (clipped to [0, budget_j])
           gap_j = how far j's base payoff is below the best rival payoff. This one formula
           covers constant, proportional-to-budget and catch-up style opponents.

2. PLAN    A plan is our incentive for every remaining turn, piecewise constant on blocks of
           1, 2, 4, 8, ... turns plus one end-game block (the last END_BLOCK turns). Each
           candidate plan is simulated to the END of the game, with the opponents following
           their models, and gets its exact remaining score.

3. SEARCH  Try a grid of incentives for the first block, then randomly perturb the best plan
           while time is left. Play the first block of the best plan. Next turn, start from
           this plan again (shifted by one turn).

Crowds (CROWD or more players, and Fbar(0) = c <= 0 so nobody joins for free): the early game
is a war of attrition that rarely beats keeping the money (doing nothing scores 10.9), so the
agent plays 0 and only watches (the opponent models keep learning) until the last CROWD_LATE
turns, then plans a cheap end-game grab.
Measured on the course tournament schedule: crowd games 79 -> 91 points (8 matches), with far
less variance; pairs and single games are unchanged.

Safety: action.value always holds the best incentive found so far (a timeout never plays 0),
plans that let our money drop below RESERVE are penalised (a broke player cannot defend its
share), and at turn 0, when nothing is known about the opponents, plans are scored against
several guesses of their opening bids.
"""

import os
import time

import numpy as np

# ---------------------------------------------------------------- settings
TIME_BUDGET = float(
    os.environ.get("MG_TIME_BUDGET", 0.5)
)  # s of search per turn (limit 1.0 s)
END_BLOCK = 6  # turns in the separate end-game block of a plan
OPEN_BIDS = (0.0, 1.0, 3.0, 8.0)  # guesses for the opponents' bids at turn 0
GRID = np.array(
    [
        0.0,
        0.02,
        0.05,
        0.1,
        0.15,
        0.25,
        0.4,
        0.6,
        0.9,
        1.3,
        2.0,
        3.0,
        5.0,
        8.0,
        12.0,
        20.0,
    ]
)
RESERVE = 0.2  # money below this is penalised in planning ...
RESERVE_PENALTY = 0.5  # ... by this much per turn and unit of money missing
HYSTERESIS = 0.03  # a new plan must beat last turn's plan by this much
CROWD = 4  # with this many players or more ...
CROWD_LATE = 5  # ... play 0 and only watch, except in the last CROWD_LATE turns
PRIOR = np.array(
    [0.0, 0.0, 0.0, 1.0]
)  # opponent model before any data: "repeat last incentive"
RIDGE = 3.0  # how strongly the opponent model is pulled to PRIOR
FORGET = 0.93  # weight of older observations in the opponent fit
PERTURB_SIZE = 24  # plans per random-search step

PARAM_NAMES = ("a", "b", "c", "e", "r", "h", "w1", "w2", "w3", "w4", "maxIncentive")


# ---------------------------------------------------------------- game dynamics (batched)
# All arrays have one row per simulated game: X (rows, n+1) shares, M (rows, n) money,
# D (rows, n) incentives. Same equations as env/dynamics.py.


def base_payoff(P, share):
    return P["a"] * share**2 + P["b"] * share + P["c"]


def budgets(P, X, M):
    """Largest admissible incentive: m / (h (x + e)), capped at maxIncentive."""
    denom = P["h"] * (X[:, 1:] + P["e"])
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(denom > 0, M / denom, P["maxIncentive"])
    return np.clip(cap, 0.0, P["maxIncentive"])


def derivatives(P, X, M, D):
    """Smith dynamic for the shares and the money ODE."""
    base = base_payoff(P, X[:, 1:])
    F = np.concatenate((np.zeros((len(X), 1)), base + D), axis=1)  # F_0 = 0
    gain = np.maximum(F[:, :, None] - F[:, None, :], 0.0)  # [F_j - F_l]_+
    dX = np.einsum("bjl,bl->bj", gain, X) - X * gain.sum(axis=1)
    dM = P["r"] * X[:, 1:] * base - (X[:, 1:] + P["e"]) * D
    return dX, dM


def play_turn(P, X, M, D):
    """Integrate one turn of length h with RK4."""
    F = np.concatenate((np.zeros((len(X), 1)), base_payoff(P, X[:, 1:]) + D), axis=1)
    spread = float(np.max(F.max(axis=1) - F.min(axis=1)))
    # RK4 is stable while dt * rate < ~2.8, and the Smith rates grow like (n + 1) * spread
    steps = int(min(60, max(1, np.ceil(0.7 * P["h"] * (1.0 + spread) * X.shape[1]))))
    dt = P["h"] / steps
    for _ in range(steps):
        x1, m1 = derivatives(P, X, M, D)
        x2, m2 = derivatives(P, X + dt / 2 * x1, M + dt / 2 * m1, D)
        x3, m3 = derivatives(P, X + dt / 2 * x2, M + dt / 2 * m2, D)
        x4, m4 = derivatives(P, X + dt * x3, M + dt * m3, D)
        X = X + dt / 6 * (x1 + 2 * x2 + 2 * x3 + x4)
        M = M + dt / 6 * (m1 + 2 * m2 + 2 * m3 + m4)
        X = np.maximum(X, 0.0)
        X = X / X.sum(axis=1, keepdims=True)
    return X, M


# ---------------------------------------------------------------- opponent model
def features(P, X, M, last_D, bud):
    """[1, gap, budget, last incentive] of every player, shape (rows, n, 4)."""
    base = base_payoff(P, X[:, 1:])
    F = base + last_D  # payoffs the players offered last turn
    if M.shape[1] > 1:
        # best payoff among each player's rivals: the top one, or the second for the leader
        ranked = np.sort(F, axis=1)
        top, second = ranked[:, -1:], ranked[:, -2:-1]
        best_rival = np.where(F >= top, second, top)
    else:
        best_rival = np.zeros_like(F)
    gap = np.maximum(best_rival, 0.0) - base  # the outside option pays 0
    return np.stack(
        (np.ones_like(gap), gap, np.minimum(bud, P["maxIncentive"]), last_D), axis=2
    )


def fit_opponent(history):
    """Weighted ridge regression d ~ beta . features, shrunk towards PRIOR."""
    if not history:
        return PRIOR
    Phi = np.array([f for f, _ in history])
    d = np.array([d for _, d in history])
    w = FORGET ** np.arange(len(history))[::-1]  # recent turns count more
    scale = np.array([1.0, 1.0, 0.2, 1.0])  # budgets are large: shrink harder
    reg = 0.1 * RIDGE * np.diag(1.0 / scale**2)
    A = (Phi * w[:, None]).T @ Phi + reg
    b = (Phi * w[:, None]).T @ d + reg @ PRIOR
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return PRIOR


# ---------------------------------------------------------------- plans
def plan_blocks(turns_left):
    """Block number of every remaining turn: blocks of 1, 2, 4, 8, ... turns, then END_BLOCK."""
    block_of_turn = np.zeros(turns_left, dtype=int)
    end = max(turns_left - END_BLOCK, 0)
    block, start, length = 0, 0, 1
    while start < end:
        block_of_turn[start : min(start + length, end)] = block
        start += length
        length *= 2
        block += 1
    block_of_turn[end:] = block
    return block_of_turn, block + 1


def shift_plan(plan, old_blocks, new_blocks, n_new):
    """Last turn's plan, one turn later, expressed on this turn's blocks."""
    per_turn = plan[old_blocks][1:]
    return np.array(
        [
            per_turn[new_blocks == b].mean() if np.any(new_blocks == b) else 0.0
            for b in range(n_new)
        ]
    )


def evaluate(s, plans, betas, open_bids):
    """Our exact remaining score for every plan (rows of `plans`), simulated to the end.

    With open_bids (turn 0), every plan is played once per guess of the opponents' first bid
    and the scores are averaged.
    """
    P, i, k, N = s["P"], s["i"], s["turn"], s["N"]
    guesses = len(open_bids) if open_bids is not None else 1
    rows = len(plans) * guesses
    X = np.tile(s["x"], (rows, 1))
    M = np.tile(s["m"], (rows, 1))
    last_D = np.tile(s["last_d"], (rows, 1))
    own = np.repeat(plans, guesses, axis=0)
    block_of_turn, _ = plan_blocks(N - k)
    total = np.zeros(rows)
    for t in range(N - k):
        bud = budgets(P, X, M)
        if t == 0 and open_bids is not None:
            D = np.tile(np.asarray(open_bids, float), len(plans))[:, None] * np.ones(
                (1, len(s["m"]))
            )
        else:
            D = np.einsum("rjf,jf->rj", features(P, X, M, last_D, bud), betas)
        D[:, i] = own[:, block_of_turn[t]]
        D = np.clip(D, 0.0, bud)
        X, M = play_turn(P, X, M, D)
        last_D = D
        total -= RESERVE_PENALTY * np.maximum(RESERVE - M[:, i], 0.0)
        if k + t < N - 1:  # running score ...
            total += P["w1"] * X[:, i + 1] + P["w2"] * M[:, i]
        else:  # ... or terminal score after the last turn
            total += P["w3"] * X[:, i + 1] + P["w4"] * M[:, i]
    return total.reshape(len(plans), guesses).mean(axis=1)


# ---------------------------------------------------------------- search
def grid_candidates(n_blocks, warm, cap):
    """First block from GRID, the rest zero / last turn's plan / a small constant."""
    tails = (
        [np.zeros(n_blocks)]
        + ([warm] if warm is not None else [])
        + [np.full(n_blocks, 0.3)]
    )
    cands = [warm] if warm is not None else []  # last turn's plan itself comes first
    for tail in tails:
        for g in GRID[GRID <= cap + 1e-9]:
            c = tail.copy()
            c[0] = g
            cands.append(c)
    return np.array(cands)


def perturb(best, rng, sigma, max_incentive):
    """Random variations of the best plan: multiplicative noise, small nudges, blocks off."""
    C, nb = PERTURB_SIZE, len(best)
    plans = best[None, :] * np.exp(sigma * rng.standard_normal((C, nb)))
    plans += 0.05 * np.abs(rng.standard_normal((C, nb))) * (rng.random((C, nb)) < 0.3)
    plans *= rng.random((C, nb)) > 0.1
    return np.minimum(plans, max_incentive)


def search(s, warm, betas, open_bids, action, t0):
    """Best plan found within TIME_BUDGET; action.value tracks its first incentive."""
    cap, n_blocks = s["cap"], s["n_blocks"]

    def report(plan):
        if action is not None:
            action.value = float(min(plan[0], cap))

    # stage 1: grid on the first block
    cands = grid_candidates(n_blocks, warm, cap)
    values = evaluate(s, cands, betas, open_bids)
    if warm is not None:
        values[0] += HYSTERESIS  # keep the old plan unless clearly beaten
    j = int(np.argmax(values))
    best, best_value = cands[j].copy(), values[j]
    report(best)

    # stage 2: random local search while another step fits in the time budget
    rng = np.random.default_rng(s["turn"] * 7919 + s["i"])
    sigma = 0.5
    step_time = time.perf_counter() - t0  # stage 1 bounds the cost of one step
    while time.perf_counter() - t0 + 1.2 * step_time < TIME_BUDGET:
        t_step = time.perf_counter()
        plans = perturb(best, rng, sigma, s["P"]["maxIncentive"])
        values = evaluate(s, plans, betas, open_bids)
        j = int(np.argmax(values))
        if values[j] > best_value:
            best, best_value = plans[j].copy(), values[j]
            report(best)
        else:
            sigma = max(0.1, sigma * 0.85)  # no progress: search closer
        step_time = time.perf_counter() - t_step
    return best


# ---------------------------------------------------------------- memory between turns
# Kept in the agent process; lost if the process is restarted after a timeout (we then just
# start fresh: no warm start, no opponent history).
memory = {"turn": -1, "plan": None, "blocks": None, "history": {}, "last_state": None}


def remember_opponents(s):
    """Store (features of the state they saw, incentive they chose) for every opponent."""
    if memory["last_state"] is None or memory["turn"] != s["turn"] - 1:
        if s["turn"] == 0:
            memory["history"] = {}
        return
    x, m, last_d, bud = memory["last_state"]
    Phi = features(s["P"], x[None], m[None], last_d[None], bud[None])[0]
    for j in range(len(s["m"])):
        if j != s["i"]:
            memory["history"].setdefault(j, []).append((Phi[j], s["last_d"][j]))


# ---------------------------------------------------------------- agent
def agent(observation, configuration, action=None):
    t0 = time.perf_counter()
    P = {key: float(configuration[key]) for key in PARAM_NAMES}
    N, k = int(configuration["turns"]), int(observation.turn)
    i = int(observation.agentIndex)
    bud = np.array(observation.budgets, float)
    blocks, n_blocks = plan_blocks(N - k)
    s = {
        "P": P,
        "N": N,
        "turn": k,
        "i": i,
        "cap": float(bud[i]),
        "n_blocks": n_blocks,
        "x": np.array(observation.x, float),
        "m": np.array(observation.m, float),
        "last_d": np.array(observation.lastIncentives, float),
    }

    # warm start: last turn's plan, if we still have it
    warm = None
    if memory["turn"] == k - 1 and memory["plan"] is not None:
        warm = shift_plan(memory["plan"], memory["blocks"], blocks, n_blocks)
    remember_opponents(s)
    memory.update(turn=k, last_state=(s["x"], s["m"], s["last_d"], bud))

    if action is not None:  # safe answer before any search
        action.value = 0.0 if warm is None else float(min(max(warm[0], 0.0), s["cap"]))
    if len(s["m"]) >= CROWD and N - k > CROWD_LATE and P["c"] <= 0.0:
        # crowds are a war of attrition that rarely beats keeping the money (0_zero scores
        # 10.9): stay out, keep learning the opponents, and plan only the end game.
        # Only when nobody joins for free (Fbar(0) = c <= 0): with free entry (c > 0),
        # staying out would give the population away, so then plan normally.
        memory.update(plan=np.zeros(n_blocks), blocks=blocks)
        if action is not None:
            action.value = 0.0
        return 0.0
    if s["cap"] <= 0.0:  # no money: nothing to decide
        memory.update(plan=np.zeros(n_blocks), blocks=blocks)
        return 0.0

    betas = np.array(
        [
            fit_opponent(memory["history"].get(j, [])) if j != i else np.zeros(4)
            for j in range(len(s["m"]))
        ]
    )
    open_bids = OPEN_BIDS if (k == 0 and len(s["m"]) > 1) else None
    try:
        best = search(s, warm, betas, open_bids, action, t0)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        best = np.zeros(n_blocks) if warm is None else warm

    memory.update(plan=best, blocks=blocks)
    d = float(min(max(best[0], 0.0), s["cap"]))
    if action is not None:
        action.value = d
    return d
