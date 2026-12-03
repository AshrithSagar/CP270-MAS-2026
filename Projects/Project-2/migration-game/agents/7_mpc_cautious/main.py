"""Team 7: cautious MPC = 4_mpc with a retaliating prior opponent model.

Same planner as 4_mpc, but before an opponent has shown its behaviour it is assumed to
retaliate: it closes 60% of any payoff gap (catch-up style), so the planner avoids starting
expensive incentive wars it cannot win. Strong prior (RIDGE) so it only fades with evidence.

Original description of the planner:

Every turn the agent re-plans its whole remaining incentive schedule (receding-horizon MPC):

* Plan: piecewise-constant incentives on blocks of growing length (1, 2, 4, 8, ... turns) up to
  the end of the game, plus a separate block for the last END_BLOCK turns (end-game grab).
* Rollout: every candidate plan is simulated to the END of the game (numpy RK4, same dynamics as
  env/dynamics.py, all candidates in one batch) and scored with the exact score formula.
* Opponents: each opponent j is modelled as a linear feedback policy
      d_j = clip(beta_j . [1, gap_j, budget_j, lastIncentive_j], 0, budget_j)
  where gap_j is how far j's base payoff lies below the best rival payoff. beta_j is refitted
  every turn by ridge regression on everything j has played so far, shrunk towards "repeat your
  last incentive". This captures constant, proportional-to-budget and catch-up style opponents.
* Opening (no history yet): the plan is evaluated against several hypotheses for the opponents'
  first bid and the average is maximised (robust to unknown opponents).
* Search: warm start from last turn's plan (shifted), a grid on the first block, random
  perturbations, then local refinement while time is left. action.value always holds the best
  incentive found so far, so a slow turn never plays 0.
"""

import os
import time

import numpy as np

# seconds of search per turn (actTimeout is 1.0 s); MG_TIME_BUDGET only speeds up local tests
TIME_BUDGET = float(os.environ.get("MG_TIME_BUDGET", 0.5))
END_BLOCK = 6  # turns in the separate end-game block
OPEN_BIDS = (0.0, 1.0, 3.0, 8.0)  # hypotheses for the opponents' opening bid
RIDGE = 8.0  # strength of the prior opponent model
PRIOR = (0.0, 0.6, 0.0, 0.4)  # prior beta: retaliate (close 60% of the payoff gap)
RESERVE = (
    0.2  # money below this is penalised in planning (a broke player cannot defend)
)
RESERVE_PEN = 0.5  # penalty per turn per unit of money below RESERVE
HYSTERESIS = 0.03  # a new plan must beat the old one by this much (avoids jitter)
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

_mem = {"plan": None, "turn": -1, "hist": {}, "prev": None}


# ---------------------------------------------------------------- dynamics (batched)
def _fbar(P, s):
    return P["a"] * s * s + P["b"] * s + P["c"]


def _rhs(X, M, D, P):
    xp = X[:, 1:]
    base = _fbar(P, xp)
    F = np.concatenate((np.zeros((X.shape[0], 1)), base + D), axis=1)
    gain = np.maximum(F[:, :, None] - F[:, None, :], 0.0)
    dX = np.einsum("bjl,bl->bj", gain, X) - X * gain.sum(axis=1)
    dM = P["r"] * xp * base - (xp + P["e"]) * D
    return dX, dM


def _advance(X, M, D, P, fine=True):
    xp = X[:, 1:]
    F = np.concatenate((np.zeros((X.shape[0], 1)), _fbar(P, xp) + D), axis=1)
    spread = float(np.max(F.max(1) - F.min(1)))
    # RK4 is stable for dt * rate < ~2.8; the Smith rates grow like (n + 1) * payoff spread
    k = 1.0 if fine else 0.7
    steps = int(min(60, max(1, np.ceil(k * P["h"] * (1.0 + spread) * X.shape[1]))))
    dt = P["h"] / steps
    for _ in range(steps):
        a1, b1 = _rhs(X, M, D, P)
        a2, b2 = _rhs(X + 0.5 * dt * a1, M + 0.5 * dt * b1, D, P)
        a3, b3 = _rhs(X + 0.5 * dt * a2, M + 0.5 * dt * b2, D, P)
        a4, b4 = _rhs(X + dt * a3, M + dt * b3, D, P)
        X = X + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        M = M + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        X = np.maximum(X, 0.0)
        X = X / X.sum(1, keepdims=True)
    return X, M


def _budgets(X, M, P):
    den = P["h"] * (X[:, 1:] + P["e"])
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(den > 0, M / den, P["maxIncentive"])
    return np.clip(cap, 0.0, P["maxIncentive"])


def _features(X, M, D_last, bud, P):
    """Features [1, gap, budget, last] of every player, shape (B, n, 4)."""
    n = M.shape[1]
    F = _fbar(P, X[:, 1:]) + D_last
    base = _fbar(P, X[:, 1:])
    if n > 1:
        # best payoff among the rivals of each player (and the outside option 0)
        srt = np.sort(F, axis=1)
        top, second = srt[:, -1:], srt[:, -2:-1]
        best_rival = np.where(F >= top, second, top)
    else:
        best_rival = np.zeros_like(F)
    gap = np.maximum(best_rival, 0.0) - base
    return np.stack(
        (np.ones_like(gap), gap, np.minimum(bud, P["maxIncentive"]), D_last), axis=2
    )


# ---------------------------------------------------------------- opponent model
def _fit(hist):
    """Ridge fit of beta for one opponent, prior = repeat last incentive."""
    prior = np.array(PRIOR, float)
    if not hist:
        return prior
    Phi = np.array([h[0] for h in hist])
    y = np.array([h[1] for h in hist])
    w = 0.93 ** np.arange(len(hist))[::-1]  # recent turns count more
    scale = np.array([1.0, 1.0, 0.2, 1.0])  # budget is large, regularise it more
    reg = 0.1 * RIDGE * np.diag(1.0 / scale**2)  # shrink towards the prior
    A = (Phi * w[:, None]).T @ Phi + reg
    bvec = (Phi * w[:, None]).T @ y + reg @ prior
    try:
        return np.linalg.solve(A, bvec)
    except np.linalg.LinAlgError:
        return prior


# ---------------------------------------------------------------- planning
def _blocks(R):
    """Block index of every remaining turn: lengths 1,2,4,8,... and a final end-game block."""
    idx = np.zeros(R, dtype=int)
    end = max(R - END_BLOCK, 0)
    b, t, L = 0, 0, 1
    while t < end:
        idx[t : min(t + L, end)] = b
        t += L
        L *= 2
        b += 1
    idx[end:] = b
    return idx, b + 1


def _rollout(x, m, lastD, k, N, i, plans, betas, open_bids, P, fine):
    """Exact remaining score of player i for every plan (C, nb) and every opening hypothesis."""
    n = len(m)
    C = plans.shape[0]
    H = len(open_bids) if open_bids is not None else 1
    R = N - k
    idx, _ = _blocks(R)
    X = np.tile(x, (C * H, 1))
    M = np.tile(m, (C * H, 1))
    L = np.tile(lastD, (C * H, 1))
    own = np.repeat(plans, H, axis=0)  # rows: plan c, hypothesis h
    total = np.zeros(C * H)
    for t in range(R):
        bud = _budgets(X, M, P)
        if t == 0 and open_bids is not None:
            D = np.tile(np.asarray(open_bids, float), C)[:, None] * np.ones((1, n))
        else:
            Phi = _features(X, M, L, bud, P)
            D = np.einsum("bjf,jf->bj", Phi, betas)
        D[:, i] = own[:, idx[t]]
        D = np.clip(D, 0.0, bud)
        X, M = _advance(X, M, D, P, fine)
        L = D
        total -= RESERVE_PEN * np.maximum(RESERVE - M[:, i], 0.0)
        if k + t < N - 1:
            total += P["w1"] * X[:, i + 1] + P["w2"] * M[:, i]
        else:
            total += P["w3"] * X[:, i + 1] + P["w4"] * M[:, i]
    return total.reshape(C, H).mean(axis=1)


def agent(observation, configuration, action=None):
    t0 = time.perf_counter()
    i = int(observation.agentIndex)
    k = int(observation.turn)
    bud = np.array(observation.budgets, float)
    cap = float(bud[i])
    x = np.array(observation.x, float)
    m = np.array(observation.m, float)
    lastD = np.array(observation.lastIncentives, float)
    n = len(m)
    P = {
        key: float(configuration[key])
        for key in (
            "a",
            "b",
            "c",
            "e",
            "r",
            "h",
            "w1",
            "w2",
            "w3",
            "w4",
            "maxIncentive",
        )
    }
    N = int(configuration["turns"])
    R = N - k
    idx, nb = _blocks(R)

    # ---- memory (lost after a timeout restart: then we just start fresh)
    mem = _mem
    if mem["turn"] != k - 1 or mem["plan"] is None:
        mem["hist"] = {} if k == 0 else mem["hist"]
        warm = None
    else:
        # shift old plan by one turn: re-map old blocks to new blocks
        old_plan, old_idx = mem["plan"]
        per_turn = old_plan[old_idx][1:] if len(old_idx) > 1 else np.zeros(R)
        warm = np.array(
            [per_turn[idx == b].mean() if np.any(idx == b) else 0.0 for b in range(nb)]
        )
    # record what the opponents did last turn (features of the state they saw)
    if mem["prev"] is not None and mem["turn"] == k - 1:
        px, pm, pL, pbud = mem["prev"]
        Phi = _features(px[None], pm[None], pL[None], pbud[None], P)[0]
        for j in range(n):
            if j != i:
                mem["hist"].setdefault(j, []).append((Phi[j], lastD[j]))
    mem["prev"] = (x, m, lastD, bud)
    mem["turn"] = k

    fallback = 0.0 if warm is None else float(min(max(warm[0], 0.0), cap))
    if action is not None:
        action.value = fallback
    if cap <= 0.0:
        mem["plan"] = (np.zeros(nb), idx)
        return 0.0

    betas = np.array(
        [_fit(mem["hist"].get(j, [])) if j != i else np.zeros(4) for j in range(n)]
    )
    open_bids = OPEN_BIDS if (k == 0 and n > 1) else None
    rng = np.random.default_rng(k * 7919 + i)
    try:
        # ---- stage 1: grid on first block x a few shapes for the rest
        rest_shapes = [np.zeros(nb)]
        if warm is not None:
            rest_shapes.append(warm.copy())
        rest_shapes.append(np.full(nb, 0.3))
        cands = []
        for shape in rest_shapes:
            for g in GRID[GRID <= cap + 1e-9]:
                c = shape.copy()
                c[0] = g
                cands.append(c)
        if warm is not None:
            cands.insert(0, warm.copy())
        cands = np.array(cands)
        vals = _rollout(x, m, lastD, k, N, i, cands, betas, open_bids, P, fine=False)
        if warm is not None:
            vals[0] += HYSTERESIS  # keep the old plan unless clearly beaten
        j = int(np.argmax(vals))
        best, best_v = cands[j].copy(), vals[j]
        if action is not None:
            action.value = float(min(best[0], cap))
        # ---- stage 2: local random search on all blocks while time is left
        sigma = 0.5
        last_iter = (
            time.perf_counter() - t0
        )  # stage 1 cost: upper bound for one iteration
        while time.perf_counter() - t0 + 1.2 * last_iter < TIME_BUDGET:
            t_it = time.perf_counter()
            C = 24
            noise = np.exp(sigma * rng.standard_normal((C, nb)))
            pert = best[None, :] * noise + 0.05 * np.abs(
                rng.standard_normal((C, nb))
            ) * (rng.random((C, nb)) < 0.3)
            pert *= rng.random((C, nb)) > 0.1  # sometimes switch a block off
            pert = np.minimum(pert, P["maxIncentive"])
            v = _rollout(x, m, lastD, k, N, i, pert, betas, open_bids, P, fine=False)
            jj = int(np.argmax(v))
            if v[jj] > best_v:
                best, best_v = pert[jj].copy(), v[jj]
                if action is not None:
                    action.value = float(min(best[0], cap))
            else:
                sigma = max(0.1, sigma * 0.85)
            last_iter = time.perf_counter() - t_it
    except (ArithmeticError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        best = np.zeros(nb) if warm is None else warm
    mem["plan"] = (best, idx)
    d = float(min(max(best[0], 0.0), cap))
    if action is not None:
        action.value = d
    return d
