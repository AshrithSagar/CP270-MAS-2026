"""Migration game agent: receding-horizon MPC with an exact batched simulator and
model-selected opponent predictions.

Structure of the game this exploits (a=-3, b=3, c=-0.1): F(0) < 0, so nobody joins without an
incentive, but past x ~ 0.035 a strategy grows on its own (critical mass). a + b = 0 makes
F(x) = F(1-x), so in a pair every split is an equilibrium and bought share is kept. Below
x = 0.5 payoff rises with share, so crowds are rich-get-richer and only two players survive.

Every turn:
  1. Opponent models. For each rival, six simple policies are scored on how well they
     predicted its past incentives: zero / repeat last / fraction of budget / halving /
     defend (pays in proportion to share it just lost) / catch-up (pays while behind the
     leader). The two best form two weighted scenarios. With 3+ players a pessimistic
     scenario where every rival chases the leader is added. Turn 0 averages fixed openings.
  2. Plan. My incentive for every remaining turn. Candidates: zero, last turn's plan shifted
     by one turn, a grid of bids for this turn, and "wait tau turns, then pulse" plans (so
     waiting for a rival to burn its money is representable).
  3. Rollout. Every candidate is simulated to the end of the game for every scenario in one
     numpy batch (RK4, Smith dynamic + money, budgets and clipping as in the rules) and
     scored with the exact score formula, minus a penalty for money below a reserve.
  4. Search. Grid, then a batched pattern search that scales or shifts blocks of turns
     (1, 1, 2, 4, 8, ...) until the deadline. action.value always holds the best incentive
     found so far, and batches are sized from a measured cost, so a turn stays in time.
  5. Safety. Never commit more than SPEND_FRAC of my money in one turn (budgets come from the
     share at the start of a turn, but the share and the cost can jump during it).

Timing safety (the official run is 1 CPU / 1 GB):
  * Search stops at DEADLINE_FRAC * actTimeout; any simulation still running at
    HARD_FRAC * actTimeout is aborted mid-way and the best answer so far is played.
  * numpy's math library is limited to one thread (no CPU-quota stalls in a 1-CPU container).
  * Opponent-model bookkeeping only looks at the last WINDOW turns, so it does not grow with N.
  * The numeric code is run once at import time so the first real turn is not slowed down.

Only numpy is used. MG_DEADLINE (seconds of search per turn) can be lowered for local tests.
"""

import os
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # only effective if numpy is not loaded yet

import numpy as np

DEADLINE_FRAC = 0.45  # search budget per turn, as a fraction of actTimeout
HARD_FRAC = 0.70  # abort any simulation still running at this fraction of actTimeout
DEADLINE_ENV = os.environ.get("MG_DEADLINE")  # seconds; local tests only
WINDOW = 40  # turns of history used to rank opponent models (0.7^40 ~ 1e-6)
END_BLOCK = 2  # turns in the end-game block
DELAYS = (1, 2, 3, 5, 8, 12, 18, 25)  # "wait, then pulse" candidates
PULSES = (0.5, 1.0, 2.0, 3.0, 5.0)
GRID = np.array(
    [
        0.0,
        0.1,
        0.12,
        0.15,
        0.2,
        0.3,
        0.45,
        0.6,
        0.8,
        1.0,
        1.3,
        1.7,
        2.2,
        3.0,
        4.0,
        6.0,
        9.0,
        14.0,
        20.0,
    ]
)
FACTORS = np.array([0.0, 0.5, 0.8, 0.92, 1.08, 1.25, 2.0])
ADDS = np.array([0.03, 0.15, 0.6])
# opening scenarios (turn 0): every rival plays (model, parameter) with weight
OPENINGS = [
    ((0, 0.0), 0.25),  # never pays
    ((1, 1.0), 0.25),  # pays 1.0 every turn
    ((2, 0.3), 0.25),  # pays 30 % of its budget every turn (the rules' example)
    ((3, 2.0), 0.25),
]  # pays 2.0 now, half as much each turn after
MODEL_ERR_DECAY = 0.7
GANG_WEIGHT = 0.3  # crowds: weight of the scenario where every rival chases the leader
GANG_LEVEL = 0.5  # incentive each rival pays in that scenario while it is behind
SPEND_FRAC = 0.25  # never commit more than this fraction of my money in one turn
RESERVE = 0.3  # planning penalty when simulated money drops below this
RESERVE_PEN = 1.0

_mem = {
    "turn": None,
    "plan": None,
    "idx": None,
    "bud": [],
    "d": [],
    "x": [],
    "key": None,
    "row_cost": 2e-5,
}


# ------------------------------------------------------------------ simulator
class _Sim:
    def __init__(self, P, n):
        self.a, self.b, self.c = P["a"], P["b"], P["c"]
        self.e, self.r, self.h = P["e"], P["r"], P["h"]
        self.dmax = P["maxIncentive"]
        self.n = n

    def base(self, xp):
        return (self.a * xp + self.b) * xp + self.c

    def budgets(self, X, M):
        den = self.h * (X[:, 1:] + self.e)
        with np.errstate(divide="ignore", invalid="ignore"):
            cap = np.where(den > 0, M / den, self.dmax)
        return np.clip(cap, 0.0, self.dmax)

    def rhs(self, X, D):
        xp = X[:, 1:]
        base = self.base(xp)
        F = np.empty_like(X)
        F[:, 0] = 0.0
        F[:, 1:] = base + D
        G = F[:, :, None] - F[:, None, :]  # G[b, j, l] = F_j - F_l
        np.maximum(G, 0.0, out=G)
        dX = (G * X[:, None, :]).sum(axis=2) - X * G.sum(axis=1)
        dM = self.r * xp * base - (xp + self.e) * D
        return dX, dM

    def advance(self, X, M, D):
        """Integrate one turn with constant incentives D (RK4, step count from stiffness)."""
        F = self.base(X[:, 1:]) + D
        spread = max(float(F.max()), 0.0) - min(float(F.min()), 0.0)
        steps = int(
            min(40, max(2, np.ceil(0.9 * self.h * (self.n + 1) * (spread + 0.3))))
        )
        dt = self.h / steps
        for _ in range(steps):
            k1x, k1m = self.rhs(X, D)
            k2x, k2m = self.rhs(X + 0.5 * dt * k1x, D)
            k3x, k3m = self.rhs(X + 0.5 * dt * k2x, D)
            k4x, k4m = self.rhs(X + dt * k3x, D)
            X = X + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            M = M + dt / 6.0 * (k1m + 2 * k2m + 2 * k3m + k4m)
            np.maximum(X, 0.0, out=X)
            X /= X.sum(axis=1, keepdims=True)
        return X, M


# ------------------------------------------------------------------ plans
def _blocks(R):
    """Block index of each remaining turn: 1, 1, 2, 4, 8, ... turns, then an end block."""
    idx = np.zeros(R, dtype=int)
    end = max(R - END_BLOCK, 0)
    starts, s, L = [], 0, 1
    while s < end:
        starts.append(s)
        s += L
        if len(starts) > 1:
            L *= 2
    b = -1
    for t in range(end):
        if b + 1 < len(starts) and t >= starts[b + 1]:
            b += 1
        idx[t] = b
    idx[end:] = b + 1
    return idx, int(idx.max()) + 1


# ------------------------------------------------------------------ opponent models
# model codes: 0 zero, 1 constant p, 2 fraction p of current budget, 3 p * 0.5^(t+1),
# 4 defend: p * (share lost during the previous turn), 5 catch-up: p while behind the leader
NMODELS = 6
BEHIND = 1e-3


def _behind(xp):
    """For each player (last axis), 1 if its share is below the best rival share."""
    srt = np.sort(xp, axis=-1)
    top = srt[..., -1:]
    second = srt[..., -2:-1] if xp.shape[-1] > 1 else np.zeros_like(top)
    best_rival = np.where(xp >= top, second, top)
    return (xp < best_rival - BEHIND).astype(float)


def _catchup_level(mem, j):
    """Weighted mean incentive of rival j in the turns it played while behind the leader."""
    T = len(mem["d"])
    num = den = 0.0
    for t in range(max(0, T - WINDOW), T):
        if _behind(np.asarray(mem["x"][t][1:]))[j] > 0:
            w = MODEL_ERR_DECAY ** (T - 1 - t)
            num += w * mem["d"][t][j]
            den += w
    return num / den if den > 0 else 0.0


def _predict_one(code, d_prev, bud_prev, bud_now, loss, gain, behind=0.0, level=0.0):
    if code == 5:
        return level * behind
    if code == 0:
        return 0.0
    if code == 1:
        return d_prev
    if code == 2:
        return d_prev / bud_prev * bud_now if bud_prev > 1e-9 else d_prev
    if code == 3:
        return 0.5 * d_prev
    return gain * loss


def _defend_gain(mem, j):
    """Least-squares gain G of d_j(t) = G * max(0, x_j(t-1) - x_j(t)), weighted to recent turns."""
    T = len(mem["d"])
    num = den = 0.0
    for t in range(max(1, T - WINDOW), T):
        w = MODEL_ERR_DECAY ** (T - 1 - t)
        loss = max(mem["x"][t - 1][j + 1] - mem["x"][t][j + 1], 0.0)
        num += w * loss * mem["d"][t][j]
        den += w * loss * loss
    return float(np.clip(num / (den + 1e-6), 0.0, 200.0))


def _scenarios(mem, i, n, k):
    """List of (codes[n], params[n], weight) scenarios for the rivals."""
    if n == 1:
        return [(np.zeros(1, int), np.zeros(1), 1.0)]
    if k == 0 or len(mem["d"]) == 0:
        return [(np.full(n, code), np.full(n, par), w) for (code, par), w in OPENINGS]
    d_last = mem["d"][-1]  # d(k-1)
    bud_last = mem["bud"][-1] if len(mem["bud"]) >= 1 else np.zeros(n)  # budgets(k-1)
    bud_now = mem["bud_now"]
    ranks, gains = [], []
    for j in range(n):
        err = np.zeros(NMODELS)
        G = _defend_gain(mem, j) if j != i else 0.0
        lv = _catchup_level(mem, j) if j != i else 0.0
        gains.append((G, lv))
        # past one-step predictions: predict d(t) from d(t-1), budgets(t-1), budgets(t)
        T = len(mem["d"])
        for t in range(max(1, T - WINDOW), T):
            w = MODEL_ERR_DECAY ** (T - 1 - t)
            loss = max(mem["x"][t - 1][j + 1] - mem["x"][t][j + 1], 0.0)
            beh = _behind(np.asarray(mem["x"][t][1:]))[j]
            for code in range(NMODELS):
                pr = _predict_one(
                    code,
                    mem["d"][t - 1][j],
                    mem["bud"][t - 1][j],
                    mem["bud"][t][j],
                    loss,
                    G,
                    beh,
                    lv,
                )
                err[code] += w * (pr - mem["d"][t][j]) ** 2
        if T < 2:
            err = np.array([0.5, 0.0, 0.2, 0.3, 0.4, 0.45])  # prior: repeat last first
        if G <= 0.0:
            err[4] = np.inf  # never lost share: defend model is untested
        ranks.append(np.argsort(err + 1e-9 * np.arange(NMODELS)))
    scen = []
    for s, w in ((0, 0.7), (1, 0.3)):
        codes = np.array([ranks[j][s] for j in range(n)])
        pars = np.zeros(n)
        for j in range(n):
            c = codes[j]
            if c == 1:
                pars[j] = d_last[j]
            elif c == 2:
                pars[j] = d_last[j] / bud_last[j] if bud_last[j] > 1e-9 else 0.0
            elif c == 3:
                pars[j] = d_last[j]
            elif c == 4:
                pars[j] = gains[j][0]
            elif c == 5:
                pars[j] = gains[j][1]
        codes[i] = 0
        scen.append((codes, pars, w))
    if n >= 3:
        lv = np.array([max(g[1], GANG_LEVEL) for g in gains])
        codes = np.full(n, 5)
        codes[i] = 0
        scen = [(c, p, w * (1 - GANG_WEIGHT)) for c, p, w in scen] + [
            (codes, lv, GANG_WEIGHT)
        ]
    return scen


# ------------------------------------------------------------------ rollout
class _Abort(Exception):
    """Raised when a simulation would run past the hard time limit."""


def _rollout(sim, P, x, m, k, N, i, plans, idx, scen, xprev, hard_stop=float("inf")):
    """Weighted mean remaining score of player i for every plan (C, R)."""
    n = sim.n
    C, S = plans.shape[0], len(scen)
    B = C * S
    X = np.tile(np.asarray(x, float), (B, 1))
    M = np.tile(np.asarray(m, float), (B, 1))
    own = np.repeat(plans, S, axis=0)
    codes = np.tile(np.array([s[0] for s in scen]), (C, 1))
    pars = np.tile(np.array([s[1] for s in scen]), (C, 1))
    wts = np.array([s[2] for s in scen])
    total = np.zeros(B)
    R = N - k
    Xprev = np.tile(np.asarray(xprev, float), (B, 1))
    for t in range(R):
        if time.perf_counter() > hard_stop:
            raise _Abort()
        bud = sim.budgets(X, M)
        D = np.where(codes == 1, pars, 0.0)
        D = np.where(codes == 2, pars * bud, D)
        D = np.where(codes == 3, pars * 0.5 ** (t + 1), D)
        D = np.where(codes == 4, pars * np.maximum(Xprev[:, 1:] - X[:, 1:], 0.0), D)
        if n > 1:
            D = np.where(codes == 5, pars * _behind(X[:, 1:]), D)
        Xprev = X
        D[:, i] = np.minimum(own[:, t], SPEND_FRAC * bud[:, i])
        D = np.minimum(np.maximum(D, 0.0), bud)
        X, M = sim.advance(X, M, D)
        total -= RESERVE_PEN * np.maximum(RESERVE - M[:, i], 0.0)
        if k + t < N - 1:
            total += P["w1"] * X[:, i + 1] + P["w2"] * M[:, i]
        else:
            total += P["w3"] * X[:, i + 1] + P["w4"] * M[:, i]
    return (total.reshape(C, S) * wts).sum(axis=1) / wts.sum()


# ------------------------------------------------------------------ agent
def agent(observation, configuration, action=None):
    t0 = time.perf_counter()
    try:
        act_timeout = float(configuration["actTimeout"])
    except Exception:
        act_timeout = 1.0
    stop = t0 + (float(DEADLINE_ENV) if DEADLINE_ENV else DEADLINE_FRAC * act_timeout)
    hard = t0 + HARD_FRAC * act_timeout
    i = int(observation["agentIndex"])
    k = int(observation["turn"])
    x = np.array(observation["x"], float)
    m = np.array(observation["m"], float)
    bud = np.array(observation["budgets"], float)
    lastD = np.array(observation["lastIncentives"], float)
    n = len(m)
    cap = float(bud[i])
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

    # ---- memory (a new game, or a restart after a timeout, starts fresh)
    mem = _mem
    key = (n, i)
    fresh = mem["key"] != key or mem["turn"] != k - 1
    if k == 0 or mem["key"] != key:
        mem.update(turn=None, plan=None, idx=None, bud=[], d=[], x=[], key=key)
    if k > 0:
        if fresh:
            mem["bud"], mem["d"], mem["x"] = [], [], []
        else:
            mem["d"].append(lastD.copy())  # d(k-1), pairs with bud(k-1)
    warm = None
    if not fresh and mem["plan"] is not None and len(mem["plan"]) == R + 1:
        warm = mem["plan"][1:].copy()
    masks = [idx == b for b in range(nb)]  # pattern search moves whole blocks
    mem["bud_now"] = bud
    mem["turn"] = k

    fallback = 1.0 if k == 0 else (float(warm[0]) if warm is not None else 0.0)
    fallback = float(min(max(fallback, 0.0), SPEND_FRAC * cap))
    if action is not None:
        action.value = fallback
    d_play = fallback
    best = warm if warm is not None else np.zeros(R)
    try:
        if cap > 0.0:
            sim = _Sim(P, n)
            scen = _scenarios(mem, i, n, k)
            xprev = mem["x"][-1] if mem["x"] else x
            S = len(scen)
            # seconds per (row x remaining turn); a cold start guesses high, then measures
            row_cost = mem["row_cost"] if mem.get("row_n") == n else 2e-5
            mem["row_n"] = n

            def evaluate(plans):
                nonlocal row_cost
                ts = time.perf_counter()
                v = _rollout(sim, P, x, m, k, N, i, plans, idx, scen, xprev, hard)
                row_cost = 0.7 * row_cost + 0.3 * (time.perf_counter() - ts) / (
                    plans.shape[0] * S * R
                )
                return v

            def fits(C):
                return time.perf_counter() + 1.3 * row_cost * C * S * R < stop

            # stage 1: zero plan, warm plan, grid on the first block (rest = warm or zero)
            rests = [np.zeros(R)] + ([warm] if warm is not None else [])
            cands = [np.zeros(R)] + ([warm.copy()] if warm is not None else [])
            for g in GRID[GRID <= cap + 1e-9]:
                for rest in rests:
                    c = rest.copy()
                    c[0] = g
                    cands.append(c)
            cands = np.array(cands)
            order = np.argsort(
                np.abs(cands[:, 0] - fallback)
            )  # closest to fallback first
            cands = cands[order]
            delayed = []
            for tau in DELAYS:
                if tau < R:
                    for pz in PULSES:
                        c = np.zeros(R)
                        c[tau] = pz
                        delayed.append(c)
            if delayed:  # evaluated right after the first chunks
                cands = np.concatenate([cands[:8], np.array(delayed), cands[8:]])
            best_v = -np.inf
            chunk = 4
            pos = 0
            while pos < len(cands):
                C = min(chunk, len(cands) - pos)
                if not fits(C):
                    break
                v = evaluate(cands[pos : pos + C])
                j = int(np.argmax(v))
                if v[j] > best_v:
                    best, best_v = cands[pos + j].copy(), float(v[j])
                    d_play = float(min(max(best[0], 0.0), SPEND_FRAC * cap))
                    if action is not None:
                        action.value = d_play
                pos += C
                chunk = 24

            # stage 2: batched pattern search over all blocks
            scale = 1.0
            while np.isfinite(best_v):
                variants = []
                for mk in masks:
                    for f in FACTORS:
                        c = best.copy()
                        c[mk] = best[mk] * (1 + (f - 1) * scale) if f > 0 else 0.0
                        variants.append(c)
                    for ad in ADDS * scale:
                        c = best.copy()
                        c[mk] = best[mk] + ad
                        variants.append(c)
                        c = best.copy()
                        c[mk] = np.maximum(best[mk] - ad, 0.0)
                        variants.append(c)
                V = np.minimum(np.array(variants), P["maxIncentive"])
                V[:, 0] = np.minimum(V[:, 0], cap)
                V = np.unique(V, axis=0)
                if not fits(len(V)):
                    if len(V) > 16 and fits(16):
                        V = V[
                            np.random.default_rng(k).choice(len(V), 16, replace=False)
                        ]
                    else:
                        break
                v = evaluate(V)
                j = int(np.argmax(v))
                if v[j] > best_v + 1e-9:
                    best, best_v = V[j].copy(), float(v[j])
                    d_play = float(min(max(best[0], 0.0), SPEND_FRAC * cap))
                    if action is not None:
                        action.value = d_play
                else:
                    scale *= 0.5
                    if scale < 0.05:
                        break
            mem["row_cost"] = row_cost
    except Exception:
        pass
    mem["plan"], mem["idx"] = np.asarray(best, float), idx
    mem["bud"].append(bud.copy())
    mem["x"].append(x.copy())
    d_play = float(min(max(d_play, 0.0), SPEND_FRAC * cap))
    if action is not None:
        action.value = d_play
    return d_play


# ------------------------------------------------------------------ warm-up at import
def _warmup():
    """Run every numeric code path once (import has a 30 s limit, turns have 1 s)."""
    P = {
        "a": -3.0,
        "b": 3.0,
        "c": -0.1,
        "e": 0.08,
        "r": 1.0,
        "h": 0.1,
        "maxIncentive": 20.0,
        "w1": 1.0,
        "w2": 1.0,
        "w3": 1.0,
        "w4": 1.0,
    }
    for n in (1, 3):
        sim = _Sim(P, n)
        x = np.r_[0.4, np.full(n, 0.6 / n)]
        idx, _ = _blocks(4)
        scen = [(np.array([5] + [4] * (n - 1)), np.full(n, 0.5), 1.0)]
        _rollout(sim, P, x, np.ones(n), 0, 4, 0, np.ones((2, 4)), idx, scen, x)


try:
    _warmup()
except Exception:
    pass
