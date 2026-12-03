"""Team 5: tuned rule-based agent (no simulation, ~0 ms per turn).

Structure found by evolution-strategy search on a batched simulator (dev/es_rule.py):

1. Opening: bid OPEN_D for the first OPEN_T turns. Everybody starts with share 0 and
   Fbar(0) < 0, so the first bids decide who gets the population (an auction).
2. Defend: pay a fraction GAP_K of the payoff gap to the best rival (rival payoff = base payoff
   + its last incentive, outside option = 0) plus a margin GAP_C, at most CAP_F of the budget.
3. Give up: below share GIVEUP_X a fight is too expensive; keep the money (it scores too).
4. End game: in the last END_L turns, a player with share below LATE_X spends END_F of its money,
   spread over the remaining turns, to grab terminal share (weight w3) cheaply.
"""

PARAMS = {
    "open_d": 4.5,
    "open_t": 1,
    "gap_k": 0.5,
    "gap_c": 0.0,
    "giveup_x": 0.22,
    "cap_f": 0.9,
    "end_l": 19,
    "end_f": 0.3,
    "late_x": 0.05,
}


def _fbar(c, s):
    return c["a"] * s * s + c["b"] * s + c["c"]


def agent(observation, configuration, action=None):
    p = PARAMS
    c = configuration
    i = observation.agentIndex
    k = observation.turn
    x, m, ld = observation.x, observation.m, observation.lastIncentives
    bud = observation.budgets[i]
    n = len(m)
    xi = x[i + 1]
    my = _fbar(c, xi)
    rivals = [_fbar(c, x[j + 1]) + ld[j] for j in range(n) if j != i]
    best = max(rivals + [0.0])
    d = min(max(0.0, p["gap_k"] * (best - my) + p["gap_c"]), p["cap_f"] * bud)
    if xi < p["giveup_x"]:
        d = 0.0
    if k < p["open_t"]:
        d = p["open_d"]
    rem = c["turns"] - k
    if rem <= p["end_l"] and xi < p["late_x"]:
        burst = p["end_f"] * max(m[i], 0.0) / (c["h"] * (xi + c["e"]) * max(rem, 1))
        d = max(d, burst)
    d = float(min(max(d, 0.0), bud))
    if action is not None:
        action.value = d
    return d
