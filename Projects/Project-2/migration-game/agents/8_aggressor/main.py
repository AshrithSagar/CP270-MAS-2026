"""Sparring partner: an aggressive agent (stands in for aggressive opponent teams).

Opens with a large bid, then always out-bids the best rival payoff by a margin while money
lasts (at most half of its budget per turn).
"""

OPEN_D = 12.0
MARGIN = 0.15
CAP_F = 0.5


def agent(observation, configuration, action=None):
    c = configuration
    i = observation.agentIndex
    x, ld = observation.x, observation.lastIncentives
    bud = observation.budgets[i]
    f = lambda s: c["a"] * s * s + c["b"] * s + c["c"]
    if observation.turn == 0:
        d = OPEN_D
    else:
        rivals = [f(x[j + 1]) + ld[j] for j in range(len(observation.m)) if j != i]
        d = max(0.0, max(rivals + [0.0]) - f(x[i + 1]) + MARGIN)
        d = min(d, CAP_F * bud)
    d = float(min(max(d, 0.0), bud))
    if action is not None:
        action.value = d
    return d
