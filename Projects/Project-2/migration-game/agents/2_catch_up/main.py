"""Example agent: pays more when its share is behind the best opponent.

It uses the configuration (the parameters from env/params.json) to compute the
payoffs, and offers just enough incentive to match the best opponent's payoff.
"""


def agent(observation, configuration):
    """Return the incentive that lifts this player's payoff to the best opponent's payoff."""
    c = configuration
    i = observation.agentIndex
    x, last_d = observation.x, observation.lastIncentives

    def base_payoff(share):
        """Fbar = a share^2 + b share + c (payoff without incentive)."""
        return c.a * share**2 + c.b * share + c.c

    ####################################

    my_payoff = base_payoff(x[i + 1])
    # payoffs of the opponents, assuming they repeat last turn's incentives
    others = [base_payoff(x[j + 1]) + last_d[j] for j in range(len(observation.m)) if j != i]
    best = max(others, default=0.0)
    d = max(0.0, best - my_payoff)
    return min(d, observation.budgets[i])

####################################
