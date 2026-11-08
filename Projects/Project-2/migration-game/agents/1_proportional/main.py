"""Example agent: spends a fixed fraction of its budget every turn."""

# fraction of the admissible budget that is paid as incentive
FRACTION = 0.3


def agent(observation, configuration):
    """Return FRACTION times the largest admissible incentive of this turn."""
    i = observation.agentIndex          # 0-based; this agent owns strategy i + 1
    return FRACTION * observation.budgets[i]

####################################
