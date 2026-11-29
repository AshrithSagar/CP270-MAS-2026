"""Example agent: spends a fixed fraction of its budget every turn."""

# fraction of the admissible budget that is paid as incentive
FRACTION = 0.3


def agent(observation, configuration, action):
    """Return FRACTION times the largest admissible incentive of this turn.

    The choice is also stored in action.value, which is played if the agent
    does not return within the time limit.
    """
    i = observation.agentIndex          # 0-based; this agent owns strategy i + 1
    action.value = FRACTION * observation.budgets[i]
    return action.value

####################################
