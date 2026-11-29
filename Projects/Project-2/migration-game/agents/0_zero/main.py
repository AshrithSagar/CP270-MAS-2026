"""Example agent: never pays an incentive."""


def agent(observation, configuration, action):
    """Return the incentive d_i = 0 every turn.

    action.value starts at 0 every turn, so even if this agent were too slow it
    would play 0; there is nothing to store.
    """
    return action.value

####################################
