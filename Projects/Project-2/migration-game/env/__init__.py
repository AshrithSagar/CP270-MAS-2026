"""Game environment of the Migration game, an incentivized population game (see rules.md).

    dynamics.py   payoffs, Smith dynamic, money ODE, integration, budget, Game class
    params.json   parameter values (read by load_params)

The main entry points are re-exported here, so callers can write

    from env import Game, load_params
"""

from .dynamics import Game, load_params

__all__ = ["Game", "load_params"]
