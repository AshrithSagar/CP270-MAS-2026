"""Finite-population simulation of level-based play in the beauty contest.

The level models in `hierarchy.py` give large-population predictions. Here a finite
group of agents is drawn: each agent gets a level from the level distribution and
plays that level's strategy. One session is one play of the game by the group.
Repeating sessions shows the sampling spread around the prediction and which levels
actually win.
"""
# src/rationality/models/population.py

from dataclasses import dataclass, field

import numpy as np

from .games import BeautyContest
from .hierarchy import IteratedReasoningModel
from .simplex import Vector


@dataclass(frozen=True)
class SessionOutcome:
    """One play of the beauty contest by a finite group."""

    levels: np.ndarray
    choices: Vector
    target: float
    winners: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.choices.mean())


@dataclass(frozen=True)
class BeautyContestSession:
    """N agents with levels drawn from a level model; closest to p x (group mean) wins."""

    model: IteratedReasoningModel
    players: int
    game: BeautyContest = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.model.game, BeautyContest):
            raise TypeError("The level model must be defined on a beauty contest.")
        object.__setattr__(self, "game", self.model.game)

    def play(self, rng: np.random.Generator) -> SessionOutcome:
        shares = self.model.levels.weights(self.model.max_level)
        strategies = self.model.level_strategies()
        levels = rng.choice(shares.size, size=self.players, p=shares)
        grid = self.game.grid
        choices = np.array([rng.choice(grid, p=strategies[level]) for level in levels])
        target = self.game.p * float(choices.mean())
        distance = np.abs(choices - target)
        winners = np.flatnonzero(np.isclose(distance, distance.min()))
        return SessionOutcome(levels, choices, target, winners)


@dataclass(frozen=True)
class SessionStatistics:
    """Aggregates over many sessions: choice histogram, session means and wins by level."""

    outcomes: tuple[SessionOutcome, ...]
    grid: Vector
    max_level: int

    def choice_histogram(self) -> Vector:
        pooled = np.concatenate([o.choices for o in self.outcomes])
        counts = np.array([np.sum(np.isclose(pooled, x)) for x in self.grid], float)
        return counts / counts.sum()

    def session_means(self) -> Vector:
        return np.array([o.mean for o in self.outcomes])

    def win_share_by_level(self) -> Vector:
        """Share of prizes going to each level; ties split the prize."""
        wins = np.zeros(self.max_level + 1)
        for o in self.outcomes:
            for w in o.winners:
                wins[o.levels[w]] += 1.0 / o.winners.size
        return wins / len(self.outcomes)

    def presence_by_level(self) -> Vector:
        """Average number of agents of each level per session."""
        counts = np.zeros(self.max_level + 1)
        for o in self.outcomes:
            counts += np.bincount(o.levels, minlength=self.max_level + 1)
        return counts / len(self.outcomes)

    def win_rate_per_agent(self) -> Vector:
        """Chance that a given agent of each level wins (prize share / head count)."""
        presence = self.presence_by_level()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(presence > 0, self.win_share_by_level() / presence, np.nan)


@dataclass(frozen=True)
class SessionSimulator:
    """Runs many independent sessions with a fixed seed."""

    session: BeautyContestSession
    sessions: int = 2000
    seed: int = 0

    def run(self) -> SessionStatistics:
        rng = np.random.default_rng(self.seed)
        outcomes = tuple(self.session.play(rng) for _ in range(self.sessions))
        return SessionStatistics(
            outcomes, self.session.game.grid, self.session.model.max_level
        )
