"""Finite-depth reasoning: level-k and cognitive hierarchy (CH).

Both are instances of one template: level 0 plays a fixed strategy, and level k
responds to a belief built from lower levels. They differ only in that belief.
Swapping the response rule from best response to logit gives the quantal
versions (quantal level-k, quantal CH) without new code.
"""
# src/rationality/models/hierarchy.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import exp, factorial
from typing import override

import numpy as np

from .games import SymmetricGame
from .responses import BestResponse, ResponseRule
from .simplex import Simplex, Vector


class LevelDistribution(ABC):
    """Population shares of reasoning levels 0..K (truncated and renormalised)."""

    @abstractmethod
    def weights(self, max_level: int) -> Vector: ...


@dataclass(frozen=True)
class PoissonLevels(LevelDistribution):
    """Poisson(τ) shares, the CH specification of Camerer, Ho and Chong (2004)."""

    tau: float

    def __post_init__(self) -> None:
        if self.tau < 0.0:
            raise ValueError("τ must be non-negative.")

    @override
    def weights(self, max_level: int) -> Vector:
        raw = np.array(
            [exp(-self.tau) * self.tau**k / factorial(k) for k in range(max_level + 1)]
        )
        return Simplex.normalise(raw)


@dataclass(frozen=True)
class ExplicitLevels(LevelDistribution):
    """User-supplied shares, e.g. estimated level-k type frequencies."""

    shares: tuple[float, ...]

    @override
    def weights(self, max_level: int) -> Vector:
        padded = np.zeros(max_level + 1)
        upto = min(len(self.shares), max_level + 1)
        padded[:upto] = self.shares[:upto]
        return Simplex.normalise(padded)


@dataclass(frozen=True)
class IteratedReasoningModel(ABC):
    """Template for level-based models in a symmetric game."""

    game: SymmetricGame
    levels: LevelDistribution
    response: ResponseRule = field(default_factory=BestResponse)
    max_level: int = 10
    level_zero: Vector | None = None

    @abstractmethod
    def belief_of_level(
        self, level: int, lower: list[Vector], shares: Vector
    ) -> Vector:
        """Belief of a level-`level` player about opponents, given lower levels' strategies."""

    @property
    @abstractmethod
    def label(self) -> str: ...

    def level_strategies(self) -> list[Vector]:
        shares = self.levels.weights(self.max_level)
        base = (
            self.level_zero
            if self.level_zero is not None
            else Simplex.uniform(self.game.action_count)
        )
        strategies: list[Vector] = [base]
        for level in range(1, self.max_level + 1):
            belief = self.belief_of_level(level, strategies, shares)
            strategies.append(self.response.respond(self.game.payoffs_against(belief)))
        return strategies

    def aggregate(self) -> Vector:
        """Predicted population choice distribution: level strategies weighted by level shares."""
        shares = self.levels.weights(self.max_level)
        strategies = self.level_strategies()
        return Simplex.normalise(
            sum(
                (w * s for w, s in zip(shares, strategies, strict=True)),
                start=np.zeros(self.game.action_count),
            )
        )


@dataclass(frozen=True)
class CognitiveHierarchy(IteratedReasoningModel):
    """Level k believes others are levels 0..k-1, in proportions given by the true shares."""

    @override
    def belief_of_level(
        self, level: int, lower: list[Vector], shares: Vector
    ) -> Vector:
        weights = shares[:level]
        if weights.sum() <= 0.0:
            return lower[0]
        weights = weights / weights.sum()
        return sum(
            (w * s for w, s in zip(weights, lower, strict=True)),
            start=np.zeros(lower[0].size),
        )

    @property
    @override
    def label(self) -> str:
        return f"CH [{self.response.label}]"


@dataclass(frozen=True)
class LevelK(IteratedReasoningModel):
    """Level k believes every opponent is level k-1."""

    @override
    def belief_of_level(
        self, level: int, lower: list[Vector], shares: Vector
    ) -> Vector:
        return lower[level - 1]

    @property
    @override
    def label(self) -> str:
        return f"level-k [{self.response.label}]"
