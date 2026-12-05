"""Learning foundations for finite depth: level-k and CH as truncated learning processes.

A population starts at level-0 play and, period by period, responds to a belief formed from the
history of play. The belief is a weighted average of past periods; the weights (the memory kernel)
decide which model the trajectory traces:

    last period only            (Cournot best reply)   period t = level-t of level-k
    level shares f(h), h < t    ("primacy" memory)     period t = level-t of CH
    equal weights               (fictitious play)      period t = level-t of CH with uniform shares

This is exact, by induction on t. A *population* whose members stop learning after a random number
of steps K ~ f plays the CH aggregate. Depth is therefore a stopping time, a transient of learning,
while noise (a logit response) changes where learning ends up: the rest point.
"""
# src/rationality/models/depth_learning.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from .games import SymmetricGame
from .hierarchy import LevelDistribution
from .responses import BestResponse, ResponseRule
from .simplex import Simplex, Vector


class MemoryKernel(ABC):
    """Weights on past periods 0..t−1 used to form the belief in period t."""

    @abstractmethod
    def weights(self, period: int) -> Vector: ...

    @property
    @abstractmethod
    def label(self) -> str: ...


class LastPeriod(MemoryKernel):
    """Cournot best-reply dynamics: respond to last period only."""

    @override
    def weights(self, period: int) -> Vector:
        w = np.zeros(period)
        w[-1] = 1.0
        return w

    @property
    @override
    def label(self) -> str:
        return "Cournot"


class EqualMemory(MemoryKernel):
    """Fictitious play: all past periods weigh the same."""

    @override
    def weights(self, period: int) -> Vector:
        return np.full(period, 1.0 / period)

    @property
    @override
    def label(self) -> str:
        return "fictitious play"


@dataclass(frozen=True)
class LevelShareMemory(MemoryKernel):
    """Period h is weighted by the share f(h) of level-h players (renormalised over h < t)."""

    levels: LevelDistribution
    truncation: int = (
        150  # shares beyond this level are negligible for the distributions used
    )

    @override
    def weights(self, period: int) -> Vector:
        known = self.levels.weights(min(period - 1, self.truncation))
        return np.pad(known, (0, period - known.size))

    @property
    @override
    def label(self) -> str:
        return "level-share memory"


@dataclass(frozen=True)
class DepthLearning:
    """Play in period t responds to the kernel-weighted average of periods 0..t−1."""

    game: SymmetricGame
    kernel: MemoryKernel
    response: ResponseRule = field(default_factory=BestResponse)
    level_zero: Vector | None = None

    def trajectory(self, periods: int) -> list[Vector]:
        start = (
            self.level_zero
            if self.level_zero is not None
            else Simplex.uniform(self.game.action_count)
        )
        history = [start]
        for t in range(1, periods + 1):
            past = np.array(history)
            belief = self.kernel.weights(t) @ past
            history.append(self.response.respond(self.game.payoffs_against(belief)))
        return history


@dataclass(frozen=True)
class TruncatedLearners:
    """A population in which each member stops learning after K ~ `stopping` steps."""

    learning: DepthLearning
    stopping: LevelDistribution
    max_steps: int = 10

    def aggregate(self) -> Vector:
        path = self.learning.trajectory(self.max_steps)
        shares = self.stopping.weights(self.max_steps)
        return Simplex.normalise(
            sum(
                (w * s for w, s in zip(shares, path, strict=True)),
                start=np.zeros(path[0].size),
            )
        )
