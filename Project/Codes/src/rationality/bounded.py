"""Cognitive hierarchy (Camerer, Ho, Chong 2004): depth-limited reasoning.

Level 0 plays a default action. Level k best-responds to a belief about the
population mean, formed from levels h < k with weights proportional to f(h).
The response rule is a parameter, so the classical model (ArgMax) and the
hybrid with logit noise (Logit) are configurations of the same class.
"""
# src/rationality/bounded.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import exp, factorial
from typing import Final, override

from rich.console import Console

from rationality.core import ArgMax, Logit, Response
from rationality.games import PopulationGame, TwoThirdsGame

console: Final = Console()

## ── Depth distributions ──────────────────────────────────────────────────────


class DepthDistribution(ABC):
    """Distribution over reasoning levels k = 0, 1, 2, ..."""

    @abstractmethod
    def pmf(self, k: int) -> float: ...


@dataclass(frozen=True)
class Poisson(DepthDistribution):
    tau: float

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError("tau must be positive")

    @override
    def pmf(self, k: int) -> float:
        return exp(-self.tau) * self.tau**k / factorial(k)


## ── Beliefs ──────────────────────────────────────────────────────────────────


class BeliefRule(ABC):
    """How a level-k player weights the levels it believes others occupy."""

    @abstractmethod
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]: ...


class TruncatedBelief(BeliefRule):
    """Classical CH: others are strictly lower levels, renormalised."""

    @override
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        mass = {h: dist.pmf(h) for h in range(k)}
        total = sum(mass.values())
        if total == 0.0:
            raise ValueError(f"no mass below level {k}")
        return {h: m / total for h, m in mass.items()}


## ── Level zero ───────────────────────────────────────────────────────────────


class LevelZero(ABC):
    """The default action of level 0."""

    @abstractmethod
    def action(self, game: PopulationGame) -> float: ...


class UniformLevelZero(LevelZero):
    """Level 0 plays the mean of a uniform random action."""

    @override
    def action(self, game: PopulationGame) -> float:
        acts = game.actions()
        return sum(acts) / len(acts)


## ── Cognitive hierarchy ──────────────────────────────────────────────────────


@dataclass
class CognitiveHierarchy:
    game: PopulationGame
    dist: DepthDistribution
    belief: BeliefRule = field(default_factory=TruncatedBelief)
    level_zero: LevelZero = field(default_factory=UniformLevelZero)
    response: Response = field(default_factory=ArgMax)
    max_level: int = 10

    def level_choices(self) -> list[float]:
        """x_k: expected action of level k given its belief about others."""
        actions = list(self.game.actions())
        levels = [self.level_zero.action(self.game)]
        for k in range(1, self.max_level + 1):
            belief_mean = self._belief_mean(k, levels)
            utilities = self.game.utilities(belief_mean)
            levels.append(self.response.expected_action(utilities, actions))
        return levels

    def population_mean(self) -> float:
        levels = self.level_choices()
        return sum(self.dist.pmf(k) * x for k, x in enumerate(levels))

    def _belief_mean(self, k: int, levels: list[float]) -> float:
        weights = self.belief.weights(k, self.dist)
        return sum(w * levels[h] for h, w in weights.items())


## ── Demo ─────────────────────────────────────────────────────────────────────


class Demo:
    """Console report: classical CH against the logit-noise hybrid."""

    def __init__(self, tau: float = 1.5) -> None:
        self.game: TwoThirdsGame = TwoThirdsGame()
        self.dist: Poisson = Poisson(tau)

    def run(self) -> None:
        classical = CognitiveHierarchy(self.game, self.dist, response=ArgMax())
        console.print("ArgMax levels:", classical.level_choices())
        console.print("ArgMax population mean:", classical.population_mean())
        for lam in (0.0, 1.0, 10.0):
            hybrid = CognitiveHierarchy(self.game, self.dist, response=Logit(lam))
            console.print(
                f"Logit(lam={lam}) population mean:", hybrid.population_mean()
            )


if __name__ == "__main__":
    Demo().run()
