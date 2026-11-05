"""
Cognitive Hierarchy
"""
# src/rationality/ch.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import exp, factorial
from typing import Final, override

from rich.console import Console

console: Final = Console()

## ── Core ─────────────────────────────────────────────────────────────────────

# ── Games ─────────────────────────────────────────────────────────────────────


class Game(ABC):
    """
    A one-player-against-population game.
    Payoff depends on own action and the population mean action.
    """

    @abstractmethod
    def actions(self) -> Sequence[float]: ...

    @abstractmethod
    def payoff(self, own: float, population_mean: float) -> float: ...


@dataclass(frozen=True)
class TwoThirdsGame(Game):
    """Choose x in [0, 100]; closer to (2/3) * mean wins."""

    lo: float = 0.0
    hi: float = 100.0
    grid_size: int = 1001

    @override
    def actions(self) -> Sequence[float]:
        step = (self.hi - self.lo) / (self.grid_size - 1)
        return [self.lo + i * step for i in range(self.grid_size)]

    @override
    def payoff(self, own: float, population_mean: float) -> float:
        return -abs(own - (2.0 / 3.0) * population_mean)


# ── Distributions ─────────────────────────────────────────────────────────────


class DepthDistribution(ABC):
    @abstractmethod
    def pmf(self, k: int) -> float: ...


@dataclass(frozen=True)
class Poisson(DepthDistribution):
    tau: float

    @override
    def pmf(self, k: int) -> float:
        return exp(-self.tau) * self.tau**k / factorial(k)


# ── Beliefs ───────────────────────────────────────────────────────────────────


class BeliefRule(ABC):
    """How a level-k player forms beliefs over others' levels."""

    @abstractmethod
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        """Weights over levels h that a level-k player believes others occupy."""


class TruncatedBelief(BeliefRule):
    """Classical CH: others are strictly lower levels, renormalised."""

    @override
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        mass = {h: dist.pmf(h) for h in range(k)}
        total = sum(mass.values())
        return {h: m / total for h, m in mass.items()}


LevelZero = Callable[[Game], float]


def uniform_mean(game: Game) -> float:
    acts = game.actions()
    return sum(acts) / len(acts)


# ── Best responses ────────────────────────────────────────────────────────────


class BestResponse(ABC):
    """
    Maps a belief about the population mean to a distribution over actions.

    Returns probabilities aligned with game.actions().
    Deterministic rules return a point mass.
    """

    @abstractmethod
    def respond(self, game: Game, belief_mean: float) -> Sequence[float]: ...


@dataclass(frozen=True)
class ArgMax(BestResponse):
    """Classical best response: point mass on the highest-payoff action."""

    @override
    def respond(self, game: Game, belief_mean: float) -> Sequence[float]:
        acts = game.actions()
        scores = [game.payoff(a, belief_mean) for a in acts]
        best = max(range(len(acts)), key=scores.__getitem__)
        return [1.0 if i == best else 0.0 for i in range(len(acts))]


@dataclass(frozen=True)
class Logit(BestResponse):
    """
    Logit (QRE-style) response with precision lam.

    Uses a max-shifted softmax so large lam does not overflow.
    lam = 0 gives the uniform distribution.
    """

    lam: float

    @override
    def respond(self, game: Game, belief_mean: float) -> Sequence[float]:
        acts = game.actions()
        scores = [self.lam * game.payoff(a, belief_mean) for a in acts]
        top = max(scores)
        weights = [exp(s - top) for s in scores]
        total = sum(weights)
        return [w / total for w in weights]


# ── Cognitive Hierarchy ───────────────────────────────────────────────────────


@dataclass
class CognitiveHierarchy:
    game: Game
    dist: DepthDistribution
    belief: BeliefRule = field(default_factory=TruncatedBelief)
    level_zero: LevelZero = uniform_mean
    max_level: int = 10
    response: BestResponse = field(default_factory=ArgMax)

    def level_choices(self) -> list[float]:
        """x_k: expected action of level k, given its belief about others.

        For ArgMax this is the best-response action. For Logit it is the
        mean of the logit distribution, which is what enters the population
        mean.
        """
        acts = self.game.actions()
        x = [self.level_zero(self.game)]
        for k in range(1, self.max_level + 1):
            weights = self.belief.weights(k, self.dist)
            belief_mean = sum(w * x[h] for h, w in weights.items())
            probs = self.response.respond(self.game, belief_mean)
            x.append(sum(p * a for p, a in zip(probs, acts)))
        return x

    def population_mean(self) -> float:
        xs = self.level_choices()
        return sum(self.dist.pmf(k) * xs[k] for k in range(len(xs)))


## ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    game = TwoThirdsGame()
    dist = Poisson(tau=1.5)

    classical = CognitiveHierarchy(game, dist, response=ArgMax())
    console.print("ArgMax levels:", classical.level_choices())
    console.print("ArgMax population mean:", classical.population_mean())

    for lam in (0.0, 1.0, 10.0):
        hybrid = CognitiveHierarchy(game, dist, response=Logit(lam=lam))
        console.print(f"Logit(lam={lam}) population mean:", hybrid.population_mean())
