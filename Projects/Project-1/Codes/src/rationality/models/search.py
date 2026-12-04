"""Costly sequential search and satisficing (Simon 1955; McCall 1970; Weitzman 1979).

An agent draws offers X_1, X_2, ... i.i.d. from F, pays `cost` per draw, and stops at some
draw, keeping it (no recall). In the (Π, C, B) language: Π = stopping rules, C = c per draw,
B = the true F. The optimal rule is a satisficing rule: stop at the first X_t ≥ r*, where the
reservation value r* solves E[(X − r*)^+] = c. At r* the value of searching equals r* itself.
"""
# src/rationality/models/search.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from .numerics import Bisection
from .simplex import Vector

type NDArrayBool = np.ndarray[tuple[int], np.dtype[np.bool_]]


class OfferDistribution(ABC):
    """Distribution of offers with bounded support [low, high]."""

    @property
    @abstractmethod
    def low(self) -> float: ...

    @property
    @abstractmethod
    def high(self) -> float: ...

    @abstractmethod
    def survival(self, threshold: float) -> float:
        """P(X ≥ threshold)."""

    @abstractmethod
    def expected_excess(self, threshold: float) -> float:
        """E[(X − threshold)^+], the expected gain over `threshold` from one more draw."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> Vector: ...

    @property
    def mean(self) -> float:
        return self.low + self.expected_excess(self.low)


@dataclass(frozen=True)
class UniformOffers(OfferDistribution):
    lower: float = 0.0
    upper: float = 1.0

    def __post_init__(self) -> None:
        if self.upper <= self.lower:
            raise ValueError("Need lower < upper.")

    @property
    @override
    def low(self) -> float:
        return self.lower

    @property
    @override
    def high(self) -> float:
        return self.upper

    def _clip(self, threshold: float) -> float:
        return min(max(threshold, self.lower), self.upper)

    @override
    def survival(self, threshold: float) -> float:
        return (self.upper - self._clip(threshold)) / (self.upper - self.lower)

    @override
    def expected_excess(self, threshold: float) -> float:
        if threshold < self.lower:
            return self.mean - threshold
        r = self._clip(threshold)
        return (self.upper - r) ** 2 / (2.0 * (self.upper - self.lower))

    @property
    @override
    def mean(self) -> float:
        return 0.5 * (self.lower + self.upper)

    @override
    def sample(self, rng: np.random.Generator, size: int) -> Vector:
        return rng.uniform(self.lower, self.upper, size)


class StoppingRule(ABC):
    """A feasible decision rule of the search problem: whether to stop at the current offer."""

    @abstractmethod
    def accepts(self, offers: Vector) -> NDArrayBool: ...

    @property
    @abstractmethod
    def label(self) -> str: ...


@dataclass(frozen=True)
class SatisficingRule(StoppingRule):
    """Stop at the first offer at or above the aspiration level."""

    aspiration: float

    @override
    def accepts(self, offers: Vector) -> NDArrayBool:
        return offers >= self.aspiration

    @property
    @override
    def label(self) -> str:
        return f"satisfice(r={self.aspiration:.3g})"


@dataclass(frozen=True)
class SearchProblem:
    offers: OfferDistribution
    cost: float

    def __post_init__(self) -> None:
        if self.cost <= 0.0:
            raise ValueError("Search cost must be positive.")

    def reservation_value(self) -> float:
        """r* with E[(X − r*)^+] = c. If even the first draw is not worth more search, r* = low."""
        if self.offers.expected_excess(self.offers.low) <= self.cost:
            return self.offers.low
        return Bisection().root(
            lambda r: self.offers.expected_excess(r) - self.cost,
            self.offers.low,
            self.offers.high,
        )

    def optimal_rule(self) -> SatisficingRule:
        return SatisficingRule(self.reservation_value())

    def value(self, rule: SatisficingRule) -> float:
        """Exact expected net payoff of a satisficing rule: E[X | X ≥ r] − c / P(X ≥ r)."""
        r = max(rule.aspiration, self.offers.low)
        accept = self.offers.survival(r)
        if accept <= 0.0:
            return -np.inf
        conditional_mean = r + self.offers.expected_excess(r) / accept
        return conditional_mean - self.cost / accept


@dataclass(frozen=True)
class SearchOutcome:
    mean_payoff: float
    mean_draws: float
    standard_error: float


@dataclass(frozen=True)
class SearchSimulator:
    """Monte Carlo evaluation of any stopping rule, draw by draw (independent of closed forms)."""

    problem: SearchProblem
    max_draws: int = 10_000

    def run(
        self, rule: StoppingRule, episodes: int, rng: np.random.Generator
    ) -> SearchOutcome:
        kept = np.zeros(episodes)
        draws = np.zeros(episodes)
        active = np.ones(episodes, dtype=bool)
        for _ in range(self.max_draws):
            if not active.any():
                break
            offers = self.problem.offers.sample(rng, int(active.sum()))
            draws[active] += 1.0
            stop = rule.accepts(offers)
            indices = np.flatnonzero(active)
            kept[indices[stop]] = offers[stop]
            active[indices[stop]] = False
        payoffs = kept - self.problem.cost * draws
        return SearchOutcome(
            float(payoffs.mean()),
            float(draws.mean()),
            float(payoffs.std(ddof=1) / np.sqrt(episodes)),
        )
