"""Osawa (2026), *Sampling Logit Equilibrium and Endogenous Payoff Distortion* (arXiv 2603.09539).

A single population plays a game F(x) (here F(x) = A x). A revising agent samples k opponents with
replacement, forms the empirical state w = z/k (z ~ Multinomial(k, x)), and chooses by logit,
P^η_i(w) ∝ exp(F_i(w)/η). The sampling logit rule is L^{k,η}(x) = E[P^η(w)] and a sampling logit
equilibrium (SLE) is a fixed point x = L^{k,η}(x).

Two noise channels in one agent: sampling (a belief operator B) and logit (a cost C).
k → ∞ gives logit QRE; η → 0 gives Osborne–Rubinstein sampling equilibrium.

For large k (their Theorem 1), L ≈ L̃ with L̃_i = (1 + v̂_i + q̂_i) P^η_i, where, with
Σ(x) = diag(x) − x xᵀ and ŷ_i = y_i − Σ_l P_l y_l the logit-weighted deviation,
    v_i = ‖F̂'_i‖²_Σ / (2kη²)   (variance premium),   q_i = ⟨F''_i, Σ⟩ / (2kη)   (curvature premium).
"""
# src/rationality/replications/sampling_logit.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations_with_replacement
from math import lgamma
from typing import override

import numpy as np

from ..models import GridRoots, Simplex
from ..models.simplex import Matrix, Vector


@dataclass(frozen=True)
class SampleSpace:
    """All count vectors z with Σz = k over n actions, for multinomial expectations."""

    actions: int
    size: int

    @cached_property
    def counts(self) -> np.ndarray:
        rows = []
        for combo in combinations_with_replacement(range(self.actions), self.size):
            rows.append(np.bincount(combo, minlength=self.actions))
        return np.array(rows, dtype=float)

    @cached_property
    def log_coefficients(self) -> Vector:
        """log of the multinomial coefficients k! / Π z_i!."""
        k = self.size
        return np.array(
            [lgamma(k + 1) - sum(lgamma(c + 1) for c in z) for z in self.counts]
        )

    def probabilities(self, x: Vector) -> Vector:
        logs = self.counts @ np.log(np.clip(x, 1e-300, None))
        return np.exp(self.log_coefficients + logs)


@dataclass(frozen=True)
class LinearPopulationGame:
    """F(x) = A x: random matching in a symmetric normal-form game."""

    payoffs: Matrix

    def __call__(self, x: Vector) -> Vector:
        return self.payoffs @ x

    def gradient(self, action: int) -> Vector:
        return self.payoffs[action]

    def hessian(self, action: int) -> Matrix:
        n = self.payoffs.shape[0]
        return np.zeros((n, n))


@dataclass(frozen=True)
class LogitRule:
    game: LinearPopulationGame
    noise: float  # η

    def __call__(self, x: Vector) -> Vector:
        return Simplex.softmax(self.game(x) / self.noise)


class SampledChoice(ABC):
    """E[choice(F(z/k))] over samples z ~ Multinomial(k, x), computed exactly by enumeration."""

    game: LinearPopulationGame
    sample_size: int

    @abstractmethod
    def choose(self, payoffs: Vector) -> Vector:
        """Choice probabilities of an agent who believes the population plays its sample."""

    @cached_property
    def _space(self) -> SampleSpace:
        return SampleSpace(self.game.payoffs.shape[0], self.sample_size)

    @cached_property
    def _choices(self) -> Matrix:
        return np.array(
            [self.choose(self.game(z / self.sample_size)) for z in self._space.counts]
        )

    def __call__(self, x: Vector) -> Vector:
        return self._space.probabilities(x) @ self._choices


@dataclass(frozen=True)
class SamplingLogitRule(SampledChoice):
    """L^{k,η}(x) = Σ_z M^k(z | x) P^η(z/k)."""

    game: LinearPopulationGame
    sample_size: int
    noise: float

    @override
    def choose(self, payoffs: Vector) -> Vector:
        return Simplex.softmax(payoffs / self.noise)


@dataclass(frozen=True)
class SamplingBestResponse(SampledChoice):
    """BR^k(x): best response to the sample, ties split equally (the η → 0 limit)."""

    game: LinearPopulationGame
    sample_size: int

    @override
    def choose(self, payoffs: Vector) -> Vector:
        best = payoffs >= payoffs.max() - 1e-12
        return best / best.sum()


@dataclass(frozen=True)
class DeltaApproximation:
    """L̃_i = (1 + v̂_i + q̂_i) P^η_i (Theorem 1), and its two premia."""

    game: LinearPopulationGame
    sample_size: int
    noise: float

    @staticmethod
    def _deviation(values: Vector, weights: Vector) -> Vector:
        return values - weights @ values

    def premia(self, x: Vector) -> tuple[Vector, Vector]:
        k, eta = self.sample_size, self.noise
        p = LogitRule(self.game, eta)(x)
        sigma = np.diag(x) - np.outer(x, x)
        n = x.size
        gradients = np.array([self.game.gradient(i) for i in range(n)])
        relative = gradients - p @ gradients  # rows: F̂'_i
        v = np.einsum("ij,jk,ik->i", relative, sigma, relative) / (2 * k * eta**2)
        q = np.array([np.sum(self.game.hessian(i) * sigma) for i in range(n)]) / (
            2 * k * eta
        )
        return self._deviation(v, p), self._deviation(q, p)

    def __call__(self, x: Vector) -> Vector:
        v_hat, q_hat = self.premia(x)
        return (1.0 + v_hat + q_hat) * LogitRule(self.game, self.noise)(x)

    def variance_term(self, x: Vector) -> Vector:
        """σ̂_i = 2kη² v̂_i, the k- and η-free shape plotted in the paper's Figure 2."""
        v_hat, _ = self.premia(x)
        return 2 * self.sample_size * self.noise**2 * v_hat


@dataclass(frozen=True)
class TwoActionFixedPoints:
    """Fixed points x₁ = L₁(x₁, 1 − x₁) of any rule on a two-action game."""

    grid: int = 4001

    def find(self, rule: SampledChoice | LogitRule | DeltaApproximation) -> list[float]:
        return GridRoots(self.grid).find(
            lambda s: float(rule(np.array([s, 1.0 - s]))[0]) - s, 0.0, 1.0
        )


class CoordinationGame:
    """The paper's running example A = diag(s, t), s > t > 0 (here s = 2, t = 1)."""

    @staticmethod
    def matrix(s: float = 2.0, t: float = 1.0) -> LinearPopulationGame:
        return LinearPopulationGame(np.diag([s, t]))

    @staticmethod
    def unique_for_all_noise(sample_size: int, s: float = 2.0, t: float = 1.0) -> bool:
        """Proposition 5: a unique, globally stable SLE for every η iff s ≥ (k − 1) t."""
        return s >= (sample_size - 1) * t


@dataclass(frozen=True)
class SamplingAgents:
    """Finite-population simulation of sampling logit revision.

    `agents` agents hold actions. Each period a random fraction `revision` of them revise:
    a reviser samples k members of the current population (with replacement), estimates
    the state from the sample, and chooses by logit with noise η. As the population grows,
    the share of each action follows the mean dynamic ẋ = L^{k,η}(x) − x, so the long-run
    shares sit near the SLE that the starting point is attracted to.
    """

    game: LinearPopulationGame
    sample_size: int
    noise: float
    agents: int = 2000
    revision: float = 0.1

    def _logit(self, payoffs: Matrix) -> Matrix:
        scaled = payoffs / self.noise
        scaled -= scaled.max(axis=1, keepdims=True)
        weights = np.exp(scaled)
        return weights / weights.sum(axis=1, keepdims=True)

    def step(self, actions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = self.game.payoffs.shape[0]
        revisers = np.flatnonzero(rng.random(actions.size) < self.revision)
        if revisers.size == 0:
            return actions
        sampled = actions[
            rng.integers(0, actions.size, size=(revisers.size, self.sample_size))
        ]
        estimates = np.stack([(sampled == a).mean(axis=1) for a in range(n)], axis=1)
        probabilities = self._logit(estimates @ self.game.payoffs.T)
        cumulative = probabilities.cumsum(axis=1)
        draws = rng.random((revisers.size, 1))
        updated = actions.copy()
        updated[revisers] = (draws > cumulative).sum(axis=1)
        return updated

    def path(self, start: Vector, periods: int, seed: int = 0) -> Matrix:
        """Shares of each action over time, starting from the state `start`."""
        rng = np.random.default_rng(seed)
        n = self.game.payoffs.shape[0]
        actions = rng.choice(n, size=self.agents, p=start)
        shares = np.empty((periods + 1, n))
        for t in range(periods + 1):
            shares[t] = np.bincount(actions, minlength=n) / self.agents
            if t < periods:
                actions = self.step(actions, rng)
        return shares


@dataclass(frozen=True)
class MixedSamplingRule:
    """Population response when groups of agents use different rules (e.g. sample sizes)."""

    rules: tuple[SampledChoice | LogitRule, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.rules) != len(self.weights) or abs(sum(self.weights) - 1.0) > 1e-12:
            raise ValueError("One weight per rule, summing to one.")

    def __call__(self, x: Vector) -> Vector:
        return sum(
            (w * rule(x) for rule, w in zip(self.rules, self.weights, strict=True)),
            np.zeros_like(x),
        )


@dataclass(frozen=True)
class BirthDeathSelection:
    """Long-run behaviour of a finite population in a two-action game.

    One agent revises per step, using `rule` on the current state. The number of agents
    on action 1 is then a birth-death chain, whose stationary distribution is exact:
    π(n+1)/π(n) = up(n)/down(n+1).
    """

    rule: SampledChoice | LogitRule
    agents: int

    def _choose_first(self, n: int) -> float:
        share = n / self.agents
        return float(self.rule(np.array([share, 1.0 - share]))[0])

    def log_stationary(self) -> Vector:
        """Unnormalised log stationary weights of 0..agents agents on action 1."""
        n_agents = self.agents
        logs = [0.0]
        for n in range(n_agents):
            up = (n_agents - n) / n_agents * self._choose_first(n)
            down = (n + 1) / n_agents * (1.0 - self._choose_first(n + 1))
            logs.append(logs[-1] + np.log(up) - np.log(down))
        return np.array(logs)

    def log10_time_ratio(self) -> float:
        """log10 of (time with a majority on action 2) / (time with a majority on action 1)."""
        logs = self.log_stationary()
        shares = np.arange(self.agents + 1) / self.agents
        second = np.logaddexp.reduce(logs[shares < 0.5])
        first = np.logaddexp.reduce(logs[shares > 0.5])
        return float((second - first) / np.log(10.0))
