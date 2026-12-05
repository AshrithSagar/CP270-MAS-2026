"""Gui and Taşkesen (2026), *Statistical Equilibrium of Optimistic Beliefs* (arXiv 2502.09569 v3).

Payoffs carry shocks ξ with known action-wise marginals F_i but unknown dependence (copula).
An optimistic player picks the copula that maximises E[max_i (u_i + ξ_i)]. With marginal belief
sets this gives the closed-form upper envelope

    V̄(u) = max_{p ∈ Δ} p·u + Σ_i ∫_{1−p_i}^{1} F_i^{-1}(t) dt,

so the response is the maximiser of a concave regularised utility (a cost C in our language),
and an SE-OB is a Nash equilibrium of the regularised game (their Theorem 4.9).

Three marginal families have explicit responses (their Examples 4.11–4.13):
    exponential → weighted softmax (logit when weights are equal),
    uniform     → sparsemax((u + θ)/γ)  (exact zeros: options can be dropped),
    Pareto(q)   → argmax p·u − γ/(q−1) Σ η_i[(p_i/η_i)^q − p_i/η_i], solved here by its KKT conditions.
"""
# src/rationality/replications/optimistic_beliefs.py

from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import override

import numpy as np

from ..models import BimatrixGame, Bisection, GridRoots, ResponseRule, Simplex
from ..models.simplex import Vector


class Sparsemax:
    """Euclidean projection onto the probability simplex (Martins and Astudillo 2016)."""

    @staticmethod
    def threshold(scores: Vector) -> float:
        z = np.sort(scores)[::-1]
        cumulative = np.cumsum(z) - 1.0
        ranks = np.arange(1, z.size + 1)
        support = z - cumulative / ranks > 0.0
        size = int(ranks[support][-1])
        return float(cumulative[size - 1] / size)

    @classmethod
    def project(cls, scores: Vector) -> Vector:
        return np.maximum(scores - cls.threshold(scores), 0.0)


class MarginalResponse(ResponseRule):
    """Response of an optimistic player whose payoff shocks have the given marginals."""

    @property
    @abstractmethod
    def scale(self) -> float:
        """γ: the scale of the shocks; γ → 0 gives best response, γ → ∞ uniform play."""

    @abstractmethod
    def with_scale(self, scale: float) -> MarginalResponse: ...


def _weights(weights: Vector | None, size: int) -> Vector:
    return np.ones(size) if weights is None else weights


@dataclass(frozen=True)
class ExponentialMarginals(MarginalResponse):
    """Shifted exponential shocks ⇒ weighted softmax η_i e^{u_i/γ} / Σ_j η_j e^{u_j/γ} (Example 4.11)."""

    gamma: float
    weights: Vector | None = None

    @override
    def respond(self, payoffs: Vector) -> Vector:
        eta = _weights(self.weights, payoffs.size)
        return Simplex.normalise(eta * Simplex.softmax(payoffs / self.gamma))

    @property
    @override
    def scale(self) -> float:
        return self.gamma

    @override
    def with_scale(self, scale: float) -> ExponentialMarginals:
        return ExponentialMarginals(scale, self.weights)

    @property
    @override
    def label(self) -> str:
        return f"logit (γ={self.gamma:g})"


@dataclass(frozen=True)
class UniformMarginals(MarginalResponse):
    """ξ_i ~ U[θ_i − γ/2, θ_i + γ/2] ⇒ sparsemax((u + θ)/γ) (Example 4.12)."""

    gamma: float
    locations: Vector | None = None

    @override
    def respond(self, payoffs: Vector) -> Vector:
        theta = np.zeros(payoffs.size) if self.locations is None else self.locations
        return Sparsemax.project((payoffs + theta) / self.gamma)

    @property
    @override
    def scale(self) -> float:
        return self.gamma

    @override
    def with_scale(self, scale: float) -> UniformMarginals:
        return UniformMarginals(scale, self.locations)

    @property
    @override
    def label(self) -> str:
        return f"uniform / sparsemax (γ={self.gamma:g})"


@dataclass(frozen=True)
class ParetoMarginals(MarginalResponse):
    """Pareto(q) shocks (Example 4.13); nests exponential (q → 1) and uniform (q = 2).

    KKT: on the support, u_i − γ/(q−1)·(q (p_i/η_i)^{q−1} − 1) = τ, so
    p_i = η_i · [((q−1)(u_i − τ)/γ + 1)/q]_+^{1/(q−1)}, with τ fixed by Σ p_i = 1.
    """

    gamma: float
    shape: float = 1.5
    weights: Vector | None = None

    def __post_init__(self) -> None:
        if self.shape <= 1.0:
            raise ValueError("Pareto shape q must exceed 1.")

    def _strategy(self, payoffs: Vector, tau: float) -> Vector:
        eta = _weights(self.weights, payoffs.size)
        q = self.shape
        base = np.maximum(((q - 1.0) * (payoffs - tau) / self.gamma + 1.0) / q, 0.0)
        return eta * base ** (1.0 / (q - 1.0))

    @override
    def respond(self, payoffs: Vector) -> Vector:
        # Σ p_i(τ) is decreasing in τ; bracket the root and bisect.
        span = self.gamma * (1.0 + payoffs.size) + float(np.ptp(payoffs))
        low, high = float(payoffs.min()) - span, float(payoffs.max()) + span
        tau = Bisection(iterations=70).root(
            lambda t: float(self._strategy(payoffs, t).sum()) - 1.0, low, high
        )
        return Simplex.normalise(self._strategy(payoffs, tau))

    def objective(self, strategy: Vector, payoffs: Vector) -> float:
        eta = _weights(self.weights, payoffs.size)
        q = self.shape
        penalty = (eta * ((strategy / eta) ** q - strategy / eta)).sum()
        return float(strategy @ payoffs - self.gamma / (q - 1.0) * penalty)

    @property
    @override
    def scale(self) -> float:
        return self.gamma

    @override
    def with_scale(self, scale: float) -> ParetoMarginals:
        return ParetoMarginals(scale, self.shape, self.weights)

    @property
    @override
    def label(self) -> str:
        return f"Pareto q={self.shape:g} (γ={self.gamma:g})"


@dataclass(frozen=True)
class CloneExperiment:
    """Section 7.1: a train (utility u_T) against K identical buses (u_B). Logit obeys IIA, SE-OB does not."""

    train: float = 1.0
    bus: float = 0.9

    def payoffs(self, buses: int) -> Vector:
        return np.array([self.train] + [self.bus] * buses)

    def train_share(self, rule: ResponseRule, buses: int) -> float:
        return float(rule.respond(self.payoffs(buses))[0])

    def uniform_closed_form(self, gamma: float, buses: int) -> float:
        """Paper's formula, valid for γ > u_T − u_B: (1 + K(u_T − u_B)/γ)/(K + 1) → (u_T − u_B)/γ."""
        return (1.0 + buses * (self.train - self.bus) / gamma) / (buses + 1.0)


@dataclass(frozen=True)
class TwoByTwoEquilibrium:
    row: float  # probability the row player plays its first action
    col: float  # probability the column player plays its first action


@dataclass(frozen=True)
class TwoByTwoSolver:
    """All equilibria of a 2×2 game in which both players use response rules.

    The column response depends only on p, so equilibria are the roots of g(p) = R_row(q(p)) − p.
    Roots are bracketed on a grid and refined by bisection; exact corner solutions are kept.
    """

    game: BimatrixGame
    grid: int = 4001
    tolerance: float = 1e-14

    def _col(self, rule: ResponseRule, p: float) -> float:
        return float(rule.respond(self.game.col.T @ np.array([p, 1.0 - p]))[0])

    def _row(self, rule: ResponseRule, q: float) -> float:
        return float(rule.respond(self.game.row @ np.array([q, 1.0 - q]))[0])

    def equilibria(
        self, row_rule: ResponseRule, col_rule: ResponseRule
    ) -> list[TwoByTwoEquilibrium]:
        def gap(p: float) -> float:
            return self._row(row_rule, self._col(col_rule, p)) - p

        roots = GridRoots(self.grid, self.tolerance).find(gap, 0.0, 1.0)
        return [TwoByTwoEquilibrium(p, self._col(col_rule, p)) for p in roots]


@dataclass
class EquilibriumPath:
    """Equilibria along a decreasing sequence of shock scales γ, continuing one branch."""

    scales: list[float] = field(default_factory=list)
    points: list[TwoByTwoEquilibrium] = field(default_factory=list)


@dataclass(frozen=True)
class BranchFollower:
    """Follow the branch that starts near uniform play (large γ) as γ shrinks."""

    solver: TwoByTwoSolver

    def follow(
        self, make_rule: Callable[[float], ResponseRule], scales: Sequence[float]
    ) -> EquilibriumPath:
        path = EquilibriumPath()
        previous = TwoByTwoEquilibrium(0.5, 0.5)
        for gamma in sorted(scales, reverse=True):
            rule = make_rule(gamma)
            candidates = self.solver.equilibria(rule, rule)
            previous = min(
                candidates,
                key=lambda e: abs(e.row - previous.row) + abs(e.col - previous.col),
            )
            path.scales.append(float(gamma))
            path.points.append(previous)
        return path


@dataclass(frozen=True)
class SymmetricTwoActionCorrespondence:
    """All symmetric equilibria p = R(A p)_1 of a symmetric 2×2 game, for any response rule."""

    payoffs: np.ndarray
    grid: int = 4001

    def equilibria(self, rule: ResponseRule) -> list[float]:
        def gap(p: float) -> float:
            return float(rule.respond(self.payoffs @ np.array([p, 1.0 - p]))[0]) - p

        return GridRoots(self.grid).find(gap, 0.0, 1.0)
