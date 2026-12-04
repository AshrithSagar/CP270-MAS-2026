"""Misspecified beliefs and Berk–Nash equilibrium (Esponda and Pouzo 2016), single-agent case.

An agent picks an action a ∈ [low, high], observes an outcome y = m(a) + noise, and gets
y − (c/2) a². It does not know m; it uses a family of models y = θ φ(a) + noise, θ ∈ ℝ,
which may not contain m. Its belief operator is the best-fitting model under its own play:
with Gaussian noise of known variance, the KL-minimising θ is the least-squares coefficient

    θ*(π) = E_π[φ(a) m(a)] / E_π[φ(a)²].

A Berk–Nash equilibrium is an action a* that is optimal under θ*(δ_{a*}).
If the family contains m the equilibrium is the true optimum; otherwise it generally is not.
A myopic least-squares learner converges to the Berk–Nash point, not to the optimum.
"""
# src/rationality/models/misspecification.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from .numerics import Bisection, GoldenSection
from .simplex import Vector


class OutcomeLaw(ABC):
    """The true data-generating process: mean outcome m(a) plus Gaussian noise."""

    @abstractmethod
    def mean(self, action: float) -> float: ...

    @property
    @abstractmethod
    def noise(self) -> float: ...

    def sample(self, action: float, rng: np.random.Generator) -> float:
        return self.mean(action) + self.noise * float(rng.standard_normal())


@dataclass(frozen=True)
class PowerReturns(OutcomeLaw):
    """m(a) = a^exponent; exponent < 1 gives diminishing returns."""

    exponent: float = 0.5
    noise_sd: float = 0.3

    @override
    def mean(self, action: float) -> float:
        return action**self.exponent

    @property
    @override
    def noise(self) -> float:
        return self.noise_sd


class LinearInParameterFamily(ABC):
    """Models y = θ φ(a) + noise. Fitting θ is least squares on the feature φ."""

    @abstractmethod
    def feature(self, action: float) -> float: ...

    @property
    @abstractmethod
    def label(self) -> str: ...

    def predicted_mean(self, theta: float, action: float) -> float:
        return theta * self.feature(action)

    def fit(self, actions: Vector, outcomes: Vector) -> float:
        phi = np.array([self.feature(float(a)) for a in actions])
        return float(phi @ outcomes / (phi @ phi))

    def best_fit_at(self, action: float, law: OutcomeLaw) -> float:
        """KL-minimising θ when the agent always plays `action` (population version of `fit`)."""
        return law.mean(action) / self.feature(action)


@dataclass(frozen=True)
class LinearModel(LinearInParameterFamily):
    """y = θ a: the agent believes returns are constant per unit of action."""

    @override
    def feature(self, action: float) -> float:
        return action

    @property
    @override
    def label(self) -> str:
        return "linear"


@dataclass(frozen=True)
class ScaledPowerModel(LinearInParameterFamily):
    """y = θ a^exponent: correctly specified for `PowerReturns` with the same exponent."""

    exponent: float = 0.5

    @override
    def feature(self, action: float) -> float:
        return action**self.exponent

    @property
    @override
    def label(self) -> str:
        return f"power({self.exponent:g})"


@dataclass(frozen=True)
class MisspecifiedDecisionProblem:
    law: OutcomeLaw
    family: LinearInParameterFamily
    cost: float = 1.0
    low: float = 0.01
    high: float = 3.0

    def true_payoff(self, action: float) -> float:
        return self.law.mean(action) - 0.5 * self.cost * action**2

    def subjective_payoff(self, theta: float, action: float) -> float:
        return self.family.predicted_mean(theta, action) - 0.5 * self.cost * action**2

    def respond(self, theta: float) -> float:
        """R(β): the action that is optimal if the world is model θ."""
        return GoldenSection().maximise(
            lambda a: self.subjective_payoff(theta, a), self.low, self.high
        )

    def true_optimum(self) -> float:
        return GoldenSection().maximise(self.true_payoff, self.low, self.high)

    def berk_nash(self) -> float:
        """Fixed point a* = R(B(δ_{a*})), found as the root of R(B(a)) − a."""
        return Bisection().root(
            lambda a: self.respond(self.family.best_fit_at(a, self.law)) - a,
            self.low,
            self.high,
        )


@dataclass
class LearningPath:
    actions: list[float] = field(default_factory=list)
    estimates: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class LeastSquaresLearner:
    """Myopic learner: refit θ by least squares on all past data, then play R(θ)."""

    problem: MisspecifiedDecisionProblem
    initial_action: float = 0.2

    def run(self, periods: int, rng: np.random.Generator) -> LearningPath:
        family, law = self.problem.family, self.problem.law
        path = LearningPath()
        cross, square = (
            0.0,
            0.0,
        )  # running Σ φ(a) y and Σ φ(a)², the least-squares statistics
        action = self.initial_action
        for _ in range(periods):
            outcome = law.sample(action, rng)
            phi = family.feature(action)
            cross, square = cross + phi * outcome, square + phi * phi
            theta = cross / square
            path.actions.append(action)
            path.estimates.append(theta)
            action = self.problem.respond(max(theta, 0.0))
        return path
