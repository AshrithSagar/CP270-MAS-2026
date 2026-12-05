"""Hansen, Miao and Xing (2025), *Robust Inattentive Discrete Choice* (PNAS 122(6)).

Rational inattention with a doubted prior. With attention cost λ and robustness θ the agent solves

    max_{p(a|x)} min_{π} E_{p⊗π}[u(x, a)] − λ I(p ⊗ π) + θ KL(π ‖ π̂),

the mutual information being computed under the distorted prior π. Their Proposition 1:
for a given π the choice rule is the Matějka–McKay one, p(a|x) ∝ q(a) e^{u(x,a)/λ}; the worst case
tilts the baseline prior, π(x) ∝ π̂(x) e^{−v(x)/θ}, where v(x) = λ log Σ_a q(a) e^{u(x,a)/λ} is the
ex-post value in state x. θ → ∞ gives standard RI; small θ means strong concern about the prior.

Their generalised Arimoto–Blahut algorithm alternates these updates with damping s. We run it by
reusing our Blahut–Arimoto solver for the inner (q, p) block at the current π.

λ = ∞ (no information at all) is a separate problem: p cannot depend on x, and the agent solves
    max_{p ∈ Δ(A)} −θ log Σ_x π̂(x) exp(−u(x)·p/θ),
a concave problem we solve by exponentiated-gradient ascent; randomisation can now be optimal
because mixing hedges against the worst-case prior.
"""
# src/rationality/replications/robust_inattention.py

from dataclasses import dataclass

import numpy as np

from ..models import RationalInattentionProblem, Simplex
from ..models.inattention import RationalInattentionSolution
from ..models.simplex import Matrix, Vector


@dataclass(frozen=True)
class RobustSolution:
    choice: Matrix  # p(a|x), shape (actions, states)
    marginal: Vector  # q(a) under the worst-case prior
    worst_prior: Vector  # π*(x)
    mutual_information: float
    iterations: int

    @property
    def considered(self) -> Vector:
        return (self.marginal > 1e-6).astype(float)


@dataclass(frozen=True)
class RobustInattentionProblem:
    """`values[a, x]` = u(x, a); `baseline` = π̂; `attention` = λ; `robustness` = θ (np.inf allowed)."""

    baseline: Vector
    values: Matrix
    attention: float
    robustness: float

    def at_prior(self, prior: Vector) -> RationalInattentionProblem:
        return RationalInattentionProblem(prior, self.values, self.attention)

    def state_values(self, marginal: Vector) -> Vector:
        """v(x) = λ log Σ_a q(a) e^{u(x,a)/λ}: the inner value of each state at the optimal choice rule."""
        lam = self.attention
        top = self.values.max(axis=0)
        return top + lam * np.log(marginal @ np.exp((self.values - top) / lam))

    def tilt(self, state_values: Vector) -> Vector:
        """Worst-case prior π ∝ π̂ e^{−v/θ}."""
        if np.isinf(self.robustness):
            return self.baseline.copy()
        logits = np.log(self.baseline) - state_values / self.robustness
        return Simplex.softmax(logits)


@dataclass(frozen=True)
class GeneralisedArimotoBlahut:
    """The paper's algorithm: one damped update of q, then p, then π per iteration (step s).

    Strong robustness (small θ) can make the iteration oscillate, so if it has not converged after
    `max_iterations` the step is halved and the run restarts.
    """

    step: float = 0.5
    tolerance: float = 1e-11
    max_iterations: int = 100_000
    min_step: float = 1e-3
    strict: bool = True
    """If False, return the last iterate instead of raising (useful near thresholds, where
    an action's probability tends to zero only sublinearly)."""

    def _attempt(
        self, problem: RobustInattentionProblem, s: float, final: bool = False
    ) -> RobustSolution | None:
        actions, states = problem.values.shape
        prior = problem.baseline.copy()
        choice = np.full((actions, states), 1.0 / actions)
        marginal = Simplex.uniform(actions)
        for iteration in range(1, self.max_iterations + 1):
            marginal_new = marginal + s * (choice @ prior - marginal)
            target_choice = problem.at_prior(prior).conditional_given(marginal_new)
            choice_new = choice + s * (target_choice - choice)
            target_prior = problem.tilt(problem.state_values(marginal_new))
            prior_new = prior + s * (target_prior - prior)
            change = max(
                np.abs(marginal_new - marginal).max(),
                np.abs(choice_new - choice).max(),
                np.abs(prior_new - prior).max(),
            )
            marginal, choice, prior = marginal_new, choice_new, prior_new
            if change < self.tolerance or (final and iteration == self.max_iterations):
                solved = problem.at_prior(prior)
                info = RationalInattentionSolution(solved, marginal, choice, iteration)
                return RobustSolution(
                    choice, marginal, prior, info.mutual_information, iteration
                )
        return None

    def solve(self, problem: RobustInattentionProblem) -> RobustSolution:
        s = self.step
        while s >= self.min_step:
            result = self._attempt(problem, s)
            if result is not None:
                return result
            s /= 2
        if not self.strict:
            result = self._attempt(problem, self.step, final=True)
            if result is not None:
                return result
        raise RuntimeError("Generalised Arimoto–Blahut did not converge.")


@dataclass(frozen=True)
class RobustUninformedChoice:
    """λ = ∞: one mixed action against the worst-case prior, by projected gradient ascent with
    backtracking (the objective is smooth and concave; projection gives exact zeros)."""

    tolerance: float = 1e-12
    iterations: int = 20_000

    @staticmethod
    def worst_prior(
        baseline: Vector, values: Matrix, robustness: float, p: Vector
    ) -> Vector:
        if np.isinf(robustness):
            return baseline.copy()
        return Simplex.softmax(np.log(baseline) - (p @ values) / robustness)

    @staticmethod
    def value(baseline: Vector, values: Matrix, robustness: float, p: Vector) -> float:
        expected = p @ values  # u(x)·p for each state
        if np.isinf(robustness):
            return float(baseline @ expected)
        shift = expected.min()
        return float(
            shift
            - robustness * np.log(baseline @ np.exp(-(expected - shift) / robustness))
        )

    def solve(
        self, baseline: Vector, values: Matrix, robustness: float
    ) -> tuple[Vector, Vector]:
        """Return (mixed action p, worst-case prior π*)."""
        p = Simplex.uniform(values.shape[0])
        step = 1.0
        current = self.value(baseline, values, robustness, p)
        for _ in range(self.iterations):
            gradient = values @ self.worst_prior(baseline, values, robustness, p)
            while True:
                candidate = Simplex.project(p + step * gradient)
                gain = self.value(baseline, values, robustness, candidate)
                if gain >= current + 1e-4 * gradient @ (candidate - p) or step < 1e-14:
                    break
                step *= 0.5
            if np.abs(candidate - p).max() < self.tolerance:
                p = candidate
                break
            p, current, step = candidate, gain, step * 2.0
        return p, self.worst_prior(baseline, values, robustness, p)


@dataclass(frozen=True)
class CorrelatedOptions:
    """Section 5: two equally likely states, three options with money payoffs
    option 1: (0, 2r), option 2: (r, 0), option 3: (5, 5); utility (c^{1−γ} − 1)/(1 − γ)."""

    r: float = 7.0
    curvature: float = 0.0

    def money(self) -> Matrix:
        return np.array([[0.0, 2 * self.r], [self.r, 0.0], [5.0, 5.0]])

    def utilities(self) -> Matrix:
        c, g = self.money(), self.curvature
        if g == 0.0:
            return c - 1.0
        return (c ** (1.0 - g) - 1.0) / (1.0 - g)

    @staticmethod
    def baseline() -> Vector:
        return np.array([0.5, 0.5])
