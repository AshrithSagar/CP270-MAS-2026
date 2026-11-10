"""Rational inattention in discrete choice (Sims 2003; Matějka and McKay 2015).

The agent chooses a conditional choice rule P(a|s) to maximise
    E[v(a, s)] − μ · I(s; a),
where I is the mutual information between state and action and μ is the unit cost of information.
The solution satisfies P(a|s) = p(a) e^{v(a,s)/μ} / Σ_b p(b) e^{v(b,s)/μ},
with p the unconditional choice probabilities. p solves a concave problem, found here by the
Blahut–Arimoto alternating iteration used for rate–distortion problems.
"""
# src/rationality/models/inattention.py

from dataclasses import dataclass

import numpy as np

from .simplex import Matrix, Simplex, Vector


@dataclass(frozen=True)
class RationalInattentionProblem:
    prior: Vector
    """Prior over states, shape (S,)."""
    values: Matrix
    """Payoffs v(a, s), shape (A, S)."""
    cost: float
    """Unit cost μ of information, in payoff units per nat."""

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != self.prior.size:
            raise ValueError("values must have shape (actions, states).")
        if self.cost <= 0.0:
            raise ValueError("Information cost must be positive.")
        if not Simplex.contains(self.prior):
            raise ValueError("Prior must be a probability vector.")

    @property
    def actions(self) -> int:
        return int(self.values.shape[0])

    def conditional_given(self, marginal: Vector) -> Matrix:
        """Optimal P(a|s) for a given unconditional p(a); columns are states."""
        weights = marginal[:, None] * np.exp(
            (self.values - self.values.max(axis=0)) / self.cost
        )
        return weights / weights.sum(axis=0, keepdims=True)


@dataclass(frozen=True)
class RationalInattentionSolution:
    problem: RationalInattentionProblem
    marginal: Vector
    conditional: Matrix
    iterations: int

    @property
    def mutual_information(self) -> float:
        joint = self.conditional * self.problem.prior[None, :]
        mask = joint > 0.0
        ratio = self.conditional / np.where(
            self.marginal[:, None] > 0.0, self.marginal[:, None], 1.0
        )
        return float((joint[mask] * np.log(ratio[mask])).sum())

    @property
    def expected_value(self) -> float:
        return float(
            (self.conditional * self.problem.values * self.problem.prior[None, :]).sum()
        )

    @property
    def objective(self) -> float:
        return self.expected_value - self.problem.cost * self.mutual_information

    @property
    def considered(self) -> Vector:
        """Indicator of actions chosen with positive probability (the consideration set)."""
        return (self.marginal > 1e-8).astype(float)


@dataclass(frozen=True)
class BlahutArimotoSolver:
    tolerance: float = 1e-12
    max_iterations: int = 200_000

    def solve(
        self, problem: RationalInattentionProblem, initial: Vector | None = None
    ) -> RationalInattentionSolution:
        marginal = (
            Simplex.uniform(problem.actions) if initial is None else initial.copy()
        )
        for iteration in range(1, self.max_iterations + 1):
            conditional = problem.conditional_given(marginal)
            updated = conditional @ problem.prior
            if np.abs(updated - marginal).max() < self.tolerance:
                return RationalInattentionSolution(
                    problem, updated, problem.conditional_given(updated), iteration
                )
            marginal = updated
        return RationalInattentionSolution(
            problem, marginal, problem.conditional_given(marginal), self.max_iterations
        )


@dataclass(frozen=True)
class LogitBenchmark:
    """The plain logit rule P(a|s) ∝ e^{v(a,s)/μ}, i.e. rational inattention with p held uniform."""

    def conditional(self, problem: RationalInattentionProblem) -> Matrix:
        return problem.conditional_given(Simplex.uniform(problem.actions))

    def marginal(self, problem: RationalInattentionProblem) -> Vector:
        return self.conditional(problem) @ problem.prior
