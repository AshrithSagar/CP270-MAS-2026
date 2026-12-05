"""Zhao, Jain and Subramanian (2026), *Correlated Quantal Response Equilibrium* (arXiv 2610.29020).

Relax the obedience constraints of correlated equilibrium by a slack γ ≥ 0,

    R_{i, aᵢ→ãᵢ}(ρ) = Σ_{a₋ᵢ} ρ(aᵢ, a₋ᵢ) [uᵢ(ãᵢ, a₋ᵢ) − uᵢ(aᵢ, a₋ᵢ)] ≤ γ_{i, aᵢ}   for all ãᵢ ≠ aᵢ,

and take the maximum-entropy joint distribution ρ in that polytope. γ = 0 gives the max-entropy
correlated equilibrium; a large γ gives uniform play. Existence and uniqueness: the polytope
contains every Nash product (so is nonempty) and entropy is strictly concave.

We solve the convex dual: with the constraint matrix G (one row per (i, aᵢ, ãᵢ)),
    ρ_μ(a) ∝ exp(−(Gᵀμ)(a)),   min_{μ ≥ 0}  log Σ_a exp(−(Gᵀμ)(a)) + γᵀμ,
by projected gradient descent with backtracking; the gradient is γ − Gρ_μ.

Slack parameterisations: common (one ε), per player (εᵢ), per player-action (ε_{i,aᵢ}, the paper's
main variant). The paper fits γ by minimising KL(data ‖ ρ_γ); we do the same, and compare with a
logit QRE fitted the same way, in and out of sample.
"""
# src/rationality/replications/correlated_qre.py

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from itertools import product

import numpy as np

from ..models import BimatrixGame, GoldenSection, LogitQRESolver, NormalFormGame
from ..models.simplex import Matrix, Vector


class Slack(Enum):
    COMMON = "common"
    PER_PLAYER = "per player"
    PER_ACTION = "per player-action"


@dataclass(frozen=True)
class ObedienceConstraints:
    """Rows of G and, for each row, its player and recommended action."""

    game: NormalFormGame

    @cached_property
    def table(self) -> tuple[Matrix, list[tuple[int, int]]]:
        shape = self.game.shape
        profiles = list(product(*(range(m) for m in shape)))
        rows: list[Vector] = []
        owners: list[tuple[int, int]] = []
        for i, u in enumerate(self.game.payoffs):
            for a_i in range(shape[i]):
                for alt in range(shape[i]):
                    if alt == a_i:
                        continue
                    row = np.zeros(len(profiles))
                    for k, a in enumerate(profiles):
                        if a[i] != a_i:
                            continue
                        deviation = list(a)
                        deviation[i] = alt
                        row[k] = u[tuple(deviation)] - u[a]
                    rows.append(row)
                    owners.append((i, a_i))
        return np.array(rows), owners

    @property
    def matrix(self) -> Matrix:
        return self.table[0]

    def slack_vector(self, kind: Slack, values: Sequence[float]) -> Vector:
        """Expand slack parameters to one γ per constraint row."""
        owners = self.table[1]
        if kind is Slack.COMMON:
            return np.full(len(owners), float(values[0]))
        if kind is Slack.PER_PLAYER:
            return np.array([values[i] for i, _ in owners], dtype=float)
        keys = sorted(set(owners))
        index = {key: n for n, key in enumerate(keys)}
        return np.array([values[index[o]] for o in owners], dtype=float)

    def parameter_count(self, kind: Slack) -> int:
        if kind is Slack.COMMON:
            return 1
        if kind is Slack.PER_PLAYER:
            return self.game.agents
        return len(set(self.table[1]))


@dataclass(frozen=True)
class MaxEntropySolver:
    """Max-entropy ρ subject to Gρ ≤ γ, through the dual (projected gradient with backtracking)."""

    tolerance: float = 1e-10
    iterations: int = 50_000

    @staticmethod
    def primal(constraints: Matrix, multipliers: Vector) -> Vector:
        scores = -(constraints.T @ multipliers)
        scores -= scores.max()
        weights = np.exp(scores)
        return weights / weights.sum()

    @staticmethod
    def dual(constraints: Matrix, slack: Vector, multipliers: Vector) -> float:
        scores = -(constraints.T @ multipliers)
        top = scores.max()
        return float(top + np.log(np.exp(scores - top).sum()) + slack @ multipliers)

    def solve(self, constraints: Matrix, slack: Vector) -> Vector:
        mu = np.zeros(constraints.shape[0])
        step = 1.0
        value = self.dual(constraints, slack, mu)
        for _ in range(self.iterations):
            gradient = slack - constraints @ self.primal(constraints, mu)
            while True:
                candidate = np.maximum(mu - step * gradient, 0.0)
                new_value = self.dual(constraints, slack, candidate)
                decrease = gradient @ (mu - candidate)
                if new_value <= value - 0.5 * decrease or step < 1e-14:
                    break
                step *= 0.5
            if np.abs(candidate - mu).max() < self.tolerance:
                mu = candidate
                break
            mu, value, step = candidate, new_value, step * 2.0
        return self.primal(constraints, mu)


@dataclass(frozen=True)
class CorrelatedQRE:
    game: NormalFormGame
    solver: MaxEntropySolver = MaxEntropySolver()

    @cached_property
    def constraints(self) -> ObedienceConstraints:
        return ObedienceConstraints(self.game)

    def joint(self, kind: Slack, values: Sequence[float]) -> Matrix:
        rho = self.solver.solve(
            self.constraints.matrix, self.constraints.slack_vector(kind, values)
        )
        return rho.reshape(self.game.shape)

    @staticmethod
    def mutual_information(joint: Matrix) -> float:
        """I(a₁; a₂) of a two-player joint distribution: zero iff play is a product (uncorrelated)."""
        product_ = np.outer(joint.sum(axis=1), joint.sum(axis=0))
        mask = joint > 0
        return float((joint[mask] * np.log(joint[mask] / product_[mask])).sum())

    def violation(self, joint: Matrix) -> float:
        """Largest obedience-constraint value R(ρ); ≤ 0 means ρ is a correlated equilibrium."""
        return float((self.constraints.matrix @ joint.ravel()).max())


@dataclass(frozen=True)
class JointData:
    """Empirical frequencies of joint action profiles."""

    counts: Matrix

    @property
    def frequencies(self) -> Matrix:
        return self.counts / self.counts.sum()

    @classmethod
    def sample(cls, joint: Matrix, size: int, rng: np.random.Generator) -> JointData:
        flat = rng.multinomial(size, joint.ravel() / joint.sum())
        return cls(flat.reshape(joint.shape).astype(float))

    def kl_to(self, model: Matrix) -> float:
        """KL(empirical ‖ model); +∞ if the model gives zero to an observed profile."""
        p = self.frequencies.ravel()
        q = np.clip(model.ravel(), 1e-300, None)
        mask = p > 0
        return float((p[mask] * np.log(p[mask] / q[mask])).sum())

    def mean_log_likelihood(self, model: Matrix) -> float:
        p = self.frequencies.ravel()
        q = np.clip(model.ravel(), 1e-300, None)
        return float(p @ np.log(q))


@dataclass(frozen=True)
class LogitQREModel:
    """Joint distribution of the principal-branch logit QRE (a product of the two mixed strategies).

    The branch is followed from λ = 0 by warm-started Newton steps, so the answer is the QRE
    continuously connected to uniform play (a cold start can land on another branch or fail).
    """

    game: BimatrixGame
    step: float = 0.05

    def joint(self, precision: float) -> Matrix:
        solver = LogitQRESolver(self.game)
        profile = None
        for lam in [*np.arange(self.step, precision, self.step), precision]:
            solved = solver.solve(float(lam), profile)
            if solved is None:
                raise RuntimeError(f"QRE continuation failed at λ = {lam:g}.")
            profile = solved.profile
        if profile is None:
            profile = solver.solve(0.0).profile  # type: ignore[union-attr]
        row, col = profile
        return np.outer(row, col)


@dataclass(frozen=True)
class FitResult:
    parameters: tuple[float, ...]
    kl: float
    joint: Matrix


@dataclass(frozen=True)
class ModelFitter:
    """Minimum-KL fits, as in the paper: golden section for one parameter, coordinate sweeps for more."""

    max_slack: float = 5.0
    max_precision: float = 20.0
    sweeps: int = 6

    def fit_qre(self, model: LogitQREModel, data: JointData) -> FitResult:
        best = GoldenSection(80).maximise(
            lambda lam: -data.kl_to(model.joint(lam)), 0.0, self.max_precision
        )
        joint = model.joint(best)
        return FitResult((best,), data.kl_to(joint), joint)

    def fit_cqre(self, model: CorrelatedQRE, kind: Slack, data: JointData) -> FitResult:
        count = model.constraints.parameter_count(kind)
        if kind is Slack.COMMON:
            values = [0.5]
        else:  # start the coordinate sweeps from the best common slack
            common = self.fit_cqre(model, Slack.COMMON, data).parameters[0]
            values = [common] * count
        scale = self.max_slack

        def loss(vals: Sequence[float]) -> float:
            return data.kl_to(model.joint(kind, vals))

        for _ in range(self.sweeps if count > 1 else 1):
            for j in range(count):

                def along(x: float, j: int = j) -> float:
                    trial = list(values)
                    trial[j] = x
                    return -loss(trial)

                values[j] = GoldenSection(60).maximise(along, 0.0, scale)
        joint = model.joint(kind, values)
        return FitResult(tuple(values), data.kl_to(joint), joint)
