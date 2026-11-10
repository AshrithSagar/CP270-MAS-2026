"""Logit quantal response equilibrium (QRE): solving, path following, and fold detection.

A logit QRE at precision λ is a profile σ with σ_p = softmax(λ u_p(σ)) for every population p.
We work in log-odds coordinates  x_{p,i} = log σ_{p,i} − log σ_{p,0}  (i ≥ 1), where the
QRE conditions become the smooth system

    F(x, λ) = x − λ Δu(σ(x)) = 0,      Δu_{p,i} = u_{p,i} − u_{p,0}.

At λ = 0 the unique solution is x = 0 (uniform play). Following the solution set of F as λ
grows traces the QRE correspondence (McKelvey and Palfrey 1995; Turocy 2005). Points where
the curve turns back in λ are folds: there two QRE merge and disappear.
"""
# src/rationality/models/qre.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Final, override

import numpy as np

from .games import Game
from .simplex import Matrix, Profile, ProfileOps, Simplex, Vector


class LogOddsChart:
    """Bijection between interior profiles and log-odds coordinates."""

    FLOOR: Final[float] = 1e-300

    def __init__(self, action_counts: tuple[int, ...]) -> None:
        self._counts = action_counts
        self._splits = np.cumsum([n - 1 for n in action_counts])[:-1]

    @property
    def dimension(self) -> int:
        return sum(n - 1 for n in self._counts)

    def to_profile(self, coords: Vector) -> Profile:
        blocks = np.split(coords, self._splits)
        return tuple(
            Simplex.softmax(np.concatenate(([0.0], block))) for block in blocks
        )

    def to_coords(self, profile: Profile) -> Vector:
        parts = [
            np.log(np.maximum(s[1:], self.FLOOR)) - np.log(max(s[0], self.FLOOR))
            for s in profile
        ]
        return np.concatenate(parts)

    def payoff_differences(self, game: Game, coords: Vector) -> Vector:
        payoffs = game.payoff_vectors(self.to_profile(coords))
        return np.concatenate([u[1:] - u[0] for u in payoffs])


class VectorField(ABC):
    """A map R^n -> R^m; solvers depend on this object rather than on bare functions."""

    @abstractmethod
    def __call__(self, point: Vector) -> Vector: ...


@dataclass(frozen=True)
class NumericalJacobian:
    """Central-difference Jacobian of a vector field."""

    relative_step: float = 1e-7

    def of(self, field_fn: VectorField, point: Vector) -> Matrix:
        base = field_fn(point)
        jac = np.empty((base.size, point.size))
        for j in range(point.size):
            h = self.relative_step * (1.0 + abs(point[j]))
            up, down = point.copy(), point.copy()
            up[j] += h
            down[j] -= h
            jac[:, j] = (field_fn(up) - field_fn(down)) / (2.0 * h)
        return jac


@dataclass(frozen=True)
class NewtonResult:
    point: Vector
    residual: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class NewtonSolver:
    """Damped Newton's method with backtracking on the residual norm."""

    tolerance: float = 1e-11
    max_iterations: int = 60
    jacobian: NumericalJacobian = field(default_factory=NumericalJacobian)

    def solve(self, field_fn: VectorField, start: Vector) -> NewtonResult:
        point = start.astype(float).copy()
        value = field_fn(point)
        norm = float(np.linalg.norm(value))
        for iteration in range(1, self.max_iterations + 1):
            if norm < self.tolerance:
                return NewtonResult(point, norm, iteration - 1, True)
            jac = self.jacobian.of(field_fn, point)
            try:
                step = np.linalg.solve(jac, -value)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(jac, -value, rcond=None)[0]
            scale = 1.0
            while scale > 1e-6:
                trial = point + scale * step
                trial_value = field_fn(trial)
                trial_norm = float(np.linalg.norm(trial_value))
                if np.isfinite(trial_norm) and trial_norm < norm:
                    point, value, norm = trial, trial_value, trial_norm
                    break
                scale *= 0.5
            else:
                return NewtonResult(point, norm, iteration, False)
        return NewtonResult(point, norm, self.max_iterations, norm < self.tolerance)


class QREResidual(VectorField):
    """F(x) = x − λ Δu(σ(x)) at fixed precision λ."""

    def __init__(self, game: Game, chart: LogOddsChart, precision: float) -> None:
        self._game, self._chart, self._precision = game, chart, precision

    @override
    def __call__(self, point: Vector) -> Vector:
        return point - self._precision * self._chart.payoff_differences(
            self._game, point
        )


class ExtendedQREResidual(VectorField):
    """H(x, λ) = x − λ Δu(σ(x)), with λ as the last coordinate."""

    def __init__(self, game: Game, chart: LogOddsChart) -> None:
        self._game, self._chart = game, chart

    @override
    def __call__(self, point: Vector) -> Vector:
        coords, precision = point[:-1], point[-1]
        return coords - precision * self._chart.payoff_differences(self._game, coords)


@dataclass(frozen=True)
class LogitQRE:
    precision: float
    profile: Profile
    residual: float

    def strategy(self, population: int) -> Vector:
        return self.profile[population]


class LogitQRESolver:
    """Finds logit QRE at a fixed precision."""

    def __init__(self, game: Game, newton: NewtonSolver | None = None) -> None:
        self.game = game
        self.chart = LogOddsChart(game.action_counts)
        self.newton = newton or NewtonSolver()

    def solve(
        self, precision: float, initial: Profile | None = None
    ) -> LogitQRE | None:
        start = self.chart.to_coords(
            initial or ProfileOps.uniform(self.game.action_counts)
        )
        result = self.newton.solve(QREResidual(self.game, self.chart, precision), start)
        if not result.converged:
            return None
        return LogitQRE(precision, self.chart.to_profile(result.point), result.residual)

    def all_equilibria(
        self, precision: float, starts_per_axis: int = 7, tolerance: float = 1e-6
    ) -> list[LogitQRE]:
        """Multi-start search for every QRE at `precision` (complete for small games, not guaranteed in general)."""
        found: list[LogitQRE] = []
        grids = [np.linspace(-30.0, 30.0, starts_per_axis)] * self.chart.dimension
        for start in np.array(np.meshgrid(*grids)).reshape(self.chart.dimension, -1).T:
            result = self.newton.solve(
                QREResidual(self.game, self.chart, precision), start
            )
            if not result.converged:
                continue
            candidate = LogitQRE(
                precision, self.chart.to_profile(result.point), result.residual
            )
            if all(
                ProfileOps.distance(candidate.profile, q.profile) > tolerance
                for q in found
            ):
                found.append(candidate)
        return sorted(found, key=lambda q: tuple(float(s[0]) for s in q.profile))

    def residual(self, profile: Profile, precision: float) -> float:
        """Distance between a profile and its own logit response (zero exactly at a QRE)."""
        payoffs = self.game.payoff_vectors(profile)
        responses = tuple(Simplex.softmax(precision * u) for u in payoffs)
        return ProfileOps.distance(profile, responses)


@dataclass(frozen=True)
class PathPoint:
    precision: float
    coords: Vector
    profile: Profile
    tangent_precision: float


@dataclass(frozen=True)
class Fold:
    precision: float
    profile: Profile


@dataclass
class QREBranch:
    points: list[PathPoint] = field(default_factory=list)
    folds: list[Fold] = field(default_factory=list)

    @property
    def end(self) -> PathPoint:
        return self.points[-1]


@dataclass(frozen=True)
class PathFollowerSettings:
    initial_step: float = 0.05
    max_step: float = 0.5
    min_step: float = 1e-6
    max_points: int = 20000
    corrector_iterations: int = 12
    corrector_tolerance: float = 1e-10


class QREPathFollower:
    """Pseudo-arclength continuation of the QRE correspondence in (x, λ)."""

    def __init__(
        self, game: Game, settings: PathFollowerSettings | None = None
    ) -> None:
        self.game = game
        self.chart = LogOddsChart(game.action_counts)
        self.settings = settings or PathFollowerSettings()
        self._field = ExtendedQREResidual(game, self.chart)
        self._jacobian = NumericalJacobian()

    def principal_branch(self, max_precision: float) -> QREBranch:
        start = np.zeros(self.chart.dimension + 1)
        return self.trace(start, direction=+1.0, max_precision=max_precision)

    def trace(self, start: Vector, direction: float, max_precision: float) -> QREBranch:
        """Follow the curve from `start`, initially moving λ in the sign of `direction`."""
        s = self.settings
        branch = QREBranch()
        point = start.copy()
        tangent = self._tangent(point, None)
        if np.sign(tangent[-1]) != np.sign(direction):
            tangent = -tangent
        step = s.initial_step
        branch.points.append(self._record(point, tangent))
        while len(branch.points) < s.max_points:
            predicted = point + step * tangent
            corrected = self._correct(predicted, tangent)
            if corrected is None:
                step *= 0.5
                if step < s.min_step:
                    break
                continue
            new_point, iterations = corrected
            new_tangent = self._tangent(new_point, tangent)
            if np.sign(new_tangent[-1]) != np.sign(tangent[-1]) and tangent[-1] != 0.0:
                branch.folds.append(self._refine_fold(point, new_point))
            point, tangent = new_point, new_tangent
            branch.points.append(self._record(point, tangent))
            if point[-1] > max_precision or point[-1] < 0.0:
                break
            if iterations <= 3:
                step = min(step * 1.4, s.max_step)
        return branch

    def _tangent(self, point: Vector, previous: Vector | None) -> Vector:
        jac = self._jacobian.of(self._field, point)
        _, _, vt = np.linalg.svd(jac)
        tangent = vt[-1]
        if previous is not None and float(tangent @ previous) < 0.0:
            tangent = -tangent
        return tangent / np.linalg.norm(tangent)

    def _correct(self, predicted: Vector, tangent: Vector) -> tuple[Vector, int] | None:
        s = self.settings
        point = predicted.copy()
        for iteration in range(1, s.corrector_iterations + 1):
            value = np.concatenate(
                (self._field(point), [float(tangent @ (point - predicted))])
            )
            if float(np.linalg.norm(value)) < s.corrector_tolerance:
                return point, iteration
            jac = np.vstack((self._jacobian.of(self._field, point), tangent))
            try:
                point = point - np.linalg.solve(jac, value)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(point)):
                return None
        value = np.concatenate(
            (self._field(point), [float(tangent @ (point - predicted))])
        )
        return (
            (point, s.corrector_iterations)
            if float(np.linalg.norm(value)) < 1e-8
            else None
        )

    def _refine_fold(self, before: Vector, after: Vector) -> Fold:
        """Solve H = 0 together with det(D_x H) = 0, starting between the two bracketing points."""
        refiner = FoldSystem(self.game, self.chart, self._jacobian)
        result = NewtonSolver(tolerance=1e-10).solve(refiner, 0.5 * (before + after))
        point = result.point if result.converged else 0.5 * (before + after)
        return Fold(float(point[-1]), self.chart.to_profile(point[:-1]))

    def _record(self, point: Vector, tangent: Vector) -> PathPoint:
        coords = point[:-1].copy()
        return PathPoint(
            float(point[-1]), coords, self.chart.to_profile(coords), float(tangent[-1])
        )


class FoldSystem(VectorField):
    """Extended system for a fold: QRE conditions plus singularity of the x-Jacobian."""

    def __init__(
        self, game: Game, chart: LogOddsChart, jacobian: NumericalJacobian
    ) -> None:
        self._game, self._chart, self._jacobian = game, chart, jacobian

    @override
    def __call__(self, point: Vector) -> Vector:
        coords, precision = point[:-1], point[-1]
        residual = QREResidual(self._game, self._chart, precision)
        determinant = float(np.linalg.det(self._jacobian.of(residual, coords)))
        return np.concatenate((residual(coords), [determinant]))


@dataclass(frozen=True)
class QRECorrespondence:
    """All branches of the QRE correspondence on [0, max_precision] found from the principal branch
    and from every additional QRE detected at `max_precision`."""

    principal: QREBranch
    others: tuple[QREBranch, ...]

    @property
    def folds(self) -> list[Fold]:
        return [f for b in (self.principal, *self.others) for f in b.folds]


class QRECorrespondenceTracer:
    def __init__(
        self, game: Game, settings: PathFollowerSettings | None = None
    ) -> None:
        self.game = game
        self.follower = QREPathFollower(game, settings)
        self.solver = LogitQRESolver(game)

    def trace(self, max_precision: float, tolerance: float = 1e-4) -> QRECorrespondence:
        principal = self.follower.principal_branch(max_precision)
        endpoints: list[Profile] = [self._at(principal, max_precision)]
        others: list[QREBranch] = []
        for equilibrium in self.solver.all_equilibria(max_precision):
            if any(
                ProfileOps.distance(equilibrium.profile, e) < tolerance
                for e in endpoints
            ):
                continue
            start = np.concatenate(
                (self.follower.chart.to_coords(equilibrium.profile), [max_precision])
            )
            branch = self.follower.trace(
                start, direction=-1.0, max_precision=max_precision * 1.0001
            )
            others.append(branch)
            endpoints.append(self._at(branch, max_precision))
        return QRECorrespondence(principal, tuple(others))

    def _at(self, branch: QREBranch, precision: float) -> Profile:
        """The QRE at exactly `precision`, polished from the branch's final point."""
        polished = self.solver.solve(precision, initial=branch.end.profile)
        return polished.profile if polished is not None else branch.end.profile
