"""Fitting one-parameter choice models to aggregate choice data, and model-recovery studies.

A `ChoiceModel` maps a scalar parameter to a predicted choice distribution in a symmetric game.
Estimation is maximum likelihood over a bounded interval (coarse grid, then golden-section
refinement). A recovery study simulates data from known models and checks how often
the true model attains the higher likelihood.
"""
# src/rationality/models/estimation.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import log, sqrt
from typing import Final, override

import numpy as np

from .games import SymmetricGame
from .hierarchy import CognitiveHierarchy, PoissonLevels
from .qre import LogitQRESolver
from .responses import ResponseRule
from .simplex import Simplex, Vector


@dataclass(frozen=True)
class ParameterRange:
    low: float
    high: float
    log_scale: bool = False

    def to_internal(self, value: float) -> float:
        return log(value) if self.log_scale else value

    def to_external(self, internal: float) -> float:
        return float(np.exp(internal)) if self.log_scale else internal

    @property
    def internal_bounds(self) -> tuple[float, float]:
        return (self.to_internal(self.low), self.to_internal(self.high))


@dataclass(frozen=True)
class ChoiceData:
    counts: Vector

    @property
    def size(self) -> int:
        return int(self.counts.sum())

    @classmethod
    def sample(
        cls, distribution: Vector, size: int, rng: np.random.Generator
    ) -> ChoiceData:
        return cls(rng.multinomial(size, distribution).astype(float))


class ChoiceModel(ABC):
    """A one-parameter family of predicted choice distributions."""

    TREMBLE: Final[float] = 1e-4
    """Mixing weight on uniform play, so that no action has zero predicted probability."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def parameter(self) -> ParameterRange: ...

    @abstractmethod
    def predict(self, value: float) -> Vector: ...

    def predict_with_tremble(self, value: float) -> Vector:
        prediction = self.predict(value)
        return (1.0 - self.TREMBLE) * prediction + self.TREMBLE * Simplex.uniform(
            prediction.size
        )

    def log_likelihood(self, value: float, data: ChoiceData) -> float:
        return float(data.counts @ np.log(self.predict_with_tremble(value)))


class QREChoiceModel(ChoiceModel):
    """Symmetric logit QRE on the principal branch, parameter λ."""

    def __init__(
        self, game: SymmetricGame, parameter: ParameterRange, ladder: int = 12
    ) -> None:
        self._game, self._parameter, self._ladder = game, parameter, ladder
        self._solver = LogitQRESolver(game)
        self._cache: dict[float, Vector] = {}

    @property
    @override
    def name(self) -> str:
        return "QRE"

    @property
    @override
    def parameter(self) -> ParameterRange:
        return self._parameter

    @override
    def predict(self, value: float) -> Vector:
        key = round(value, 12)
        if key not in self._cache:
            self._cache[key] = self._continue_to(value)
        return self._cache[key]

    def _continue_to(self, value: float) -> Vector:
        """Warm-started solves along a geometric ladder of λ, which keeps to the principal branch."""
        profile = (Simplex.uniform(self._game.action_count),)
        for precision in np.geomspace(max(value, 1e-12) * 1e-3, value, self._ladder):
            equilibrium = self._solver.solve(float(precision), initial=profile)
            if equilibrium is None:
                raise RuntimeError(f"QRE solve failed at λ={precision:g}.")
            profile = equilibrium.profile
        return profile[0]


class CHChoiceModel(ChoiceModel):
    """Poisson cognitive hierarchy with a fixed response rule, parameter τ."""

    def __init__(
        self,
        game: SymmetricGame,
        response: ResponseRule,
        parameter: ParameterRange,
        max_level: int = 12,
    ) -> None:
        self._game = game
        self._response = response
        self._parameter = parameter
        self._max_level = max_level

    @property
    @override
    def name(self) -> str:
        return "CH"

    @property
    @override
    def parameter(self) -> ParameterRange:
        return self._parameter

    @override
    def predict(self, value: float) -> Vector:
        model = CognitiveHierarchy(
            self._game, PoissonLevels(value), self._response, self._max_level
        )
        return model.aggregate()


@dataclass(frozen=True)
class MaximumLikelihoodFit:
    model: ChoiceModel
    value: float
    log_likelihood: float


@dataclass(frozen=True)
class MaximumLikelihoodEstimator:
    grid_points: int = 31
    refinement_iterations: int = 40

    GOLDEN: Final[float] = (sqrt(5.0) - 1.0) / 2.0

    def fit(self, model: ChoiceModel, data: ChoiceData) -> MaximumLikelihoodFit:
        rng = model.parameter
        low, high = rng.internal_bounds
        grid = np.linspace(low, high, self.grid_points)
        scores = [model.log_likelihood(rng.to_external(g), data) for g in grid]
        best = int(np.argmax(scores))
        a, b = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
        for _ in range(self.refinement_iterations):
            c, d = b - self.GOLDEN * (b - a), a + self.GOLDEN * (b - a)
            if model.log_likelihood(rng.to_external(c), data) >= model.log_likelihood(
                rng.to_external(d), data
            ):
                b = d
            else:
                a = c
        value = rng.to_external(0.5 * (a + b))
        candidate = model.log_likelihood(value, data)
        if candidate < scores[best]:
            value, candidate = rng.to_external(float(grid[best])), scores[best]
        return MaximumLikelihoodFit(model, value, candidate)


@dataclass(frozen=True)
class Generator:
    model: ChoiceModel
    value: float


@dataclass(frozen=True)
class RecoveryRow:
    true_model: str
    sample_size: int
    recovery_rate: float
    replications: int


@dataclass
class ModelRecoveryStudy:
    """Simulate data from each generator; fit every candidate; record how often the truth wins."""

    generators: list[Generator]
    candidates: list[ChoiceModel]
    sample_sizes: list[int]
    replications: int = 100
    seed: int = 20261110
    estimator: MaximumLikelihoodEstimator = field(
        default_factory=MaximumLikelihoodEstimator
    )

    def run(self) -> list[RecoveryRow]:
        rng = np.random.default_rng(self.seed)
        rows: list[RecoveryRow] = []
        for generator in self.generators:
            distribution = generator.model.predict_with_tremble(generator.value)
            for size in self.sample_sizes:
                wins = 0
                for _ in range(self.replications):
                    data = ChoiceData.sample(distribution, size, rng)
                    fits = [self.estimator.fit(c, data) for c in self.candidates]
                    winner = max(fits, key=lambda f: f.log_likelihood)
                    wins += int(winner.model.name == generator.model.name)
                rows.append(
                    RecoveryRow(
                        generator.model.name,
                        size,
                        wins / self.replications,
                        self.replications,
                    )
                )
        return rows


class TabulatedChoiceModel(ChoiceModel):
    """Decorator: evaluates a model once on a grid of parameter values and interpolates between them.

    Makes repeated likelihood evaluation cheap (used in recovery studies). Interpolation is linear
    in the internal (possibly log) parameter scale.
    """

    def __init__(self, inner: ChoiceModel, points: int = 241) -> None:
        self._inner = inner
        low, high = inner.parameter.internal_bounds
        self._grid = np.linspace(low, high, points)
        self._table = np.array(
            [inner.predict(inner.parameter.to_external(float(g))) for g in self._grid]
        )

    @property
    @override
    def name(self) -> str:
        return self._inner.name

    @property
    @override
    def parameter(self) -> ParameterRange:
        return self._inner.parameter

    @override
    def predict(self, value: float) -> Vector:
        position = float(
            np.interp(
                self.parameter.to_internal(value),
                self._grid,
                np.arange(self._grid.size),
            )
        )
        lower = int(np.floor(position))
        upper = min(lower + 1, self._grid.size - 1)
        weight = position - lower
        return Simplex.normalise(
            (1.0 - weight) * self._table[lower] + weight * self._table[upper]
        )
