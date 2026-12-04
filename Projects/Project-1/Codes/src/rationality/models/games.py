"""Finite games seen as populations of players choosing among actions.

Every game exposes one operation used by all solution concepts:
given a strategy profile, the expected payoff of each pure action of each population.
QRE solvers, learning dynamics and reasoning models depend only on this interface.
"""
# src/rationality/models/games.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from .simplex import Matrix, Profile, Vector


class Game(ABC):
    """A finite game with one or more populations (player roles)."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def action_counts(self) -> tuple[int, ...]: ...

    @abstractmethod
    def payoff_vectors(self, profile: Profile) -> tuple[Vector, ...]:
        """Expected payoff of every pure action of every population, against `profile`."""

    @property
    def populations(self) -> int:
        return len(self.action_counts)

    def expected_payoffs(self, profile: Profile) -> tuple[float, ...]:
        """Expected payoff of each population when it plays its own mixed strategy."""
        return tuple(
            float(strategy @ payoffs)
            for strategy, payoffs in zip(
                profile, self.payoff_vectors(profile), strict=True
            )
        )

    def validate(self, profile: Profile) -> None:
        if tuple(len(s) for s in profile) != self.action_counts:
            raise ValueError(f"Profile shape does not match {self.name}.")


class SymmetricGame(Game):
    """A single-population game: every player faces the same population distribution."""

    @property
    @abstractmethod
    def action_count(self) -> int: ...

    @abstractmethod
    def payoffs_against(self, belief: Vector) -> Vector:
        """Expected payoff of each action when opponents are drawn from `belief`."""

    @property
    @override
    def action_counts(self) -> tuple[int, ...]:
        return (self.action_count,)

    @override
    def payoff_vectors(self, profile: Profile) -> tuple[Vector, ...]:
        (belief,) = profile
        return (self.payoffs_against(belief),)


@dataclass(frozen=True)
class BimatrixGame(Game):
    """Two-player normal-form game. `row[i, j]`, `col[i, j]`: payoffs when row plays i, column plays j."""

    row: Matrix
    col: Matrix
    label: str = "bimatrix"

    def __post_init__(self) -> None:
        if self.row.shape != self.col.shape or self.row.ndim != 2:
            raise ValueError("Payoff matrices must be 2-D and of equal shape.")

    @classmethod
    def symmetric(
        cls, payoffs: Matrix, label: str = "symmetric bimatrix"
    ) -> "BimatrixGame":
        return cls(row=payoffs, col=payoffs.T.copy(), label=label)

    @property
    @override
    def name(self) -> str:
        return self.label

    @property
    @override
    def action_counts(self) -> tuple[int, ...]:
        rows, cols = self.row.shape
        return (rows, cols)

    @override
    def payoff_vectors(self, profile: Profile) -> tuple[Vector, ...]:
        row_strategy, col_strategy = profile
        return (self.row @ col_strategy, self.col.T @ row_strategy)

    @property
    def is_symmetric(self) -> bool:
        return self.row.shape[0] == self.row.shape[1] and bool(
            np.allclose(self.col, self.row.T)
        )


@dataclass(frozen=True)
class MatrixPopulationGame(SymmetricGame):
    """Symmetric game played by one large population with pairwise matching."""

    payoffs: Matrix
    label: str = "population game"

    def __post_init__(self) -> None:
        if self.payoffs.ndim != 2 or self.payoffs.shape[0] != self.payoffs.shape[1]:
            raise ValueError("Population games need a square payoff matrix.")

    @property
    @override
    def name(self) -> str:
        return self.label

    @property
    @override
    def action_count(self) -> int:
        return int(self.payoffs.shape[0])

    @override
    def payoffs_against(self, belief: Vector) -> Vector:
        return self.payoffs @ belief


@dataclass(frozen=True)
class BeautyContest(SymmetricGame):
    """p-beauty contest in the large-population limit.

    Each player picks a number from `grid`; the target is `p` times the population mean.
    Payoff is the negative squared distance to the target, scaled by `scale`.
    With many players the mean is deterministic given the population distribution,
    so expected payoffs depend on the belief only through its mean.
    """

    p: float = 2.0 / 3.0
    grid: Vector = field(default_factory=lambda: np.arange(0.0, 101.0))
    scale: float = 1.0

    @property
    @override
    def name(self) -> str:
        return f"{self.p:.3g}-beauty contest"

    @property
    @override
    def action_count(self) -> int:
        return int(self.grid.size)

    def mean(self, belief: Vector) -> float:
        return float(self.grid @ belief)

    def target(self, belief: Vector) -> float:
        return self.p * self.mean(belief)

    @override
    def payoffs_against(self, belief: Vector) -> Vector:
        return -self.scale * (self.grid - self.target(belief)) ** 2


class GameLibrary:
    """Standard games used in the experiments and tests."""

    @staticmethod
    def stag_hunt() -> BimatrixGame:
        """A = stag, B = hare. (A,A)=4, (B,B)=3, A against B gets 0, B always gets 3."""
        return BimatrixGame.symmetric(
            np.array([[4.0, 0.0], [3.0, 3.0]]), label="stag hunt"
        )

    @staticmethod
    def matching_pennies() -> BimatrixGame:
        row = np.array([[1.0, -1.0], [-1.0, 1.0]])
        return BimatrixGame(row=row, col=-row, label="matching pennies")

    @staticmethod
    def asymmetric_pennies() -> BimatrixGame:
        """Matching pennies with a large payoff in one cell (Goeree and Holt's 'own-payoff effect' design)."""
        row = np.array([[9.0, 0.0], [0.0, 1.0]])
        col = np.array([[0.0, 1.0], [1.0, 0.0]])
        return BimatrixGame(row=row, col=col, label="asymmetric matching pennies")

    @staticmethod
    def prisoners_dilemma() -> BimatrixGame:
        return BimatrixGame.symmetric(
            np.array([[3.0, 0.0], [5.0, 1.0]]), label="prisoner's dilemma"
        )

    @staticmethod
    def shapley() -> BimatrixGame:
        """Shapley's (1964) 3×3 game: unique Nash equilibrium (uniform, uniform), fictitious play cycles."""
        row = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        col = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        return BimatrixGame(row=row, col=col, label="Shapley game")
