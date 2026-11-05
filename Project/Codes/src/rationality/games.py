"""Games know payoffs only. They do not form beliefs or choose responses."""
# src/rationality/games.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, override

## ── Population games ─────────────────────────────────────────────────────────


class PopulationGame(ABC):
    """One player against a population. Payoff depends on own action and the
    population mean action."""

    @abstractmethod
    def actions(self) -> Sequence[float]: ...

    @abstractmethod
    def payoff(self, own: float, population_mean: float) -> float: ...

    def utilities(self, population_mean: float) -> list[float]:
        """Payoff of every action against a given population mean."""
        return [self.payoff(a, population_mean) for a in self.actions()]


@dataclass(frozen=True)
class TwoThirdsGame(PopulationGame):
    """Choose x in [lo, hi]; closest to ratio * population mean wins."""

    lo: float = 0.0
    hi: float = 100.0
    grid_size: int = 1001
    ratio: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        if self.grid_size < 2 or self.hi <= self.lo:
            raise ValueError("need grid_size >= 2 and hi > lo")

    @override
    def actions(self) -> Sequence[float]:
        step = (self.hi - self.lo) / (self.grid_size - 1)
        return [self.lo + i * step for i in range(self.grid_size)]

    @override
    def payoff(self, own: float, population_mean: float) -> float:
        return -abs(own - self.ratio * population_mean)


## ── Normal-form games ────────────────────────────────────────────────────────

Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class BimatrixGame:
    """Two-player normal-form game. A[i][j] is the row payoff, B[i][j] the
    column payoff, when row plays i and column plays j."""

    A: Matrix
    B: Matrix

    def __post_init__(self) -> None:
        if not self.A or not self.A[0]:
            raise ValueError("A must be non-empty")
        rows, cols = len(self.A), len(self.A[0])
        if len(self.B) != rows or any(len(r) != cols for r in (*self.A, *self.B)):
            raise ValueError("A and B must share one rectangular shape")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.A), len(self.A[0])

    @property
    def is_symmetric(self) -> bool:
        return self.B == self._transpose(self.A)

    def row_utilities(self, y: Sequence[float]) -> list[float]:
        """Row player's payoff for each action, against column mix y."""
        return [sum(a * b for a, b in zip(row, y, strict=True)) for row in self.A]

    def col_utilities(self, x: Sequence[float]) -> list[float]:
        """Column player's payoff for each action, against row mix x."""
        return [
            sum(xi * bi for xi, bi in zip(x, col, strict=True))
            for col in zip(*self.B, strict=True)
        ]

    @classmethod
    def symmetric(cls, A: Matrix) -> Self:
        """Symmetric game: column payoffs are the transpose of row payoffs."""
        return cls(A=A, B=cls._transpose(A))

    @classmethod
    def stag_hunt(
        cls, aa: float = 4.0, ab: float = 0.0, ba: float = 3.0, bb: float = 3.0
    ) -> Self:
        """Symmetric stag hunt with actions (A, B)."""
        return cls.symmetric(((aa, ab), (ba, bb)))

    @staticmethod
    def _transpose(m: Matrix) -> Matrix:
        return tuple(tuple(col) for col in zip(*m, strict=True))
