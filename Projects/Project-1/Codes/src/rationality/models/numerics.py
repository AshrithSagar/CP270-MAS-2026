"""Small scalar numerical tools shared by models and experiments."""
# src/rationality/models/numerics.py

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bisection:
    """Root of a continuous scalar function with a sign change on [low, high]."""

    iterations: int = 200

    def root(self, fn: Callable[[float], float], low: float, high: float) -> float:
        f_low = fn(low)
        if f_low * fn(high) > 0.0:
            raise ValueError("Bisection needs a sign change on the interval.")
        for _ in range(self.iterations):
            mid = 0.5 * (low + high)
            f_mid = fn(mid)
            if f_low * f_mid <= 0.0:
                high = mid
            else:
                low, f_low = mid, f_mid
        return 0.5 * (low + high)


@dataclass(frozen=True)
class GoldenSection:
    """Maximiser of a unimodal scalar function on [low, high]."""

    iterations: int = 200

    RATIO = (5.0**0.5 - 1.0) / 2.0

    def maximise(self, fn: Callable[[float], float], low: float, high: float) -> float:
        a, b = low, high
        c, d = b - self.RATIO * (b - a), a + self.RATIO * (b - a)
        fc, fd = fn(c), fn(d)
        for _ in range(self.iterations):
            if fc >= fd:
                b, d, fd = d, c, fc
                c = b - self.RATIO * (b - a)
                fc = fn(c)
            else:
                a, c, fc = c, d, fd
                d = a + self.RATIO * (b - a)
                fd = fn(d)
        return 0.5 * (a + b)


@dataclass(frozen=True)
class GridRoots:
    """All roots of a continuous scalar function on [low, high]: sign changes on a grid, then bisection.

    Grid points where |fn| ≤ `tolerance` are kept as roots (this catches exact corner solutions).
    Roots closer than the grid spacing can be missed; refine the grid if that matters.
    """

    points: int = 4001
    tolerance: float = 1e-14
    merge: float = 1e-7

    def find(
        self, fn: Callable[[float], float], low: float, high: float
    ) -> list[float]:
        xs = np.linspace(low, high, self.points)
        values = np.array([fn(float(x)) for x in xs])
        roots = [
            float(x)
            for x, v in zip(xs, values, strict=True)
            if abs(v) <= self.tolerance
        ]
        for i in np.flatnonzero(values[:-1] * values[1:] < 0.0):
            roots.append(Bisection(100).root(fn, float(xs[i]), float(xs[i + 1])))
        merged: list[float] = []
        for root in sorted(roots):
            if not merged or root - merged[-1] > self.merge:
                merged.append(root)
        return merged
