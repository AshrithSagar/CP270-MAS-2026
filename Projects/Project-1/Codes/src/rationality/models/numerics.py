"""Small scalar numerical tools shared by models and experiments."""
# src/rationality/models/numerics.py

from collections.abc import Callable
from dataclasses import dataclass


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
