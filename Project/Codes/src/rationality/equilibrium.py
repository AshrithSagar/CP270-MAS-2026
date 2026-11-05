"""Logit quantal response equilibria: exact symmetric 2x2 reduction, and a
damped fixed-point solver for general bimatrix games."""
# src/rationality/equilibrium.py

## ── Imports ──────────────────────────────────────────────────────────────────

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, log, sqrt
from typing import Final

from rationality.core import Logit
from rationality.games import BimatrixGame

## ── Symmetric 2x2 games: exact reduction ─────────────────────────────────────


class SymmetricQRE:
    """Symmetric logit QREs of a symmetric 2x2 game.

    Let p = Pr(opponent plays action 0). Then uA(p) - uB(p) = slope*p + intercept,
    and a symmetric QRE solves logit(p) = lam * (slope*p + intercept), i.e. the
    zeros in (0, 1) of

        h(p) = lam * (slope*p + intercept) - logit(p).
    """

    LOWER: Final[float] = 1e-12
    GRID_POINTS: Final[int] = 2000
    BISECT_ITERS: Final[int] = 200

    def __init__(self, game: BimatrixGame) -> None:
        if game.shape != (2, 2):
            raise ValueError("SymmetricQRE needs a 2x2 game")
        if not game.is_symmetric:
            raise ValueError("SymmetricQRE needs a symmetric game")
        a = game.A
        self.slope: float = a[0][0] - a[0][1] - a[1][0] + a[1][1]
        self.intercept: float = a[0][1] - a[1][1]

    def h(self, p: float, lam: float) -> float:
        return lam * (self.slope * p + self.intercept) - log(p / (1.0 - p))

    def roots(self, lam: float) -> list[float]:
        """All symmetric QREs in (0, 1), found by sign changes and bisection."""
        grid = self._grid()
        vals = [self.h(p, lam) for p in grid]
        roots: list[float] = []
        for (a, b), (fa, fb) in zip(zip(grid, grid[1:]), zip(vals, vals[1:])):
            if fa == 0.0:
                roots.append(a)
            elif fa * fb < 0.0:
                roots.append(self._bisect(lambda p: self.h(p, lam), a, b))
        return roots

    def threshold(self, hi: float = 100.0) -> float:
        """lam* at which the upper pair of symmetric QREs is born (tangency)."""
        if self.slope <= 0.0:
            raise ValueError("threshold analysis assumes slope > 0")
        lo = 4.0 / self.slope
        if self._upper_max(lo) >= 0.0:
            raise ValueError("no multiplicity: upper maximum is non-negative")
        while self._upper_max(hi) <= 0.0:
            hi *= 2.0
            if hi > 1e6:
                raise ValueError("could not bracket the threshold")
        return self._bisect(self._upper_max, lo, hi)

    def _upper_max(self, lam: float) -> float:
        """Maximum of h over (1/2, 1), attained at p(1 - p) = 1 / (lam * slope)."""
        p_star = 0.5 * (1.0 + sqrt(1.0 - 4.0 / (lam * self.slope)))
        return self.h(p_star, lam)

    def _grid(self) -> list[float]:
        """Log-spaced near 0 (to resolve small roots), linear on (1/2, 1)."""
        n = self.GRID_POINTS
        lo_log, hi_log = log(self.LOWER), log(0.5)
        lower = [exp(lo_log + i * (hi_log - lo_log) / n) for i in range(n + 1)]
        upper = [0.5 + i * (1.0 - self.LOWER - 0.5) / n for i in range(1, n + 1)]
        return sorted(set(lower + upper))

    def _bisect(self, f: Callable[[float], float], a: float, b: float) -> float:
        """Root of f in [a, b], assuming f(a) and f(b) have opposite signs."""
        fa = f(a)
        for _ in range(self.BISECT_ITERS):
            m = 0.5 * (a + b)
            fm = f(m)
            if fa * fm <= 0.0:
                b = m
            else:
                a, fa = m, fm
        return 0.5 * (a + b)


## ── General bimatrix games: damped fixed point ───────────────────────────────


@dataclass(frozen=True)
class LogitQRE:
    """Logit QRE of a bimatrix game by damped fixed-point iteration.

    Convergence is not guaranteed for every game or lam. Check the result
    against the fixed-point condition before relying on it.
    """

    game: BimatrixGame
    lam: float
    iters: int = 10_000
    damping: float = 0.1
    tol: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.damping <= 1.0:
            raise ValueError("damping must lie in (0, 1]")

    def solve(self) -> tuple[list[float], list[float]]:
        m, n = self.game.shape
        x = [1.0 / m] * m
        y = [1.0 / n] * n
        resp = Logit(self.lam)
        for _ in range(self.iters):
            x_new = resp.respond(self.game.row_utilities(y))
            y_new = resp.respond(self.game.col_utilities(x))
            x_next = self._mix(x, x_new)
            y_next = self._mix(y, y_new)
            delta = max(abs(a - b) for a, b in zip(x + y, x_next + y_next))
            x, y = x_next, y_next
            if delta < self.tol:
                break
        return x, y

    def _mix(self, old: list[float], new: list[float]) -> list[float]:
        d = self.damping
        return [(1.0 - d) * a + d * b for a, b in zip(old, new, strict=True)]
