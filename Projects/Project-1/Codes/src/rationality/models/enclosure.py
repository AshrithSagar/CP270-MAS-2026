"""Rigorous enclosure of the stag-hunt fold λ* with exact rational arithmetic.

Symmetric logit QRE of the stag hunt (stag 4/0, hare 3) solve
    h(p, λ) = log(p / (1 − p)) − λ (4p − 3) = 0.
The cooperative branch is born at a fold where h = ∂h/∂p = 0, i.e.
    λ = 1 / (4p(1 − p))   and   g(p) := log(p/(1−p)) − (4p − 3) / (4p(1 − p)) = 0.
On (3/4, 1),
    g'(p) = −(4p − 3)(2p − 1) / (4p²(1 − p)²) < 0,
so g has at most one root there, and a sign change g(a) > 0 > g(b) proves that the
fold p* lies in [a, b]. Since λ = 1/(4p(1−p)) is increasing for p > 1/2, the fold
precision is enclosed by [λ(a), λ(b)].

Every quantity is a `Fraction`; logarithms use the series
    log r = 2 atanh(y),  y = (r − 1)/(r + 1),
with an explicit bound on the tail, so all bounds are proved, not estimated.
"""
# src/rationality/models/enclosure.py

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor


@dataclass(frozen=True)
class Enclosure:
    """A closed interval [low, high] of rationals that provably contains a quantity."""

    low: Fraction
    high: Fraction

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError("Empty enclosure.")

    @property
    def width(self) -> Fraction:
        return self.high - self.low

    def __neg__(self) -> Enclosure:
        return Enclosure(-self.high, -self.low)

    def __add__(self, other: Enclosure) -> Enclosure:
        return Enclosure(self.low + other.low, self.high + other.high)

    def shifted(self, value: Fraction) -> Enclosure:
        return Enclosure(self.low + value, self.high + value)

    def scaled(self, factor: int) -> Enclosure:
        if factor >= 0:
            return Enclosure(self.low * factor, self.high * factor)
        return Enclosure(self.high * factor, self.low * factor)


@dataclass(frozen=True)
class RationalLogarithm:
    """Proved bounds on log(r) for rational r > 0, rounded outward to a dyadic grid."""

    bits: int = 96

    def _round_out(self, low: Fraction, high: Fraction) -> Enclosure:
        scale = 2**self.bits
        return Enclosure(
            Fraction(floor(low * scale), scale), Fraction(ceil(high * scale), scale)
        )

    def _atanh_series(self, y: Fraction) -> Enclosure:
        """2·atanh(y) for 0 ≤ |y| ≤ 1/2, with the tail bounded by a geometric series."""
        if abs(y) > Fraction(1, 2):
            raise ValueError("Series used outside its fast-convergence range.")
        tolerance = Fraction(1, 2 ** (self.bits + 8))
        total, power, n = Fraction(0), y, 0
        while True:
            total += power / (2 * n + 1)
            power *= y * y
            n += 1
            tail = abs(power) / (2 * n + 1) / (1 - y * y)
            if tail < tolerance:
                break
        return self._round_out(2 * (total - tail), 2 * (total + tail))

    def log_two(self) -> Enclosure:
        return self._atanh_series(Fraction(1, 3))

    def log(self, r: Fraction) -> Enclosure:
        """log r = m·log 2 + log(r / 2^m), with r / 2^m in [2/3, 4/3]."""
        if r <= 0:
            raise ValueError("Logarithm of a non-positive number.")
        m = 0
        reduced = r
        while reduced > Fraction(4, 3):
            reduced /= 2
            m += 1
        while reduced < Fraction(2, 3):
            reduced *= 2
            m -= 1
        rest = self._atanh_series((reduced - 1) / (reduced + 1))
        return rest + self.log_two().scaled(m)


@dataclass(frozen=True)
class FoldCertificate:
    """The result: enclosures of the fold point and its precision, with the sign check."""

    stag: Enclosure
    precision: Enclosure
    g_at_low: Enclosure
    g_at_high: Enclosure

    @property
    def proved(self) -> bool:
        return self.g_at_low.low > 0 and self.g_at_high.high < 0


@dataclass(frozen=True)
class StagHuntFoldEnclosure:
    """Bisection on g over (3/4, 1) with proved signs; returns a certified enclosure."""

    logarithm: RationalLogarithm = RationalLogarithm()
    steps: int = 44

    def g(self, p: Fraction) -> Enclosure:
        rational = (4 * p - 3) / (4 * p * (1 - p))
        return self.logarithm.log(p / (1 - p)).shifted(-rational)

    @staticmethod
    def precision_at(p: Fraction) -> Fraction:
        return 1 / (4 * p * (1 - p))

    def certify(self) -> FoldCertificate:
        low, high = Fraction(3, 4) + Fraction(1, 64), Fraction(63, 64)
        if not (self.g(low).low > 0 and self.g(high).high < 0):
            raise ArithmeticError("No proved sign change on the initial bracket.")
        for _ in range(self.steps):
            middle = (low + high) / 2
            value = self.g(middle)
            if value.low > 0:
                low = middle
            elif value.high < 0:
                high = middle
            else:
                break
        return FoldCertificate(
            stag=Enclosure(low, high),
            precision=Enclosure(self.precision_at(low), self.precision_at(high)),
            g_at_low=self.g(low),
            g_at_high=self.g(high),
        )
