"""Vectors, mixed strategies and the probability simplex."""
# src/rationality/models/simplex.py

from typing import Final

import numpy as np
from numpy.typing import NDArray

type Vector = NDArray[np.float64]
type Matrix = NDArray[np.float64]
type Profile = tuple[Vector, ...]
"""One mixed strategy per population (player role)."""


class Simplex:
    """Operations on the probability simplex. Stateless; grouped for discoverability."""

    TOLERANCE: Final[float] = 1e-9

    @staticmethod
    def uniform(size: int) -> Vector:
        if size < 1:
            raise ValueError("A simplex needs at least one vertex.")
        return np.full(size, 1.0 / size)

    @staticmethod
    def vertex(size: int, index: int) -> Vector:
        point = np.zeros(size)
        point[index] = 1.0
        return point

    @staticmethod
    def softmax(scores: Vector) -> Vector:
        """Numerically stable softmax; the logit choice rule with unit precision."""
        shifted = scores - np.max(scores)
        weights = np.exp(shifted)
        return weights / weights.sum()

    @staticmethod
    def project(point: Vector) -> Vector:
        """Euclidean projection onto the simplex (sparsemax); can return exact zeros."""
        z = np.sort(point)[::-1]
        cumulative = np.cumsum(z) - 1.0
        ranks = np.arange(1, z.size + 1)
        size = int(ranks[z - cumulative / ranks > 0.0][-1])
        return np.maximum(point - cumulative[size - 1] / size, 0.0)

    @staticmethod
    def normalise(weights: Vector) -> Vector:
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("Cannot normalise a non-positive weight vector.")
        return weights / total

    @staticmethod
    def contains(point: Vector, tolerance: float = TOLERANCE) -> bool:
        return bool(
            np.all(point >= -tolerance)
            and abs(point.sum() - 1.0) <= tolerance * point.size
        )

    @staticmethod
    def entropy(point: Vector) -> float:
        support = point[point > 0.0]
        return float(-(support * np.log(support)).sum())

    @staticmethod
    def kl_divergence(p: Vector, q: Vector) -> float:
        mask = p > 0.0
        return float((p[mask] * np.log(p[mask] / q[mask])).sum())

    @staticmethod
    def total_variation(p: Vector, q: Vector) -> float:
        return 0.5 * float(np.abs(p - q).sum())


class ProfileOps:
    """Operations on strategy profiles (tuples of mixed strategies)."""

    @staticmethod
    def uniform(action_counts: tuple[int, ...]) -> Profile:
        return tuple(Simplex.uniform(n) for n in action_counts)

    @staticmethod
    def distance(a: Profile, b: Profile) -> float:
        """Largest total-variation distance across populations."""
        return max(Simplex.total_variation(x, y) for x, y in zip(a, b, strict=True))

    @staticmethod
    def mix(a: Profile, b: Profile, weight_on_b: float) -> Profile:
        return tuple(
            (1.0 - weight_on_b) * x + weight_on_b * y for x, y in zip(a, b, strict=True)
        )
