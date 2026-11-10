"""Response rules: maps from a vector of action payoffs to a mixed strategy."""
# src/rationality/models/responses.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from .simplex import Simplex, Vector


class ResponseRule(ABC):
    """How an agent turns expected payoffs into choice probabilities."""

    @abstractmethod
    def respond(self, payoffs: Vector) -> Vector: ...

    @property
    @abstractmethod
    def label(self) -> str: ...


@dataclass(frozen=True)
class BestResponse(ResponseRule):
    """Exact best response; ties within `tolerance` are split uniformly."""

    tolerance: float = 1e-12

    @override
    def respond(self, payoffs: Vector) -> Vector:
        best = payoffs >= payoffs.max() - self.tolerance
        return Simplex.normalise(best.astype(float))

    @property
    @override
    def label(self) -> str:
        return "best response"


@dataclass(frozen=True)
class LogitResponse(ResponseRule):
    """Logit (softmax) response with precision `precision` (λ).

    Equivalently the maximiser of  σ·u + H(σ)/λ  over the simplex (Gibbs variational principle).
    """

    precision: float

    def __post_init__(self) -> None:
        if self.precision < 0.0:
            raise ValueError("Precision must be non-negative.")

    @override
    def respond(self, payoffs: Vector) -> Vector:
        return Simplex.softmax(self.precision * payoffs)

    @property
    @override
    def label(self) -> str:
        return f"logit(λ={self.precision:g})"

    def objective(self, strategy: Vector, payoffs: Vector) -> float:
        """Entropy-regularised value whose unique maximiser is `respond(payoffs)`."""
        bonus = (
            Simplex.entropy(strategy) / self.precision if self.precision > 0 else np.inf
        )
        return float(strategy @ payoffs) + bonus
