"""Response rules: utilities over actions -> probability over actions."""
# src/rationality/core.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp
from typing import override

## ── Response rules ───────────────────────────────────────────────────────────


class Response(ABC):
    """Maps utilities over actions to a probability vector over actions."""

    @abstractmethod
    def respond(self, utilities: Sequence[float]) -> list[float]: ...

    def expected_action(
        self, utilities: Sequence[float], actions: Sequence[float]
    ) -> float:
        """Expected value of the chosen action under this response."""
        probs = self.respond(utilities)
        return sum(p * a for p, a in zip(probs, actions, strict=True))


@dataclass(frozen=True)
class ArgMax(Response):
    """Classical best response: point mass on the highest-utility action."""

    @override
    def respond(self, utilities: Sequence[float]) -> list[float]:
        best = max(range(len(utilities)), key=utilities.__getitem__)
        return [1.0 if i == best else 0.0 for i in range(len(utilities))]


@dataclass(frozen=True)
class Logit(Response):
    """Logit (QRE-style) response with precision lam >= 0. lam = 0 is uniform."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam < 0.0:
            raise ValueError(f"lam must be non-negative, got {self.lam}")

    @override
    def respond(self, utilities: Sequence[float]) -> list[float]:
        scores = [self.lam * u for u in utilities]
        top = max(scores)  # shift for numerical stability
        weights = [exp(s - top) for s in scores]
        total = sum(weights)
        return [w / total for w in weights]
