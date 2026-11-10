"""Learning dynamics whose rest points are logit QRE.

Both dynamics are the deterministic (expected-motion) versions, so a run is reproducible
and its rest points can be compared exactly with the QRE solver.

* Smooth fictitious play (Fudenberg and Levine 1998; Hofbauer and Sandholm 2002):
  each population keeps the running average of play and logit-responds to the others' averages.
* Boltzmann Q-learning, expected form (Sato and Crutchfield 2003; Leonardos and Piliouras 2022):
  Q_p ← Q_p + α (u_p(σ) − Q_p),  σ_p = softmax(β Q_p).
  At a rest point Q_p = u_p(σ), hence σ_p = softmax(β u_p(σ)): a logit QRE with λ = β.
"""
# src/rationality/models/learning.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from .games import Game
from .responses import LogitResponse
from .simplex import Profile, ProfileOps, Simplex, Vector


@dataclass
class Trajectory:
    profiles: list[Profile] = field(default_factory=list)

    @property
    def final(self) -> Profile:
        return self.profiles[-1]

    def distances_to(self, target: Profile) -> list[float]:
        return [ProfileOps.distance(p, target) for p in self.profiles]


class LearningDynamic(ABC):
    def __init__(self, game: Game) -> None:
        self.game = game

    @abstractmethod
    def reset(self, initial: Profile) -> None: ...

    @abstractmethod
    def step(self, t: int) -> Profile:
        """Advance one period and return the profile played in it."""

    @property
    @abstractmethod
    def label(self) -> str: ...

    def run(self, steps: int, initial: Profile | None = None) -> Trajectory:
        self.reset(initial or ProfileOps.uniform(self.game.action_counts))
        trajectory = Trajectory()
        for t in range(steps):
            trajectory.profiles.append(self.step(t))
        return trajectory


class SmoothFictitiousPlay(LearningDynamic):
    def __init__(self, game: Game, precision: float) -> None:
        super().__init__(game)
        self.response = LogitResponse(precision)
        self._beliefs: Profile = ()

    @override
    def reset(self, initial: Profile) -> None:
        self._beliefs = tuple(s.copy() for s in initial)

    @override
    def step(self, t: int) -> Profile:
        payoffs = self.game.payoff_vectors(self._beliefs)
        played = tuple(self.response.respond(u) for u in payoffs)
        weight = 1.0 / (t + 2.0)
        self._beliefs = ProfileOps.mix(self._beliefs, played, weight)
        return self._beliefs

    @property
    @override
    def label(self) -> str:
        return f"smooth fictitious play (λ={self.response.precision:g})"


class BoltzmannQLearning(LearningDynamic):
    def __init__(
        self, game: Game, temperature_inverse: float, learning_rate: float = 0.1
    ) -> None:
        super().__init__(game)
        self.beta = temperature_inverse
        self.alpha = learning_rate
        self._q: tuple[Vector, ...] = ()

    @override
    def reset(self, initial: Profile) -> None:
        """Choose Q so that the initial policy equals `initial` (Q = log σ / β, up to a constant)."""
        if self.beta <= 0.0:
            self._q = tuple(s * 0.0 for s in initial)
            return
        self._q = tuple(np.log(np.maximum(s, 1e-300)) / self.beta for s in initial)

    def policy(self) -> Profile:
        return tuple(Simplex.softmax(self.beta * q) for q in self._q)

    @override
    def step(self, t: int) -> Profile:
        profile = self.policy()
        payoffs = self.game.payoff_vectors(profile)
        self._q = tuple(
            q + self.alpha * (u - q) for q, u in zip(self._q, payoffs, strict=True)
        )
        return self.policy()

    @property
    @override
    def label(self) -> str:
        return f"Boltzmann Q-learning (β={self.beta:g}, α={self.alpha:g})"
