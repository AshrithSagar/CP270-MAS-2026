"""Finite normal-form games with any number of agents, stored as one payoff array per agent."""
# src/rationality/models/normal_form.py

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

type PayoffArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
type Profile = tuple[int, ...]


@dataclass(frozen=True)
class NormalFormGame:
    """`payoffs[i]` has shape (m_1, …, m_n): agent i's payoff at each pure profile."""

    payoffs: tuple[PayoffArray, ...]
    actions: tuple[np.ndarray, ...] | None = None  # optional labels per agent

    def __post_init__(self) -> None:
        shapes = {p.shape for p in self.payoffs}
        if len(shapes) != 1 or len(next(iter(shapes))) != len(self.payoffs):
            raise ValueError(
                "Need one payoff array per agent, all of shape (m_1, …, m_n)."
            )

    @classmethod
    def from_bimatrix(
        cls, row: np.ndarray, col: np.ndarray, labels: np.ndarray | None = None
    ) -> NormalFormGame:
        actions = None if labels is None else (labels, labels)
        return cls((row.astype(float), col.astype(float)), actions)

    @classmethod
    def symmetric(
        cls, payoffs: np.ndarray, labels: np.ndarray | None = None
    ) -> NormalFormGame:
        """Two-player symmetric game: `payoffs[i, j]` = own payoff of action i against j."""
        return cls.from_bimatrix(payoffs, payoffs.T, labels)

    @property
    def agents(self) -> int:
        return len(self.payoffs)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.payoffs[0].shape

    def label(self, profile: Profile) -> tuple[int, ...]:
        """Profile in action labels (e.g. requested amounts) rather than indices."""
        if self.actions is None:
            return profile
        return tuple(int(self.actions[i][a]) for i, a in enumerate(profile))

    def labels(self, profiles: Sequence[Profile]) -> list[tuple[int, ...]]:
        return [self.label(p) for p in profiles]
