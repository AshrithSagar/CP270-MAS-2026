"""
Games
"""
# src/mas/game/games.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from itertools import product
from typing import Literal, override

# ── Typings ───────────────────────────────────────────────────────────────────

type Profile[PlayerT: Hashable, StrategyT: Hashable] = Mapping[PlayerT, StrategyT]
type _PayoffFn[PlayerT: Hashable, StrategyT: Hashable] = Callable[
    [PlayerT, Profile[PlayerT, StrategyT]], float
]
type Role = Literal["row", "col"]

## ── Game ─────────────────────────────────────────────────────────────────────


class Game[PlayerT: Hashable](ABC):
    """Common interface for a multi-agent game."""

    @property
    @abstractmethod
    def players(self) -> Sequence[PlayerT]:
        """Players participating in the game."""
        raise NotImplementedError

    @property
    def num_players(self) -> int:
        return len(self.players)


class StrategicFormGame[PlayerT: Hashable, StrategyT: Hashable](Game[PlayerT], ABC):
    """Finite strategic-form game."""

    @abstractmethod
    def strategies(self, player: PlayerT) -> Sequence[StrategyT]:
        """Strategies available to a player."""

    @abstractmethod
    def payoff(self, player: PlayerT, profile: Profile[PlayerT, StrategyT]) -> float:
        """Payoff to a player under a complete strategy profile."""

    # ── Shared behaviour ──────────────────────────────────────────────────────

    def profiles(self) -> Iterator[Profile[PlayerT, StrategyT]]:
        """Every complete strategy profile."""
        return self._enumerate(self.players)

    def opponent_profiles(
        self, player: PlayerT
    ) -> Iterator[Profile[PlayerT, StrategyT]]:
        """Every strategy profile s_{-i} of the opponents of `player`."""
        return self._enumerate(tuple(p for p in self.players if p != player))

    def payoffs_against(
        self, player: PlayerT, opponents: Profile[PlayerT, StrategyT]
    ) -> dict[StrategyT, float]:
        """u_i(s_i, s_{-i}) for each own strategy s_i."""
        return {
            s: self.payoff(player, self.extend(opponents, player, s))
            for s in self.strategies(player)
        }

    def best_responses(
        self, player: PlayerT, opponents: Profile[PlayerT, StrategyT]
    ) -> set[StrategyT]:
        """Own strategies that maximise payoff against `opponents`."""
        payoffs = self.payoffs_against(player, opponents)
        best = max(payoffs.values())
        return {s for s, u in payoffs.items() if u == best}

    # ── Profile manipulation ──────────────────────────────────────────────────

    @staticmethod
    def extend(
        opponents: Profile[PlayerT, StrategyT], player: PlayerT, strategy: StrategyT
    ) -> Profile[PlayerT, StrategyT]:
        """Combine s_i and s_{-i} into a complete profile."""
        return {**opponents, player: strategy}

    @staticmethod
    def restrict(
        profile: Profile[PlayerT, StrategyT], player: PlayerT
    ) -> Profile[PlayerT, StrategyT]:
        """Project a complete profile onto s_{-i}."""
        return {p: s for p, s in profile.items() if p != player}

    # ── Internal ──────────────────────────────────────────────────────────────

    def _enumerate(
        self, players: Sequence[PlayerT]
    ) -> Iterator[Profile[PlayerT, StrategyT]]:
        for combo in product(*(self.strategies(p) for p in players)):
            yield dict(zip(players, combo, strict=True))


class FunctionalGame[PlayerT: Hashable, StrategyT: Hashable](
    StrategicFormGame[PlayerT, StrategyT]
):
    """Strategic-form game defined by a strategy map and a payoff function.

    Payoffs are computed lazily, so this works for games too large to tabulate.
    """

    def __init__(
        self,
        strategies: Mapping[PlayerT, Sequence[StrategyT]],
        payoff_fn: _PayoffFn[PlayerT, StrategyT],
    ) -> None:
        if not strategies:
            raise ValueError("A game needs at least one player.")
        if any(len(s) == 0 for s in strategies.values()):
            raise ValueError("Every player needs at least one strategy.")
        self._strategies: dict[PlayerT, tuple[StrategyT, ...]] = {
            p: tuple(s) for p, s in strategies.items()
        }
        self._payoff_fn: _PayoffFn[PlayerT, StrategyT] = payoff_fn

    @property
    @override
    def players(self) -> tuple[PlayerT, ...]:
        return tuple(self._strategies)

    @override
    def strategies(self, player: PlayerT) -> tuple[StrategyT, ...]:
        return self._strategies[player]

    @override
    def payoff(self, player: PlayerT, profile: Profile[PlayerT, StrategyT]) -> float:
        return self._payoff_fn(player, profile)


class BimatrixGame[StrategyT: Hashable](FunctionalGame[Role, StrategyT]):
    """Two-player game defined by a row payoff matrix and a column payoff matrix."""

    def __init__(
        self,
        row_strategies: Sequence[StrategyT],
        col_strategies: Sequence[StrategyT],
        row_payoffs: Sequence[Sequence[float]],
        col_payoffs: Sequence[Sequence[float]],
        name: str = "",
    ) -> None:
        self.name: str = name

        rows, cols = len(row_strategies), len(col_strategies)
        self._check_shape(row_payoffs, rows, cols, "row")
        self._check_shape(col_payoffs, rows, cols, "col")

        self._row_index: dict[StrategyT, int] = {
            s: i for i, s in enumerate(row_strategies)
        }
        self._col_index: dict[StrategyT, int] = {
            s: j for j, s in enumerate(col_strategies)
        }
        self._matrices: Mapping[Role, Sequence[Sequence[float]]] = {
            "row": row_payoffs,
            "col": col_payoffs,
        }
        super().__init__(
            strategies={"row": row_strategies, "col": col_strategies},
            payoff_fn=self._payoff,
        )

    def _payoff(self, player: Role, profile: Profile[Role, StrategyT]) -> float:
        i = self._row_index[profile["row"]]
        j = self._col_index[profile["col"]]
        return self._matrices[player][i][j]

    @staticmethod
    def _check_shape(
        matrix: Sequence[Sequence[float]], rows: int, cols: int, name: str
    ) -> None:
        if len(matrix) != rows or any(len(r) != cols for r in matrix):
            raise ValueError(f"{name} payoff matrix must be {rows}x{cols}.")


class BayesianGame[PlayerT: Hashable, StrategyT: Hashable](Game[PlayerT], ABC):
    """Bayesian game with types and beliefs."""


## ─────────────────────────────────────────────────────────────────────────────
