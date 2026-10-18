"""
Algorithms
"""
# src/mas/game/algorithms.py

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Any, override

from mas.game.games import Game, Profile, StrategicFormGame

## ── Algorithms ───────────────────────────────────────────────────────────────

# ── Results ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MaxMinResult[StrategyT: Hashable]:
    """Maxmin result for one player."""

    value: float
    strategies: set[StrategyT]


@dataclass(frozen=True, slots=True)
class MinMaxResult[PlayerT: Hashable, StrategyT: Hashable]:
    """Minmax result for one player."""

    value: float
    punishing_opponent_profiles: tuple[Profile[PlayerT, StrategyT], ...]


@dataclass(frozen=True, slots=True)
class StrategicAnalysis[PlayerT: Hashable, StrategyT: Hashable]:
    """Full analysis of a strategic-form game."""

    strictly_dominant: Mapping[PlayerT, set[StrategyT]]
    weakly_dominant: Mapping[PlayerT, set[StrategyT]]
    union_best_responses: Mapping[PlayerT, set[StrategyT]]
    pure_nash: tuple[Profile[PlayerT, StrategyT], ...]
    maxmin: Mapping[PlayerT, MaxMinResult[StrategyT]]
    minmax: Mapping[PlayerT, MinMaxResult[PlayerT, StrategyT]]


# ── Algorithm contract ────────────────────────────────────────────────────────


class GameAlgorithm[GameT: Game[Any], ResultT](ABC):
    """An algorithm that computes a result from a game."""

    @abstractmethod
    def run(self, game: GameT, /) -> ResultT:
        """Compute a result for the supplied game."""


# ── Dominance relations ───────────────────────────────────────────────────────


class DominanceRelation[PlayerT: Hashable, StrategyT: Hashable](ABC):
    """Decides whether one strategy dominates another for a player."""

    @abstractmethod
    def holds(
        self,
        game: StrategicFormGame[PlayerT, StrategyT],
        player: PlayerT,
        dominant: StrategyT,
        dominated: StrategyT,
    ) -> bool:
        """True if `dominant` dominates `dominated` for `player`."""

    @staticmethod
    def _payoff_pairs(
        game: StrategicFormGame[PlayerT, StrategyT],
        player: PlayerT,
        a: StrategyT,
        b: StrategyT,
    ) -> list[tuple[float, float]]:
        """(u_i(a, s_{-i}), u_i(b, s_{-i})) for every opponent profile."""
        return [
            (
                game.payoff(player, game.extend(opp, player, a)),
                game.payoff(player, game.extend(opp, player, b)),
            )
            for opp in game.opponent_profiles(player)
        ]


class StrictDominance[PlayerT: Hashable, StrategyT: Hashable](
    DominanceRelation[PlayerT, StrategyT]
):
    @override
    def holds(
        self,
        game: StrategicFormGame[PlayerT, StrategyT],
        player: PlayerT,
        dominant: StrategyT,
        dominated: StrategyT,
    ) -> bool:
        pairs = self._payoff_pairs(game, player, dominant, dominated)
        return all(u > v for u, v in pairs)


class WeakDominance[PlayerT: Hashable, StrategyT: Hashable](
    DominanceRelation[PlayerT, StrategyT]
):
    @override
    def holds(
        self,
        game: StrategicFormGame[PlayerT, StrategyT],
        player: PlayerT,
        dominant: StrategyT,
        dominated: StrategyT,
    ) -> bool:
        pairs = self._payoff_pairs(game, player, dominant, dominated)
        return all(u >= v for u, v in pairs) and any(u > v for u, v in pairs)


# ── Solvers ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DominantStrategySolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        Mapping[PlayerT, set[StrategyT]],
    ]
):
    """Strategies that dominate every other strategy of the same player."""

    relation: DominanceRelation[PlayerT, StrategyT]

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, set[StrategyT]]:
        return {player: self._dominant(game, player) for player in game.players}

    def _dominant(
        self, game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT
    ) -> set[StrategyT]:
        options = game.strategies(player)
        return {
            s
            for s in options
            if all(self.relation.holds(game, player, s, t) for t in options if t != s)
        }


class PureNashSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        tuple[Profile[PlayerT, StrategyT], ...],
    ]
):
    """All pure-strategy Nash equilibria."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> tuple[Profile[PlayerT, StrategyT], ...]:
        return tuple(p for p in game.profiles() if self._is_equilibrium(game, p))

    @staticmethod
    def _is_equilibrium(
        game: StrategicFormGame[PlayerT, StrategyT],
        profile: Profile[PlayerT, StrategyT],
    ) -> bool:
        return all(
            profile[player]
            in game.best_responses(player, game.restrict(profile, player))
            for player in game.players
        )


class UnionBestResponseSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        Mapping[PlayerT, set[StrategyT]],
    ]
):
    """Every strategy that is a best response to some opponent profile."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, set[StrategyT]]:
        return {
            player: set(
                chain.from_iterable(
                    game.best_responses(player, opp)
                    for opp in game.opponent_profiles(player)
                )
            )
            for player in game.players
        }


class MaxMinSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        Mapping[PlayerT, MaxMinResult[StrategyT]],
    ]
):
    """Pure-strategy maxmin: the best payoff a player can guarantee."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, MaxMinResult[StrategyT]]:
        return {player: self._security_level(game, player) for player in game.players}

    @staticmethod
    def _security_level(
        game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT
    ) -> MaxMinResult[StrategyT]:
        per_opponent = [
            game.payoffs_against(player, opp) for opp in game.opponent_profiles(player)
        ]
        worst = {
            s: min(payoffs[s] for payoffs in per_opponent)
            for s in game.strategies(player)
        }
        best = max(worst.values())
        return MaxMinResult(
            value=best,
            strategies={s for s, v in worst.items() if v == best},
        )


class MinMaxSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        Mapping[PlayerT, MinMaxResult[PlayerT, StrategyT]],
    ]
):
    """Pure-strategy minmax: the lowest payoff opponents can force on a player."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, MinMaxResult[PlayerT, StrategyT]]:
        return {player: self._punishment_level(game, player) for player in game.players}

    @staticmethod
    def _punishment_level(
        game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT
    ) -> MinMaxResult[PlayerT, StrategyT]:
        scored = [
            (opp, max(game.payoffs_against(player, opp).values()))
            for opp in game.opponent_profiles(player)
        ]
        value = min(v for _, v in scored)
        return MinMaxResult(
            value=value,
            punishing_opponent_profiles=tuple(opp for opp, v in scored if v == value),
        )


# ── Composition ───────────────────────────────────────────────────────────────


@dataclass
class StrategicAnalyser[PlayerT: Hashable, StrategyT: Hashable]:
    """Runs the standard solver suite against one game."""

    game: StrategicFormGame[PlayerT, StrategyT]

    def run(self) -> StrategicAnalysis[PlayerT, StrategyT]:
        return StrategicAnalysis[PlayerT, StrategyT](
            strictly_dominant=DominantStrategySolver[PlayerT, StrategyT](
                StrictDominance[PlayerT, StrategyT]()
            ).run(self.game),
            weakly_dominant=DominantStrategySolver[PlayerT, StrategyT](
                WeakDominance[PlayerT, StrategyT]()
            ).run(self.game),
            union_best_responses=UnionBestResponseSolver[PlayerT, StrategyT]().run(
                self.game
            ),
            pure_nash=PureNashSolver[PlayerT, StrategyT]().run(self.game),
            maxmin=MaxMinSolver[PlayerT, StrategyT]().run(self.game),
            minmax=MinMaxSolver[PlayerT, StrategyT]().run(self.game),
        )


## ─────────────────────────────────────────────────────────────────────────────
