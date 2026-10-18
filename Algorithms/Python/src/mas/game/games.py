"""
Games
=======
"""
# src/mas/game/games.py

## ── Imports ──────────────────────────────────────────────────────────────────

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from itertools import product
from typing import Final, Literal, override

## ── Typings ───────────────────────────────────────────────────────────────────

DEFAULT_TOL: Final[float] = 1e-9

type Profile[PlayerT: Hashable, StrategyT: Hashable] = Mapping[PlayerT, StrategyT]
type MixedProfile[PlayerT: Hashable, StrategyT: Hashable] = Mapping[
    PlayerT, Distribution[StrategyT]
]
type _PayoffFn[PlayerT: Hashable, StrategyT: Hashable] = Callable[
    [PlayerT, Profile[PlayerT, StrategyT]], float
]
type _BayesPayoffFn[PlayerT: Hashable, TypeT: Hashable, ActionT: Hashable] = Callable[
    [PlayerT, Mapping[PlayerT, TypeT], Mapping[PlayerT, ActionT]], float
]
type Role = Literal["row", "col"]

## ── Distribution ─────────────────────────────────────────────────────────────


class Distribution[T: Hashable](Mapping[T, float]):
    """Immutable finite probability distribution. Zero-weight outcomes are dropped."""

    def __init__(self, weights: Mapping[T, float]) -> None:
        if any(w < 0 for w in weights.values()):
            raise ValueError("Probabilities must be non-negative.")
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Probabilities must sum to one.")
        self._weights: dict[T, float] = {t: w for t, w in weights.items() if w > 0}

    @classmethod
    def pure(cls, outcome: T) -> Distribution[T]:
        """Point mass on a single outcome."""
        return cls({outcome: 1.0})

    @classmethod
    def normalized(
        cls, weights: Mapping[T, float], tol: float = DEFAULT_TOL
    ) -> Distribution[T]:
        """Clip numerical noise, drop negligible weights, and rescale to sum to one."""
        kept = {t: w for t, w in weights.items() if w > tol}
        total = sum(kept.values())
        if total <= 0:
            raise ValueError("No positive weight to normalise.")
        return cls({t: w / total for t, w in kept.items()})

    @staticmethod
    def independent[U: Hashable](
        marginals: Sequence[Distribution[U]],
    ) -> Distribution[tuple[U, ...]]:
        """Joint distribution of independent marginals, ordered as `marginals`."""
        return Distribution(
            {
                combo: math.prod(m[u] for m, u in zip(marginals, combo, strict=True))
                for combo in product(*marginals)
            }
        )

    @override
    def __getitem__(self, outcome: T) -> float:
        return self._weights[outcome]

    @override
    def __iter__(self) -> Iterator[T]:
        return iter(self._weights)

    @override
    def __len__(self) -> int:
        return len(self._weights)


## ── Game ─────────────────────────────────────────────────────────────────────


class Game[PlayerT: Hashable](ABC):
    """Common interface for a multi-agent game."""

    @property
    @abstractmethod
    def players(self) -> Sequence[PlayerT]:
        """Players, in a fixed order."""

    @property
    def num_players(self) -> int:
        """Number of players."""
        return len(self.players)


class StrategicFormGame[PlayerT: Hashable, StrategyT: Hashable](Game[PlayerT], ABC):
    """Finite strategic-form game."""

    @abstractmethod
    def strategies(self, player: PlayerT) -> Sequence[StrategyT]:
        """Pure strategies available to a player."""

    @abstractmethod
    def payoff(self, player: PlayerT, profile: Profile[PlayerT, StrategyT]) -> float:
        """Payoff to a player under a complete pure profile."""

    # ── Pure profiles ─────────────────────────────────────────────────────────

    def profiles(self) -> Iterator[Profile[PlayerT, StrategyT]]:
        """Every complete pure profile."""
        return self._enumerate(self.players)

    def opponent_profiles(
        self, player: PlayerT
    ) -> Iterator[Profile[PlayerT, StrategyT]]:
        """Every pure profile s_{-i} of the opponents of `player`."""
        return self._enumerate(self._opponents(player))

    # ── Mixed profiles ────────────────────────────────────────────────────────

    def lift(
        self, profile: Profile[PlayerT, StrategyT]
    ) -> MixedProfile[PlayerT, StrategyT]:
        """Embed a pure profile as a mixed profile of point masses."""
        return {p: Distribution[StrategyT].pure(s) for p, s in profile.items()}

    def payoffs_against(
        self, player: PlayerT, opponents: MixedProfile[PlayerT, StrategyT]
    ) -> dict[StrategyT, float]:
        """Expected payoff u_i(s_i, sigma_{-i}) for each pure strategy s_i."""
        totals = dict.fromkeys(self.strategies(player), 0.0)
        for pure_opp, weight in self._support_product(
            self._opponents(player), opponents
        ):
            for s in totals:
                totals[s] += weight * self.payoff(
                    player, self.extend(pure_opp, player, s)
                )
        return totals

    def best_responses(
        self,
        player: PlayerT,
        opponents: MixedProfile[PlayerT, StrategyT],
        tol: float = DEFAULT_TOL,
    ) -> set[StrategyT]:
        """Pure strategies within `tol` of the maximal expected payoff."""
        payoffs = self.payoffs_against(player, opponents)
        best = max(payoffs.values())
        return {s for s, u in payoffs.items() if u >= best - tol}

    def is_equilibrium(
        self, profile: MixedProfile[PlayerT, StrategyT], tol: float = DEFAULT_TOL
    ) -> bool:
        """True if every pure strategy in each player's support is a best response."""
        for player in self.players:
            payoffs = self.payoffs_against(player, self.restrict(profile, player))
            best = max(payoffs.values())
            if any(payoffs[s] < best - tol for s in profile[player]):
                return False
        return True

    # ── Profile manipulation ──────────────────────────────────────────────────

    @staticmethod
    def extend(
        opponents: Profile[PlayerT, StrategyT], player: PlayerT, strategy: StrategyT
    ) -> Profile[PlayerT, StrategyT]:
        """Combine s_i and s_{-i} into a complete pure profile."""
        return {**opponents, player: strategy}

    @staticmethod
    def restrict[V](profile: Mapping[PlayerT, V], player: PlayerT) -> dict[PlayerT, V]:
        """Project a complete profile onto s_{-i}."""
        return {p: v for p, v in profile.items() if p != player}

    # ── Internal ──────────────────────────────────────────────────────────────

    def _opponents(self, player: PlayerT) -> tuple[PlayerT, ...]:
        return tuple(p for p in self.players if p != player)

    def _enumerate(
        self, players: Sequence[PlayerT]
    ) -> Iterator[Profile[PlayerT, StrategyT]]:
        for combo in product(*(self.strategies(p) for p in players)):
            yield dict(zip(players, combo, strict=True))

    @staticmethod
    def _support_product(
        players: Sequence[PlayerT], profile: MixedProfile[PlayerT, StrategyT]
    ) -> Iterator[tuple[Profile[PlayerT, StrategyT], float]]:
        """Pure profiles over `players` in the support, with joint probability."""
        for combo in product(*(profile[p].items() for p in players)):
            pure = {p: s for p, (s, _) in zip(players, combo, strict=True)}
            yield pure, math.prod(w for _, w in combo)


class FunctionalGame[PlayerT: Hashable, StrategyT: Hashable](
    StrategicFormGame[PlayerT, StrategyT]
):
    """Strategic-form game defined by a strategy map and a payoff function."""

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


class RestrictedGame[PlayerT: Hashable, StrategyT: Hashable](
    StrategicFormGame[PlayerT, StrategyT]
):
    """A view of `base` with some strategies removed. Payoffs are inherited."""

    def __init__(
        self,
        base: StrategicFormGame[PlayerT, StrategyT],
        allowed: Mapping[PlayerT, Sequence[StrategyT]],
    ) -> None:
        for p in base.players:
            if not set(allowed[p]) <= set(base.strategies(p)):
                raise ValueError(f"Allowed strategies for {p!r} must be a subset.")
        self._base: StrategicFormGame[PlayerT, StrategyT] = base
        self._allowed: dict[PlayerT, tuple[StrategyT, ...]] = {
            p: tuple(allowed[p]) for p in base.players
        }

    @property
    @override
    def players(self) -> Sequence[PlayerT]:
        return self._base.players

    @override
    def strategies(self, player: PlayerT) -> tuple[StrategyT, ...]:
        return self._allowed[player]

    @override
    def payoff(self, player: PlayerT, profile: Profile[PlayerT, StrategyT]) -> float:
        return self._base.payoff(player, profile)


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


## ── Bayesian ─────────────────────────────────────────────────────────────────


class BayesianGame[PlayerT: Hashable, TypeT: Hashable, ActionT: Hashable](
    Game[PlayerT]
):
    """Finite Bayesian game with a common prior over type profiles.

    Type profiles in `prior` are tuples ordered as the keys of `types`.
    A plan maps each of a player's types to an action (an ex-ante pure strategy).
    """

    def __init__(
        self,
        types: Mapping[PlayerT, Sequence[TypeT]],
        actions: Mapping[PlayerT, Sequence[ActionT]],
        prior: Distribution[tuple[TypeT, ...]],
        payoff_fn: _BayesPayoffFn[PlayerT, TypeT, ActionT],
    ) -> None:
        if types.keys() != actions.keys():
            raise ValueError("`types` and `actions` must cover the same players.")
        self._players: tuple[PlayerT, ...] = tuple(types)
        self._types: dict[PlayerT, tuple[TypeT, ...]] = {
            p: tuple(types[p]) for p in self._players
        }
        self._actions: dict[PlayerT, tuple[ActionT, ...]] = {
            p: tuple(actions[p]) for p in self._players
        }
        self._type_index: dict[PlayerT, dict[TypeT, int]] = {
            p: {t: k for k, t in enumerate(self._types[p])} for p in self._players
        }
        self._prior: Distribution[tuple[TypeT, ...]] = prior
        self._payoff_fn: _BayesPayoffFn[PlayerT, TypeT, ActionT] = payoff_fn

    @property
    @override
    def players(self) -> tuple[PlayerT, ...]:
        return self._players

    @property
    def prior(self) -> Distribution[tuple[TypeT, ...]]:
        """Common prior over type profiles."""
        return self._prior

    def types(self, player: PlayerT) -> tuple[TypeT, ...]:
        """Types of a player."""
        return self._types[player]

    def actions(self, player: PlayerT) -> tuple[ActionT, ...]:
        """Actions available to a player."""
        return self._actions[player]

    def payoff(
        self,
        player: PlayerT,
        types: Mapping[PlayerT, TypeT],
        actions: Mapping[PlayerT, ActionT],
    ) -> float:
        """Ex-post payoff u_i(theta, a)."""
        return self._payoff_fn(player, types, actions)

    def to_normal_form(self) -> FunctionalGame[PlayerT, tuple[ActionT, ...]]:
        """Ex-ante normal form: strategies are plans, payoffs are prior-weighted."""
        plans = {
            p: list(product(self._actions[p], repeat=len(self._types[p])))
            for p in self._players
        }
        return FunctionalGame(strategies=plans, payoff_fn=self._ex_ante_payoff)

    def _ex_ante_payoff(
        self, player: PlayerT, plans: Profile[PlayerT, tuple[ActionT, ...]]
    ) -> float:
        total = 0.0
        for type_tuple, prob in self._prior.items():
            types = dict(zip(self._players, type_tuple, strict=True))
            actions = {
                q: plans[q][self._type_index[q][types[q]]] for q in self._players
            }
            total += prob * self.payoff(player, types, actions)
        return total


## ─────────────────────────────────────────────────────────────────────────────
