"""
Algorithms
=======
"""
# src/mas/game/algorithms.py

# pyright: reportAny = false
# pyright: reportExplicitAny = false

## ── Imports ──────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, combinations
from typing import Any, override

import numpy as np
from numpy.typing import NDArray
from rich.console import Console, ConsoleOptions, RenderResult
from rich.table import Table
from rich.text import Text
from scipy.optimize import OptimizeResult, linprog

from mas.game.games import (
    DEFAULT_TOL,
    BayesianGame,
    Distribution,
    Game,
    MixedProfile,
    Profile,
    RestrictedGame,
    StrategicFormGame,
)

type FloatArray = NDArray[np.float64]

## ── Formatting ───────────────────────────────────────────────────────────────


def _fmt_outcome(outcome: Any) -> str:
    """Display a strategy or outcome; tuples (plans, punishments) show as (a, b)."""
    if isinstance(outcome, tuple):
        return "(" + ", ".join(str(x) for x in outcome) + ")"  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
    return str(outcome)


def _fmt_set(items: Iterable[Any], render: Callable[[Any], str] = _fmt_outcome) -> str:
    """Set display, sorted for stable output. The empty set renders as ∅."""
    parts = sorted(render(x) for x in items)
    return "{" + ", ".join(parts) + "}" if parts else "∅"


def _fmt_dist(dist: Mapping[Any, float]) -> str:
    """A pure distribution shows as its outcome; a mixed one as weighted outcomes."""
    if len(dist) == 1:
        return _fmt_outcome(next(iter(dist)))
    body = ", ".join(f"{_fmt_outcome(t)}: {w:.3g}" for t, w in dist.items())
    return "{" + body + "}"


def _fmt_profile(profile: Mapping[Any, Any]) -> str:
    """A pure profile as a tuple of strategies, in player order."""
    return "(" + ", ".join(_fmt_outcome(s) for s in profile.values()) + ")"


def _fmt_mixed(profile: Mapping[Any, Distribution[Any]]) -> str:
    """A mixed profile, one player per segment."""
    return " · ".join(f"{p}: {_fmt_dist(d)}" for p, d in profile.items())


## ── Results ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MaxMinResult[StrategyT: Hashable]:
    """Pure maxmin value and the best pure strategies."""

    value: float
    strategies: set[StrategyT]

    def summary(self) -> str:
        return f"v = {self.value:g} | {_fmt_set(self.strategies)}"

    @override
    def __repr__(self) -> str:
        strategies = _fmt_set(self.strategies, repr)
        return f"MaxMinResult(value={self.value:g}, strategies={strategies})"


@dataclass(frozen=True, slots=True)
class MinMaxResult[PlayerT: Hashable, StrategyT: Hashable]:
    """Pure minmax value and the opponent profiles that achieve it."""

    value: float
    punishing_opponent_profiles: tuple[Profile[PlayerT, StrategyT], ...]

    def summary(self) -> str:
        punishers = "; ".join(_fmt_profile(p) for p in self.punishing_opponent_profiles)
        return f"v = {self.value:g} | {punishers}"

    @override
    def __repr__(self) -> str:
        count = len(self.punishing_opponent_profiles)
        return f"MinMaxResult(value={self.value:g}, punishing_profiles={count})"


@dataclass(frozen=True, slots=True)
class MixedMaxMinResult[StrategyT: Hashable]:
    """Mixed maxmin value and one optimal mixed strategy."""

    value: float
    strategy: Distribution[StrategyT]

    def summary(self) -> str:
        return f"v = {self.value:g} | {_fmt_dist(self.strategy)}"

    @override
    def __repr__(self) -> str:
        return f"MixedMaxMinResult(value={self.value:g}, strategy={self.strategy!r})"


@dataclass(frozen=True, slots=True)
class MixedMinMaxResult[StrategyT: Hashable]:
    """Mixed minmax value and the joint punishment over opponents' pure profiles.

    Punishment keys are tuples of opponent strategies, ordered as the other players.
    """

    value: float
    punishment: Distribution[tuple[StrategyT, ...]]

    def summary(self) -> str:
        return f"v = {self.value:g} | {_fmt_dist(self.punishment)}"

    @override
    def __repr__(self) -> str:
        return (
            f"MixedMinMaxResult(value={self.value:g}, punishment={self.punishment!r})"
        )


@dataclass(frozen=True, slots=True)
class StrategicAnalysis[PlayerT: Hashable, StrategyT: Hashable]:
    """Full analysis of a strategic-form game."""

    strictly_dominant: Mapping[PlayerT, set[StrategyT]]
    weakly_dominant: Mapping[PlayerT, set[StrategyT]]
    union_best_responses: Mapping[PlayerT, set[StrategyT]]
    pure_nash: tuple[Profile[PlayerT, StrategyT], ...]
    mixed_nash: tuple[MixedProfile[PlayerT, StrategyT], ...] | None  # two players only
    maxmin: Mapping[PlayerT, MaxMinResult[StrategyT]]
    minmax: Mapping[PlayerT, MinMaxResult[PlayerT, StrategyT]]
    mixed_maxmin: Mapping[PlayerT, MixedMaxMinResult[StrategyT]]
    mixed_minmax: Mapping[PlayerT, MixedMinMaxResult[StrategyT]]

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """Render the analysis as one table: per-player rows stack players, shared rows appear once."""
        players = tuple(self.strictly_dominant)
        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("Property", style="cyan", justify="right", ratio=1)
        table.add_column("Result", ratio=4)

        def per_player(label: str, cell: Callable[[PlayerT], str]) -> None:
            value = Text()
            for i, p in enumerate(players):
                if i:
                    _ = value.append("\n")
                _ = value.append(f"{p}: ", style="green bold")
                _ = value.append(cell(p))
            table.add_row(label, value)

        def shared(label: str, text: str) -> None:
            table.add_row(label, Text(text))

        per_player("Strictly dominant", lambda p: _fmt_set(self.strictly_dominant[p]))
        per_player("Weakly dominant", lambda p: _fmt_set(self.weakly_dominant[p]))
        per_player(
            "Union of best responses",
            lambda p: _fmt_set(self.union_best_responses[p]),
        )
        shared(
            "Pure Nash",
            "; ".join(_fmt_profile(eq) for eq in self.pure_nash) or "None",
        )
        shared(
            "Mixed Nash",
            "n/a (two players only)"
            if self.mixed_nash is None
            else "\n".join(_fmt_mixed(eq) for eq in self.mixed_nash) or "None",
        )
        per_player("Maxmin", lambda p: self.maxmin[p].summary())
        per_player("Minmax", lambda p: self.minmax[p].summary())
        per_player("Mixed maxmin", lambda p: self.mixed_maxmin[p].summary())
        per_player("Mixed minmax", lambda p: self.mixed_minmax[p].summary())

        yield table


## ── Algorithm contract ───────────────────────────────────────────────────────


class GameAlgorithm[GameT: Game[Any], ResultT](ABC):
    """An algorithm that computes a result from a game."""

    @abstractmethod
    def run(self, game: GameT, /) -> ResultT:
        """Compute a result for the supplied game."""

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


## ── Dominance relations ──────────────────────────────────────────────────────


class DominanceRelation[PlayerT: Hashable, StrategyT: Hashable](ABC):
    """Decides whether one pure strategy dominates another for a player."""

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
    """Strictly better against every opponent profile."""

    @override
    def holds(
        self,
        game: StrategicFormGame[PlayerT, StrategyT],
        player: PlayerT,
        dominant: StrategyT,
        dominated: StrategyT,
    ) -> bool:
        return all(
            u > v for u, v in self._payoff_pairs(game, player, dominant, dominated)
        )


class WeakDominance[PlayerT: Hashable, StrategyT: Hashable](
    DominanceRelation[PlayerT, StrategyT]
):
    """At least as good everywhere and strictly better somewhere."""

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


## ── Pure solvers ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DominantStrategySolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT], Mapping[PlayerT, set[StrategyT]]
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
        return tuple(p for p in game.profiles() if game.is_equilibrium(game.lift(p)))


class UnionBestResponseSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT], Mapping[PlayerT, set[StrategyT]]
    ]
):
    """Every pure strategy that is a best response to some opponent profile."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, set[StrategyT]]:
        return {
            player: set(
                chain.from_iterable(
                    game.best_responses(player, game.lift(opp))
                    for opp in game.opponent_profiles(player)
                )
            )
            for player in game.players
        }


class MaxMinSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT], Mapping[PlayerT, MaxMinResult[StrategyT]]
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
            game.payoffs_against(player, game.lift(opp))
            for opp in game.opponent_profiles(player)
        ]
        worst = {
            s: min(payoffs[s] for payoffs in per_opponent)
            for s in game.strategies(player)
        }
        best = max(worst.values())
        return MaxMinResult(
            value=best,
            strategies={s for s, v in worst.items() if v >= best - DEFAULT_TOL},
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
            (opp, max(game.payoffs_against(player, game.lift(opp)).values()))
            for opp in game.opponent_profiles(player)
        ]
        value = min(v for _, v in scored)
        return MinMaxResult(
            value=value,
            punishing_opponent_profiles=tuple(
                opp for opp, v in scored if v <= value + DEFAULT_TOL
            ),
        )


## ── Mixed solvers ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SupportEnumerationSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        tuple[MixedProfile[PlayerT, StrategyT], ...],
    ]
):
    """Mixed Nash equilibria of a two-player game by support enumeration.

    Tries every pair of equal-size supports and solves the indifference systems.
    Finds all equilibria of nondegenerate games. Pure equilibria are included.
    """

    tol: float = DEFAULT_TOL

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> tuple[MixedProfile[PlayerT, StrategyT], ...]:
        if game.num_players != 2:
            raise ValueError("Support enumeration requires exactly two players.")
        p, q = game.players
        rows, cols = game.strategies(p), game.strategies(q)
        u_p, u_q = self._payoff_matrices(game, p, q)

        equilibria: list[MixedProfile[PlayerT, StrategyT]] = []
        for k in range(1, min(len(rows), len(cols)) + 1):
            for R in combinations(range(len(rows)), k):
                for C in combinations(range(len(cols)), k):
                    x = self._indifference_mix(u_q.T, C, R)  # p makes q indifferent
                    y = self._indifference_mix(u_p, R, C)  # q makes p indifferent
                    if x is not None and y is not None:
                        equilibria.append(
                            {
                                p: Distribution[StrategyT].normalized(
                                    dict(zip(rows, x))
                                ),
                                q: Distribution[StrategyT].normalized(
                                    dict(zip(cols, y))
                                ),
                            }
                        )
        return tuple(equilibria)

    @staticmethod
    def _payoff_matrices(
        game: StrategicFormGame[PlayerT, StrategyT], p: PlayerT, q: PlayerT
    ) -> tuple[FloatArray, FloatArray]:
        """Payoff matrices of p (rows) and q (columns)."""
        rows, cols = game.strategies(p), game.strategies(q)
        u_p = np.array(
            [[game.payoff(p, {p: r, q: c}) for c in cols] for r in rows],
            dtype=np.float64,
        )
        u_q = np.array(
            [[game.payoff(q, {p: r, q: c}) for c in cols] for r in rows],
            dtype=np.float64,
        )
        return u_p, u_q

    def _indifference_mix(
        self, payoffs: FloatArray, own: tuple[int, ...], opp: tuple[int, ...]
    ) -> FloatArray | None:
        """Mix over `opp` making every row in `own` equally good, or None if infeasible."""
        k = len(opp)
        block = payoffs[np.ix_(own, opp)]
        lhs = np.zeros((k + 1, k + 1))
        lhs[:k, :k] = block
        lhs[:k, k] = -1.0
        lhs[k, :k] = 1.0
        rhs = np.zeros(k + 1)
        rhs[k] = 1.0
        try:
            solution = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return None

        z, v = solution[:k], solution[k]
        if np.any(z < -self.tol):
            return None
        off = [r for r in range(payoffs.shape[0]) if r not in own]
        if off and np.any(payoffs[np.ix_(off, opp)] @ z > v + self.tol):
            return None

        mix = np.zeros(payoffs.shape[1])
        mix[list(opp)] = np.clip(z, 0.0, None)
        return mix


class _LinearProgramSolver[PlayerT: Hashable, StrategyT: Hashable, ResultT](
    GameAlgorithm[StrategicFormGame[PlayerT, StrategyT], ResultT], ABC
):
    """Shared LP plumbing. Variables are a probability vector followed by one free value."""

    @staticmethod
    def _linprog(
        c: FloatArray,
        A_ub: FloatArray,
        b_ub: FloatArray,
        A_eq: FloatArray,
        b_eq: FloatArray,
        bounds: list[tuple[float | None, float | None]],
    ) -> OptimizeResult:
        result = linprog(
            c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        if not result.success:
            raise RuntimeError(f"Linear program failed: {result.message}")
        return result

    @staticmethod
    def _simplex(size: int) -> tuple[FloatArray, FloatArray]:
        """Equality constraint: the first `size` variables sum to one."""
        row = np.zeros((1, size + 1))
        row[0, :size] = 1.0
        return row, np.ones(1)

    @staticmethod
    def _bounds(size: int) -> list[tuple[float | None, float | None]]:
        """Non-negative probabilities followed by a free value."""
        return list([(0.0, None)] * size + [(None, None)])


class MixedMaxMinSolver[PlayerT: Hashable, StrategyT: Hashable](
    _LinearProgramSolver[
        PlayerT, StrategyT, Mapping[PlayerT, MixedMaxMinResult[StrategyT]]
    ]
):
    """Mixed maxmin by LP.

    Opponents may play any joint pure profile (worst case, correlated).
    For two players this equals the standard maxmin.
    """

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, MixedMaxMinResult[StrategyT]]:
        return {player: self._solve(game, player) for player in game.players}

    def _solve(
        self, game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT
    ) -> MixedMaxMinResult[StrategyT]:
        own = game.strategies(player)
        n = len(own)
        opponents = list(game.opponent_profiles(player))

        # Variables: x (own mix) and v. Maximise v, i.e. minimise -v.
        c = np.zeros(n + 1)
        c[-1] = -1.0
        # v <= sum_s x_s u_i(s, t) for every opponent profile t
        A_ub = np.zeros((len(opponents), n + 1))
        for row, opp in enumerate(opponents):
            A_ub[row, :n] = [
                -game.payoff(player, game.extend(opp, player, s)) for s in own
            ]
            A_ub[row, n] = 1.0
        A_eq, b_eq = self._simplex(n)

        result = self._linprog(
            c, A_ub, np.zeros(len(opponents)), A_eq, b_eq, self._bounds(n)
        )
        return MixedMaxMinResult(
            value=float(-result.fun),
            strategy=Distribution[StrategyT].normalized(dict(zip(own, result.x[:n]))),
        )


class MixedMinMaxSolver[PlayerT: Hashable, StrategyT: Hashable](
    _LinearProgramSolver[
        PlayerT, StrategyT, Mapping[PlayerT, MixedMinMaxResult[StrategyT]]
    ]
):
    """Mixed minmax by LP.

    Opponents punish with a joint distribution over pure profiles (correlated).
    A player's best response to any mix is pure, so only own pure strategies
    constrain the LP. For two players this equals the standard minmax.
    """

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> Mapping[PlayerT, MixedMinMaxResult[StrategyT]]:
        return {player: self._solve(game, player) for player in game.players}

    def _solve(
        self, game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT
    ) -> MixedMinMaxResult[StrategyT]:
        own = game.strategies(player)
        others = [q for q in game.players if q != player]
        opponents = list(game.opponent_profiles(player))
        m = len(opponents)

        # Variables: pi (joint punishment) and v. Minimise v.
        c = np.zeros(m + 1)
        c[-1] = 1.0
        # sum_t pi_t u_i(s, t) <= v for every own pure strategy s
        A_ub = np.zeros((len(own), m + 1))
        for row, s in enumerate(own):
            A_ub[row, :m] = [
                game.payoff(player, game.extend(opp, player, s)) for opp in opponents
            ]
            A_ub[row, m] = -1.0
        A_eq, b_eq = self._simplex(m)

        result = self._linprog(c, A_ub, np.zeros(len(own)), A_eq, b_eq, self._bounds(m))
        punishment = Distribution[tuple[StrategyT, ...]].normalized(
            {
                tuple(opp[q] for q in others): float(w)
                for opp, w in zip(opponents, result.x[:m], strict=True)
            }
        )
        return MixedMinMaxResult(value=float(result.fun), punishment=punishment)


## ── Refinement solvers ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class IteratedDominanceSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        StrategicFormGame[PlayerT, StrategyT],
    ]
):
    """Iteratively remove strategies dominated by a pure strategy.

    Returns the reduced game, so other solvers can run on it.
    """

    relation: DominanceRelation[PlayerT, StrategyT]

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> StrategicFormGame[PlayerT, StrategyT]:
        allowed: dict[PlayerT, Sequence[StrategyT]] = {
            p: tuple(game.strategies(p)) for p in game.players
        }
        while True:
            current = RestrictedGame(game, allowed)
            survivors: dict[PlayerT, Sequence[StrategyT]] = {
                p: tuple(s for s in allowed[p] if not self._is_dominated(current, p, s))
                for p in game.players
            }
            if survivors == allowed:
                return current
            allowed = survivors

    def _is_dominated(
        self, game: StrategicFormGame[PlayerT, StrategyT], player: PlayerT, s: StrategyT
    ) -> bool:
        return any(
            self.relation.holds(game, player, t, s)
            for t in game.strategies(player)
            if t != s
        )


class ParetoEfficientSolver[PlayerT: Hashable, StrategyT: Hashable](
    GameAlgorithm[
        StrategicFormGame[PlayerT, StrategyT],
        tuple[Profile[PlayerT, StrategyT], ...],
    ]
):
    """Pure profiles not Pareto-dominated by any other pure profile."""

    @override
    def run(
        self, game: StrategicFormGame[PlayerT, StrategyT], /
    ) -> tuple[Profile[PlayerT, StrategyT], ...]:
        profiles = list(game.profiles())
        vectors = [
            tuple(game.payoff(p, prof) for p in game.players) for prof in profiles
        ]
        return tuple(
            prof
            for i, prof in enumerate(profiles)
            if not any(
                self._pareto_dominates(vectors[j], vectors[i])
                for j in range(len(profiles))
                if j != i
            )
        )

    @staticmethod
    def _pareto_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
        pairs = list(zip(a, b, strict=True))
        return all(x >= y for x, y in pairs) and any(x > y for x, y in pairs)


## ── Bayesian ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BayesianSolver[PlayerT: Hashable, TypeT: Hashable, ActionT: Hashable, ResultT](
    GameAlgorithm[BayesianGame[PlayerT, TypeT, ActionT], ResultT]
):
    """Solve a Bayesian game by reducing it to its ex-ante normal form.

    Any strategic-form solver works as `inner`, for example
    `BayesianSolver(PureNashSolver())` for Bayes-Nash equilibria.
    """

    inner: GameAlgorithm[StrategicFormGame[PlayerT, tuple[ActionT, ...]], ResultT]

    @override
    def run(self, game: BayesianGame[PlayerT, TypeT, ActionT], /) -> ResultT:
        return self.inner.run(game.to_normal_form())


## ── Composition ──────────────────────────────────────────────────────────────


@dataclass
class StrategicAnalyser[PlayerT: Hashable, StrategyT: Hashable]:
    """Runs the standard solver suite against one strategic-form game."""

    game: StrategicFormGame[PlayerT, StrategyT]

    def run(self) -> StrategicAnalysis[PlayerT, StrategyT]:
        return StrategicAnalysis(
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
            mixed_nash=SupportEnumerationSolver[PlayerT, StrategyT]().run(self.game)
            if self.game.num_players == 2
            else None,
            maxmin=MaxMinSolver[PlayerT, StrategyT]().run(self.game),
            minmax=MinMaxSolver[PlayerT, StrategyT]().run(self.game),
            mixed_maxmin=MixedMaxMinSolver[PlayerT, StrategyT]().run(self.game),
            mixed_minmax=MixedMinMaxSolver[PlayerT, StrategyT]().run(self.game),
        )


## ─────────────────────────────────────────────────────────────────────────────
