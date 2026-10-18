"""
Question-5
=======
"""

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final, TypedDict

import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# ── Typings ───────────────────────────────────────────────────────────────────

npDType = np.float64
type FloatArray = NDArray[npDType]

type PlayerIndex = int
type StrategyIndex = int

type StrategyProfile = tuple[StrategyIndex, ...]
type OpponentProfile = tuple[StrategyIndex, ...]

type StrategyIndices = list[StrategyIndex]
type StrategyIndexSet = set[StrategyIndex]


class MaxMinResult(TypedDict):
    value: float
    strategies: StrategyIndices


class MinMaxResult(TypedDict):
    value: float
    profiles_against_player: list[OpponentProfile]


# ── Utils ─────────────────────────────────────────────────────────────────────

console: Final[Console] = Console()

SEED: Final[int] = 2026
random.seed(SEED)
np.random.seed(SEED)

## ── Core ─────────────────────────────────────────────────────────────────────


class NormalFormGame:
    """N-player finite strategic form game."""

    def __init__(self, payoffs: FloatArray) -> None:
        """
        payoffs: A NumPy array of shape (N, |S_1|, |S_2|, ..., |S_N|)
        where N is the number of players, and |S_i| is the number of strategies for player i.
        """
        self.payoffs: FloatArray = payoffs
        self.num_players: int = self.payoffs.shape[0]
        self.strategy_counts: tuple[int, ...] = self.payoffs.shape[1:]

    def get_opponent_profiles(
        self, player_index: PlayerIndex
    ) -> Iterator[OpponentProfile]:
        """Generates all possible strategy profiles s_{-i} for the opponents of a given player."""
        ranges = [
            range(count)
            for i, count in enumerate(self.strategy_counts)
            if i != player_index
        ]
        return product(*ranges)

    def build_full_profile(
        self,
        player_index: PlayerIndex,
        strategy: StrategyIndex,
        opponent_profile: OpponentProfile,
    ) -> StrategyProfile:
        """Reconstructs the full strategy profile s from s_i and s_{-i}."""
        profile = list(opponent_profile)
        profile.insert(player_index, strategy)
        return tuple(profile)

    def get_payoff(
        self,
        player_index: PlayerIndex,
        strategy: StrategyIndex,
        opponent_profile: OpponentProfile,
    ) -> float:
        """Retrieves u_i(s_i, s_{-i})."""
        full_profile = self.build_full_profile(player_index, strategy, opponent_profile)
        return float(self.payoffs[(player_index,) + full_profile])  # pyright: ignore[reportAny]


@dataclass
class GameAnalyser:
    """Analysis engine for NormalFormGame instances."""

    game: NormalFormGame

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _strictly_dominates(
        self, player_index: PlayerIndex, s_main: StrategyIndex, s_alt: StrategyIndex
    ) -> bool:
        """Checks if s_main strictly dominates s_alt for player p."""
        for opponent_profile in self.game.get_opponent_profiles(player_index):
            if self.game.get_payoff(
                player_index, s_main, opponent_profile
            ) <= self.game.get_payoff(player_index, s_alt, opponent_profile):
                return False
        return True

    def _weakly_dominates(
        self, player_index: PlayerIndex, s_main: StrategyIndex, s_alt: StrategyIndex
    ) -> bool:
        """Checks if s_main weakly dominates s_alt for player p."""
        strictly_better_once = False
        for opponent_profile in self.game.get_opponent_profiles(player_index):
            u_main = self.game.get_payoff(player_index, s_main, opponent_profile)
            u_alt = self.game.get_payoff(player_index, s_alt, opponent_profile)
            if u_main < u_alt:
                return False
            if u_main > u_alt:
                strictly_better_once = True
        return strictly_better_once

    # ── Core ──────────────────────────────────────────────────────────────────
    def get_strongly_dominant_strategies(self) -> dict[PlayerIndex, StrategyIndices]:
        dominant: dict[PlayerIndex, StrategyIndices] = {
            player_index: [] for player_index in range(self.game.num_players)
        }
        for player_index in range(self.game.num_players):
            for s_i in range(self.game.strategy_counts[player_index]):
                if all(
                    self._strictly_dominates(player_index, s_i, s_j)
                    for s_j in range(self.game.strategy_counts[player_index])
                    if s_i != s_j
                ):
                    dominant[player_index].append(s_i)
        return dominant

    def get_weakly_dominant_strategies(self) -> dict[PlayerIndex, StrategyIndices]:
        dominant: dict[PlayerIndex, StrategyIndices] = {
            player_index: [] for player_index in range(self.game.num_players)
        }
        for player_index in range(self.game.num_players):
            for s_i in range(self.game.strategy_counts[player_index]):
                if all(
                    self._weakly_dominates(player_index, s_i, s_j)
                    for s_j in range(self.game.strategy_counts[player_index])
                    if s_i != s_j
                ):
                    dominant[player_index].append(s_i)
        return dominant

    def get_union_of_best_responses(self) -> dict[PlayerIndex, StrategyIndexSet]:
        union_br: dict[PlayerIndex, StrategyIndexSet] = {
            player_index: set() for player_index in range(self.game.num_players)
        }
        for player_index in range(self.game.num_players):
            for opponent_profile in self.game.get_opponent_profiles(player_index):
                payoffs = [
                    self.game.get_payoff(player_index, s_i, opponent_profile)
                    for s_i in range(self.game.strategy_counts[player_index])
                ]
                max_u = max(payoffs)
                # Add all strategies that yield the max payoff
                for s_i, u in enumerate(payoffs):
                    if u == max_u:
                        union_br[player_index].add(s_i)
        return union_br

    def get_psnes(self) -> list[StrategyProfile]:
        psnes: list[StrategyProfile] = []
        all_profiles = product(*[range(c) for c in self.game.strategy_counts])
        is_equilibrium: bool
        for profile in all_profiles:
            is_equilibrium = True
            for player_index in range(self.game.num_players):
                s_i = profile[player_index]
                # Extract opponent profile by excluding player p's strategy
                opponent_profile = profile[:player_index] + profile[player_index + 1 :]

                # Check if s_i is a best response
                current_payoff = self.game.get_payoff(
                    player_index, s_i, opponent_profile
                )
                max_possible = max(
                    self.game.get_payoff(player_index, alt_s, opponent_profile)
                    for alt_s in range(self.game.strategy_counts[player_index])
                )
                if current_payoff < max_possible:
                    is_equilibrium = False
                    break
            if is_equilibrium:
                psnes.append(profile)
        return psnes

    def get_maxmin_values_and_strategies(
        self,
    ) -> dict[PlayerIndex, MaxMinResult]:
        results: dict[PlayerIndex, MaxMinResult] = {}
        for player_index in range(self.game.num_players):
            safety_levels: list[float] = []
            for s_i in range(self.game.strategy_counts[player_index]):
                worst_case = min(
                    self.game.get_payoff(player_index, s_i, opponent_profile)
                    for opponent_profile in self.game.get_opponent_profiles(
                        player_index
                    )
                )
                safety_levels.append(worst_case)

            maxmin_val = max(safety_levels)
            maxmin_strategies = [
                s_i for s_i, val in enumerate(safety_levels) if val == maxmin_val
            ]
            results[player_index] = {
                "value": maxmin_val,
                "strategies": maxmin_strategies,
            }
        return results

    def get_minmax_values_and_profiles(
        self,
    ) -> dict[PlayerIndex, MinMaxResult]:
        results: dict[PlayerIndex, MinMaxResult] = {}
        for player_index in range(self.game.num_players):
            best_responses_to_punishments: list[float] = []
            opponent_profiles_list = list(self.game.get_opponent_profiles(player_index))

            for opponent_profile in opponent_profiles_list:
                br_payoff = max(
                    self.game.get_payoff(player_index, s_i, opponent_profile)
                    for s_i in range(self.game.strategy_counts[player_index])
                )
                best_responses_to_punishments.append(br_payoff)

            minmax_val = min(best_responses_to_punishments)
            punishing_profiles = [
                opponent_profiles_list[index]
                for index, val in enumerate(best_responses_to_punishments)
                if val == minmax_val
            ]

            results[player_index] = {
                "value": minmax_val,
                "profiles_against_player": punishing_profiles,
            }
        return results


# ── Helpers ───────────────────────────────────────────────────────────────────


def display_game_analysis(
    game_name: str,
    p1_payoffs: Sequence[Sequence[float]],
    p2_payoffs: Sequence[Sequence[float]],
    strategy_names: tuple[Sequence[str], Sequence[str]],
) -> None:
    p1 = np.asarray(p1_payoffs, dtype=npDType)
    p2 = np.asarray(p2_payoffs, dtype=npDType)

    if p1.ndim != 2 or p2.ndim != 2:
        raise ValueError("Each player's payoff matrix must be 2D.")

    if p1.shape != p2.shape:
        raise ValueError("Both payoff matrices must have the same shape.")

    if p1.shape != (len(strategy_names[0]), len(strategy_names[1])):
        raise ValueError("Strategy names must match payoff dimensions.")

    payoffs = np.stack((p1, p2), dtype=npDType)
    game = NormalFormGame(payoffs)
    analyser = GameAnalyser(game)

    def map_strategies(player_index: PlayerIndex, indices: Iterable[int]) -> str:
        if not indices:
            return "None"
        return ", ".join([strategy_names[player_index][i] for i in indices])

    strong = analyser.get_strongly_dominant_strategies()
    weak = analyser.get_weakly_dominant_strategies()
    union_br = analyser.get_union_of_best_responses()
    psnes = analyser.get_psnes()
    maxmin = analyser.get_maxmin_values_and_strategies()
    minmax = analyser.get_minmax_values_and_profiles()

    table = Table(show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Property", style="cyan", justify="right", ratio=1)
    table.add_column("Row player (P1)", style="green", ratio=2)
    table.add_column("Column player (P2)", style="yellow", ratio=2)
    table.add_row(
        "Strongly dominant", map_strategies(0, strong[0]), map_strategies(1, strong[1])
    )
    table.add_row(
        "Weakly dominant", map_strategies(0, weak[0]), map_strategies(1, weak[1])
    )
    table.add_row(
        "Union of best responses",
        map_strategies(0, union_br[0]),
        map_strategies(1, union_br[1]),
    )
    psne_str = (
        "None"
        if not psnes
        else ", ".join(
            [
                f"({strategy_names[0][psne[0]]}, {strategy_names[1][psne[1]]})"
                for psne in psnes
            ]
        )
    )
    table.add_row("PSNEs", psne_str, psne_str)
    table.add_row(
        "Maxmin value & strategy",
        f"v = {maxmin[0]['value']} | P1 plays {map_strategies(0, maxmin[0]['strategies'])}",
        f"v = {maxmin[1]['value']} | P2 plays {map_strategies(1, maxmin[1]['strategies'])}",
    )

    # Extract punishing profiles (opponent's strategy index)
    mm_p1_opp = [prof[0] for prof in minmax[0]["profiles_against_player"]]
    mm_p2_opp = [prof[0] for prof in minmax[1]["profiles_against_player"]]
    table.add_row(
        "Minmax value & strategy",
        f"v = {minmax[0]['value']} | P2 plays {map_strategies(1, mm_p1_opp)}",
        f"v = {minmax[1]['value']} | P1 plays {map_strategies(0, mm_p2_opp)}",
    )
    console.print(
        Panel(
            table,
            title=f"[bold white]{game_name}[/bold white]",
            border_style="blue",
        )
    )


## ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    display_game_analysis(
        "Problem 1(a)",
        p1_payoffs=[[4, 5, 6], [2, 8, 3], [3, 9, 2]],
        p2_payoffs=[[3, 1, 2], [1, 4, 6], [0, 6, 8]],
        strategy_names=(["T", "M", "B"], ["L", "C", "R"]),
    )

    display_game_analysis(
        "Problem 1(b)",
        p1_payoffs=[[1, 0], [1, 2], [0, 2]],
        p2_payoffs=[[1, 0], [1, 1], [0, 1]],
        strategy_names=(["T", "M", "B"], ["L", "R"]),
    )

    display_game_analysis(
        "Problem 2",
        p1_payoffs=[[5, 2, 1, 0], [0, 3, 2, 1], [7, 2, 1, 5], [9, 1, 0, 4]],
        p2_payoffs=[[2, 6, 4, 4], [0, 2, 1, 1], [0, 2, 5, 1], [5, 3, 2, 8]],
        strategy_names=(["A", "B", "C", "D"], ["A", "B", "C", "D"]),
    )

    display_game_analysis(
        "Problem 4",
        p1_payoffs=[[20, 0], [0, 20]],
        p2_payoffs=[[0, 10], [90, 0]],
        strategy_names=(["A", "B"], ["A", "B"]),
    )

    display_game_analysis(
        "Problem 6 - Scenario G",
        p1_payoffs=[[5, 3], [10, 20]],
        p2_payoffs=[[5, 10], [3, 20]],
        strategy_names=(["C", "A"], ["C", "A"]),
    )

    display_game_analysis(
        "Problem 6 - Scenario B",
        p1_payoffs=[[10, 0], [40, -10]],
        p2_payoffs=[[10, 40], [0, -10]],
        strategy_names=(["C", "A"], ["C", "A"]),
    )
