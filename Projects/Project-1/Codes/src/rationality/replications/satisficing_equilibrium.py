"""Pradelski and Tarbush (2026), *Satisficing Equilibrium* (arXiv 2409.00832 v4).

A profile is a k-satisficing equilibrium (k-SE) if every agent i plays one of her top kᵢ actions
against the others' actions; k = (1, …, 1) is pure Nash equilibrium. In our language the
feasible set is restricted, Π_i = "top-kᵢ actions", with no cost and true beliefs.

"Top kᵢ" is read as: fewer than kᵢ of i's actions are strictly better (so ties never exclude).

Random games are drawn with i.i.d. continuous payoffs, which makes every agent's ranking of every
i-line uniform and independent, i.e. a uniform draw over preference profiles as in the paper.
"""
# src/rationality/replications/satisficing_equilibrium.py

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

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


@dataclass(frozen=True)
class SatisficingAnalysis:
    """k-satisficing equilibria of a finite game, via each agent's rank table."""

    game: NormalFormGame

    @cached_property
    def ranks(self) -> tuple[np.ndarray, ...]:
        """ranks[i][a]: number of agent i's actions strictly better than aᵢ against a₋ᵢ."""
        tables = []
        for i, u in enumerate(self.game.payoffs):
            last = np.moveaxis(u, i, -1)
            better = (last[..., None, :] > last[..., :, None]).sum(axis=-1)
            tables.append(np.moveaxis(better, -1, i))
        return tuple(tables)

    def mask(self, k: Sequence[int]) -> np.ndarray:
        if len(k) != self.game.agents:
            raise ValueError("Need one k per agent.")
        result = np.ones(self.game.shape, dtype=bool)
        for rank, ki in zip(self.ranks, k, strict=True):
            result &= rank < ki
        return result

    def equilibria(self, k: Sequence[int]) -> list[Profile]:
        return [tuple(int(x) for x in idx) for idx in np.argwhere(self.mask(k))]

    def exists(self, k: Sequence[int]) -> bool:
        return bool(self.mask(k).any())

    def precision(self, k: Sequence[int]) -> float:
        """Definition 1: share of action profiles that are *not* k-SE."""
        return 1.0 - float(self.mask(k).mean())

    def exists_single_relaxed(self, agent: int | None = None) -> bool:
        """Is there an SE in which one agent (a given one, or any) is 2-satisficed and the rest best-respond?"""
        n = self.game.agents
        agents = range(n) if agent is None else (agent,)
        return any(self.exists([2 if j == i else 1 for j in range(n)]) for i in agents)

    def smallest_symmetric_k(self) -> int:
        """Smallest k such that a (k, …, k)-SE exists."""
        k = 1
        while not self.exists([k] * self.game.agents):
            k += 1
        return k


@dataclass(frozen=True)
class RandomGames:
    """Games with i.i.d. standard normal payoffs: uniform, independent rankings on every i-line."""

    agents: int
    actions: int

    def draw(self, rng: np.random.Generator) -> NormalFormGame:
        shape = (self.actions,) * self.agents
        return NormalFormGame(
            tuple(rng.standard_normal(shape) for _ in range(self.agents))
        )


@dataclass(frozen=True)
class DynamicOutcome:
    absorbed: bool  # the profile stopped changing for good
    satisficing: bool  # … and it is a k-satisficing equilibrium
    profile: Profile


@dataclass(frozen=True)
class TopKDynamic:
    """The top-k response dynamic of Section 4.2 (Young's dynamic with memory and inertia when k = 1).

    Each period every agent is active independently with probability `activity`. An agent active for
    the first time picks uniformly among her top-kᵢ actions against a₋ᵢ(t−1). Later, an agent last
    active at t′ re-picks if the profiles she has not yet responded to contain two distinct ones;
    otherwise she keeps her action.

    `inclusive_window` selects which profiles count. With False (the paper's literal wording) she
    looks at a(t′), …, a(t−1); then agents who moved *simultaneously* at t′ never respond to each
    other's move, and play can freeze at a profile that is not a k-SE. With True she also looks at
    a(t′−1), so a change made in her own activation period triggers a new response; frozen profiles
    are then k-SE by construction.
    """

    analysis: SatisficingAnalysis
    k: tuple[int, ...]
    activity: float = 0.5
    inclusive_window: bool = True
    max_periods: int = 20_000

    def _top_k(self, agent: int, profile: Profile, rng: np.random.Generator) -> int:
        index: list[int | slice] = list(profile)
        index[agent] = slice(None)
        ranks = self.analysis.ranks[agent][tuple(index)]
        return int(rng.choice(np.flatnonzero(ranks < self.k[agent])))

    def _stale(self, last_active: int, last_change: int) -> bool:
        """Has the profile changed since this agent last responded?"""
        if last_active < 0:
            return True
        return (
            last_change >= last_active
            if self.inclusive_window
            else last_change > last_active
        )

    def run(self, rng: np.random.Generator) -> DynamicOutcome:
        game = self.analysis.game
        n = game.agents
        profile: Profile = tuple(int(rng.integers(m)) for m in game.shape)
        last_active = [-1] * n
        last_change = 0
        for t in range(1, self.max_periods + 1):
            active = np.flatnonzero(rng.random(n) < self.activity)
            new = list(profile)
            for i in active:
                if self._stale(last_active[i], last_change):
                    new[i] = self._top_k(int(i), profile, rng)
                last_active[i] = t
            if tuple(new) != profile:
                profile, last_change = tuple(new), t
            elif not any(self._stale(last_active[i], last_change) for i in range(n)):
                return DynamicOutcome(
                    True, bool(self.analysis.mask(self.k)[profile]), profile
                )
        return DynamicOutcome(False, False, profile)


class PaperGames:
    """The example games of Pradelski and Tarbush (Section 4 and Appendix A)."""

    @staticmethod
    def _grid(low: int, high: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.arange(low, high + 1)
        mine, theirs = np.meshgrid(t, t, indexing="ij")
        return t, mine, theirs

    @classmethod
    def money_request(cls) -> NormalFormGame:
        """11–20 game: receive the request, plus 20 for asking exactly one less than the other."""
        t, mine, theirs = cls._grid(11, 20)
        return NormalFormGame.symmetric(
            (mine + 20 * (mine == theirs - 1)).astype(float), t
        )

    @classmethod
    def travelers_dilemma(cls) -> NormalFormGame:
        """Requests 2..11; equal requests pay the amount; otherwise the lower amount ±2."""
        t, mine, theirs = cls._grid(2, 11)
        low = np.minimum(mine, theirs)
        return NormalFormGame.symmetric(
            (low + 2 * np.sign(theirs - mine)).astype(float), t
        )

    @classmethod
    def double_or_dozen(cls) -> NormalFormGame:
        """Numbers 1..10; if different, the smaller gets it + 12 and the other his own; if equal, double."""
        t, mine, theirs = cls._grid(1, 10)
        payoff = np.where(
            mine < theirs, mine + 12, np.where(mine > theirs, mine, 2 * mine)
        )
        return NormalFormGame.symmetric(payoff.astype(float), t)

    @classmethod
    def halving(cls) -> NormalFormGame:
        """Requests 1..10. Requesting ⌊other/2⌋ earns 11 (the other 0); requesting 1 against more than 5
        earns 1 (the other 4); otherwise each gets the request."""
        t, mine, theirs = cls._grid(1, 10)
        payoff = mine.astype(float).copy()
        halving_me = mine == theirs // 2
        halving_them = theirs == mine // 2
        payoff[halving_me] = 11.0
        payoff[halving_them] = 0.0
        low_me = (mine == 1) & (theirs > 5) & ~halving_me & ~halving_them
        low_them = (theirs == 1) & (mine > 5) & ~halving_me & ~halving_them
        payoff[low_me] = 1.0
        payoff[low_them] = 4.0
        return NormalFormGame.symmetric(payoff, t)
