"""
Mathematical models of bounded rationality

Sections
    core         numerics, sweeps, response rules (argmax, logit, Luce)
    games        population and bimatrix games
    equilibrium  symmetric 2x2 QRE and general response-based QRE
    bounded      cognitive hierarchy, level-k, level-zero sensitivity
    information  rational inattention (Blahut-Arimoto)
    heuristics   Take-the-Best vs Tally under pluggable cue weightings
    search       optimal stopping (reservation value)
    estimation   shrinkage versus unbiased estimation
    simulation   samplers and summaries
    report       experiments, config, console entry point
    tests        pytest
"""
# src/rationality/rationality.py

## ── Imports ──────────────────────────────────────────────────────────────────

import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from math import exp, factorial, log, sqrt
from random import Random
from typing import Final, Protocol, Self, override

import pytest
from rich.console import Console
from rich.table import Table

console: Final = Console()

type Matrix = tuple[tuple[float, ...], ...]
type Profile = tuple[list[float], list[float]]

## ── Core: numerics ───────────────────────────────────────────────────────────


class Vec:
    """Vector helpers, grouped as static methods."""

    @staticmethod
    def max_gap(a: Sequence[float], b: Sequence[float]) -> float:
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    @staticmethod
    def softmax(scores: Sequence[float]) -> list[float]:
        top = max(scores)  # shift for numerical stability
        w = [exp(s - top) for s in scores]
        total = sum(w)
        return [x / total for x in w]


@dataclass(frozen=True, slots=True)
class Bisection:
    """Root of f on [a, b], assuming f(a) and f(b) have opposite signs."""

    iters: int = 200

    def root(self, f: Callable[[float], float], a: float, b: float) -> float:
        fa = f(a)
        for _ in range(self.iters):
            m = 0.5 * (a + b)
            fm = f(m)
            if fa * fm <= 0.0:
                b = m
            else:
                a, fa = m, fm
        return 0.5 * (a + b)


@dataclass(frozen=True, slots=True)
class SplitGrid:
    """Log-spaced on (lower, split], linear on (split, 1 - lower).
    Resolves roots near 0 that a uniform grid would miss."""

    lower: float = 1e-12
    split: float = 0.5
    n: int = 2000

    def points(self) -> list[float]:
        lo_log, hi_log = log(self.lower), log(self.split)
        low = [exp(lo_log + i * (hi_log - lo_log) / self.n) for i in range(self.n + 1)]
        high = [
            self.split + i * ((1.0 - self.lower) - self.split) / self.n
            for i in range(1, self.n + 1)
        ]
        return sorted(set(low + high))


@dataclass(frozen=True, slots=True)
class SignChangeRoots:
    """Roots of a function on (0, 1): scan a grid for sign changes, then bisect."""

    grid: SplitGrid = field(default_factory=SplitGrid)
    bisection: Bisection = field(default_factory=Bisection)

    def find(self, f: Callable[[float], float]) -> list[float]:
        pts = self.grid.points()
        vals = [f(p) for p in pts]
        roots: list[float] = []
        for (a, b), (fa, fb) in zip(itertools.pairwise(pts), itertools.pairwise(vals)):
            if fa == 0.0:
                roots.append(a)
            elif fa * fb < 0.0:
                roots.append(self.bisection.root(f, a, b))
        return roots


@dataclass(frozen=True, slots=True)
class Solved[T]:
    """Result of an iterative solver. Always check converged before using value."""

    value: T
    converged: bool
    iterations: int


@dataclass(frozen=True, slots=True)
class FixedPoint[T]:
    """Iterate step from a start value until successive iterates are within tol."""

    step: Callable[[T], T]
    gap: Callable[[T, T], float]
    tol: float = 1e-12
    max_iter: int = 10_000

    def solve(self, x: T) -> Solved[T]:
        for i in range(1, self.max_iter + 1):
            nxt = self.step(x)
            if self.gap(x, nxt) < self.tol:
                return Solved(nxt, True, i)
            x = nxt
        return Solved(x, False, self.max_iter)


@dataclass(frozen=True, slots=True)
class Distribution[A]:
    """A probability vector over a finite set of actions."""

    actions: Sequence[A]
    probs: Sequence[float]

    def __post_init__(self) -> None:
        if len(self.actions) != len(self.probs):
            raise ValueError("actions and probs must have equal length")
        if abs(sum(self.probs) - 1.0) > 1e-9:
            raise ValueError("probs must sum to one")

    def expect(self, f: Callable[[A], float]) -> float:
        return sum(p * f(a) for a, p in zip(self.actions, self.probs, strict=True))


@dataclass(frozen=True, slots=True)
class Sweep[P, R]:
    """Apply one function across parameters."""

    params: Sequence[P]
    run_one: Callable[[P], R]

    def run(self) -> list[tuple[P, R]]:
        return [(p, self.run_one(p)) for p in self.params]


## ── Core: response rules ─────────────────────────────────────────────────────


class Response(Protocol):
    """Maps utilities over actions to a probability vector over actions."""

    def weights(self, utilities: Sequence[float]) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class ArgMax:
    """Classical best response: point mass on the highest-utility action."""

    def weights(self, utilities: Sequence[float]) -> list[float]:
        best = max(range(len(utilities)), key=utilities.__getitem__)
        return [float(i == best) for i in range(len(utilities))]


@dataclass(frozen=True, slots=True)
class Logit:
    """Logit (QRE-style) response with precision lam >= 0. lam = 0 is uniform."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam < 0.0:
            raise ValueError(f"lam must be non-negative, got {self.lam}")

    def weights(self, utilities: Sequence[float]) -> list[float]:
        return Vec.softmax([self.lam * u for u in utilities])


@dataclass(frozen=True, slots=True)
class LuceResponse:
    """Ratio (Luce) rule, the mu-family of Chen, Friedman and Thisse (1997):
    Pr(a) = u(a)^mu / sum_b u(b)^mu. Requires non-negative utilities."""

    mu: float = 1.0

    def __post_init__(self) -> None:
        if self.mu <= 0.0:
            raise ValueError("mu must be positive")

    def weights(self, utilities: Sequence[float]) -> list[float]:
        if any(u < 0.0 for u in utilities):
            raise ValueError("Luce response needs non-negative utilities")
        powered = [u**self.mu for u in utilities]
        total = sum(powered)
        if total == 0.0:
            raise ValueError("Luce response: all utilities are zero")
        return [w / total for w in powered]


@dataclass(frozen=True, slots=True)
class Satisficer:
    """Simon's satisficing as a choice rule: take the first action (in index
    order) whose utility reaches the aspiration level. If none does, take the
    best available action."""

    aspiration: float

    def weights(self, utilities: Sequence[float]) -> list[float]:
        for i, u in enumerate(utilities):
            if u >= self.aspiration:
                return [float(j == i) for j in range(len(utilities))]
        return ArgMax().weights(utilities)


## ── Games: payoffs only ──────────────────────────────────────────────────────


class PopulationGame(Protocol):
    """One player against a population: payoff depends on own action and the
    population mean action."""

    def actions(self) -> Sequence[float]: ...

    def payoff(self, own: float, population_mean: float) -> float: ...

    def bounds(self) -> tuple[float, float]: ...


@dataclass(frozen=True, slots=True)
class TwoThirdsGame:
    """Choose x in [lo, hi]; closest to ratio * population mean wins."""

    lo: float = 0.0
    hi: float = 100.0
    grid_size: int = 1001
    ratio: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        if self.grid_size < 2 or self.hi <= self.lo:
            raise ValueError("need grid_size >= 2 and hi > lo")

    def actions(self) -> Sequence[float]:
        step = (self.hi - self.lo) / (self.grid_size - 1)
        return [self.lo + i * step for i in range(self.grid_size)]

    def payoff(self, own: float, population_mean: float) -> float:
        return -abs(own - self.ratio * population_mean)

    def bounds(self) -> tuple[float, float]:
        return self.lo, self.hi


@dataclass(frozen=True, slots=True)
class BimatrixGame:
    """Two-player normal-form game. A[i][j] is the row payoff and B[i][j] the
    column payoff when row plays i and column plays j."""

    A: Matrix
    B: Matrix

    def __post_init__(self) -> None:
        if not self.A or not self.A[0]:
            raise ValueError("A must be non-empty")
        rows, cols = len(self.A), len(self.A[0])
        if len(self.B) != rows or any(len(r) != cols for r in (*self.A, *self.B)):
            raise ValueError("A and B must share one rectangular shape")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.A), len(self.A[0])

    @property
    def is_symmetric(self) -> bool:
        return self.B == self._transpose(self.A)

    def row_utilities(self, y: Sequence[float]) -> list[float]:
        """Row player's payoff for each action, against column mix y."""
        return [sum(a * b for a, b in zip(row, y, strict=True)) for row in self.A]

    def col_utilities(self, x: Sequence[float]) -> list[float]:
        """Column player's payoff for each action, against row mix x."""
        return [
            sum(xi * bi for xi, bi in zip(x, col, strict=True))  # pyright: ignore[reportAny]
            for col in zip(*self.B, strict=True)
        ]

    @classmethod
    def symmetric(cls, A: Matrix) -> Self:
        """Symmetric game: column payoffs are the transpose of row payoffs."""
        return cls(A=A, B=cls._transpose(A))

    @classmethod
    def stag_hunt(
        cls, aa: float = 4.0, ab: float = 0.0, ba: float = 3.0, bb: float = 3.0
    ) -> Self:
        """Symmetric stag hunt with actions (A, B)."""
        return cls.symmetric(((aa, ab), (ba, bb)))

    @staticmethod
    def _transpose(m: Matrix) -> Matrix:
        return tuple(tuple(col) for col in zip(*m, strict=True))


## ── Equilibrium: symmetric QRE and response-based QRE ────────────────────────


class SymmetricQRE:
    """Symmetric logit QREs of a symmetric 2x2 game.

    Let p = Pr(opponent plays action 0). Then uA(p) - uB(p) = slope*p + intercept,
    and a symmetric QRE is a zero in (0, 1) of

        h(p) = lam * (slope*p + intercept) - logit(p).
    """

    def __init__(
        self, game: BimatrixGame, finder: SignChangeRoots | None = None
    ) -> None:
        if game.shape != (2, 2):
            raise ValueError("SymmetricQRE needs a 2x2 game")
        if not game.is_symmetric:
            raise ValueError("SymmetricQRE needs a symmetric game")
        a = game.A
        self.slope: float = a[0][0] - a[0][1] - a[1][0] + a[1][1]
        self.intercept: float = a[0][1] - a[1][1]
        self._finder: SignChangeRoots = (
            finder if finder is not None else SignChangeRoots()
        )
        self._bisection: Bisection = Bisection()

    def h(self, p: float, lam: float) -> float:
        return lam * (self.slope * p + self.intercept) - log(p / (1.0 - p))

    def roots(self, lam: float) -> list[float]:
        """All symmetric QREs in (0, 1)."""
        return self._finder.find(lambda p: self.h(p, lam))

    def threshold(self, hi: float = 100.0) -> float:
        """lam* at which the upper pair of symmetric QREs is born (tangency)."""
        if self.slope <= 0.0:
            raise ValueError("threshold analysis assumes slope > 0")
        lo = 4.0 / self.slope
        if self._upper_max(lo) >= 0.0:
            raise ValueError("no multiplicity: upper maximum is non-negative")
        while self._upper_max(hi) <= 0.0:
            hi *= 2.0
            if hi > 1e6:
                raise ValueError("could not bracket the threshold")
        return self._bisection.root(self._upper_max, lo, hi)

    def _upper_max(self, lam: float) -> float:
        """Maximum of h over (1/2, 1), attained at p(1 - p) = 1 / (lam * slope)."""
        p_star = 0.5 * (1.0 + sqrt(1.0 - 4.0 / (lam * self.slope)))
        return self.h(p_star, lam)


## ── Equilibrium: pure and mixed Nash ─────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class PureNash:
    """Pure-strategy Nash equilibria: cells where each action is a best reply."""

    game: BimatrixGame

    def profiles(self) -> list[tuple[int, int]]:
        m, n = self.game.shape
        a, b = self.game.A, self.game.B
        return [
            (i, j)
            for i in range(m)
            for j in range(n)
            if a[i][j] >= max(a[k][j] for k in range(m))
            and b[i][j] >= max(b[i][k] for k in range(n))
        ]


@dataclass(frozen=True, slots=True)
class MixedNash2x2:
    """Fully mixed Nash equilibrium of a 2x2 game, from the indifference
    conditions. Returns None when no interior equilibrium exists."""

    game: BimatrixGame

    def solve(self) -> Profile | None:
        if self.game.shape != (2, 2):
            raise ValueError("MixedNash2x2 needs a 2x2 game")
        (a00, a01), (a10, a11) = self.game.A
        (b00, b01), (b10, b11) = self.game.B
        den_row = a00 - a01 - a10 + a11
        den_col = b00 - b01 - b10 + b11
        if den_row == 0.0 or den_col == 0.0:
            return None
        q = (
            a11 - a01
        ) / den_row  # Pr(column plays 0): makes the row player indifferent
        p = (
            b11 - b10
        ) / den_col  # Pr(row plays 0): makes the column player indifferent
        if not (0.0 < p < 1.0 and 0.0 < q < 1.0):
            return None
        return [p, 1.0 - p], [q, 1.0 - q]


@dataclass(frozen=True)
class ResponseQRE:
    """Fixed point of any response rule on a bimatrix game, by damped iteration.
    Logit(lam) gives the logit QRE; LuceResponse(mu) gives the ratio-rule analogue.
    Check Solved.converged before relying on the profile."""

    game: BimatrixGame
    response: Response
    iters: int = 10_000
    damping: float = 0.1
    tol: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.damping <= 1.0:
            raise ValueError("damping must lie in (0, 1]")

    @classmethod
    def logit(cls, game: BimatrixGame, lam: float) -> Self:
        return cls(game, Logit(lam))

    def solve(self) -> Solved[Profile]:
        m, n = self.game.shape
        start: Profile = ([1.0 / m] * m, [1.0 / n] * n)
        return FixedPoint(self._step, self._gap, self.tol, self.iters).solve(start)

    def _step(self, state: Profile) -> Profile:
        x, y = state
        x_new = self.response.weights(self.game.row_utilities(y))
        y_new = self.response.weights(self.game.col_utilities(x))
        return self._mix(x, x_new), self._mix(y, y_new)

    @staticmethod
    def _gap(s: Profile, t: Profile) -> float:
        return Vec.max_gap(s[0] + s[1], t[0] + t[1])

    def _mix(self, old: list[float], new: list[float]) -> list[float]:
        d = self.damping
        return [(1.0 - d) * a + d * b for a, b in zip(old, new, strict=True)]


## ── Bounded: cognitive hierarchy ─────────────────────────────────────────────


class DepthDistribution(Protocol):
    """Distribution over reasoning levels k = 0, 1, 2, ..."""

    def pmf(self, k: int) -> float: ...


@dataclass(frozen=True, slots=True)
class Poisson:
    tau: float

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError("tau must be positive")

    def pmf(self, k: int) -> float:
        return exp(-self.tau) * self.tau**k / factorial(k)


@dataclass(frozen=True, slots=True)
class PointMass:
    """Every player at one level. Used to run a single level-k model."""

    level: int

    def pmf(self, k: int) -> float:
        return float(k == self.level)


class BeliefRule(Protocol):
    """How a level-k player weights the levels it believes others occupy."""

    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]: ...


@dataclass(frozen=True, slots=True)
class TruncatedBelief(BeliefRule):
    """Classical CH: others are strictly lower levels, renormalised."""

    @override
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        mass = {h: dist.pmf(h) for h in range(k)}
        total = sum(mass.values())
        if total == 0.0:
            raise ValueError(f"no mass below level {k}")
        return {h: m / total for h, m in mass.items()}


@dataclass(frozen=True, slots=True)
class LevelKBelief(BeliefRule):
    """Level-k best-responds to level k-1 only (Nagel; Stahl-Wilson)."""

    @override
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        if k < 1:
            raise ValueError("level-k belief needs k >= 1")
        return {k - 1: 1.0}


class LevelZero(Protocol):
    """The default action of level 0."""

    def action(self, game: PopulationGame) -> float: ...


@dataclass(frozen=True, slots=True)
class UniformLevelZero:
    """Level 0 plays the mean of the action set (uniform random play)."""

    def action(self, game: PopulationGame) -> float:
        acts = game.actions()
        return sum(acts) / len(acts)


@dataclass(frozen=True, slots=True)
class ConstantLevelZero:
    """Level 0 plays a fixed action. Used for level-zero sensitivity."""

    value: float

    def action(self, _game: PopulationGame) -> float:
        return self.value


@dataclass(frozen=True)
class CognitiveHierarchy:
    game: PopulationGame
    dist: DepthDistribution
    belief: BeliefRule = field(default_factory=TruncatedBelief)
    level_zero: LevelZero = field(default_factory=UniformLevelZero)
    response: Response = field(default_factory=ArgMax)
    max_level: int = 10

    def level_choices(self) -> list[float]:
        """x_k: expected action of level k given its belief about others."""
        actions = list(self.game.actions())
        levels = [self.level_zero.action(self.game)]
        for k in range(1, self.max_level + 1):
            belief_mean = self._belief_mean(k, levels)
            utilities = [self.game.payoff(a, belief_mean) for a in actions]
            choice = Distribution(actions, self.response.weights(utilities))
            levels.append(choice.expect(float))
        return levels

    def level_distribution(self) -> tuple[list[float], list[float]]:
        """(values, probabilities) of an individual's choice under this model."""
        levels = self.level_choices()
        return levels, [self.dist.pmf(k) for k in range(len(levels))]

    def population_mean(self) -> float:
        levels = self.level_choices()
        return sum(self.dist.pmf(k) * x for k, x in enumerate(levels))

    def _belief_mean(self, k: int, levels: list[float]) -> float:
        weights = self.belief.weights(k, self.dist)
        return sum(w * levels[h] for h, w in weights.items())


@dataclass(frozen=True)
class LevelK:
    """Level-k model: k steps of best response starting from level 0."""

    game: PopulationGame
    k: int
    level_zero: LevelZero = field(default_factory=UniformLevelZero)
    response: Response = field(default_factory=ArgMax)

    def choices(self) -> list[float]:
        """x_0, ..., x_k."""
        ch = CognitiveHierarchy(
            self.game,
            PointMass(self.k),
            belief=LevelKBelief(),
            level_zero=self.level_zero,
            response=self.response,
            max_level=self.k,
        )
        return ch.level_choices()

    def choice(self) -> float:
        """x_k alone."""
        return self.choices()[-1]


## ── Information: rational inattention ────────────────────────────────────────

Prior = tuple[float, ...]
Channel = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class InattentionSolution:
    channel: Channel  # p(a | theta), one row per state
    marginal: tuple[float, ...]  # q(a)
    prior: Prior
    mutual_info: float  # nats
    expected_utility: float
    converged: bool

    def match_rate(self) -> float:
        """Probability that action i is taken in state i. Meaningful when there
        are as many actions as states, with action i matching state i."""
        return sum(
            pi * row[i]
            for i, (pi, row) in enumerate(zip(self.prior, self.channel, strict=True))
        )


@dataclass(frozen=True)
class RationalInattention:
    """Discrete rational inattention (Matejka and McKay 2015), by Blahut-Arimoto.

    Maximizes E[u(theta, a)] - (1/lam) I(theta; a) over channels p(a | theta).
    The fixed point satisfies
        p(a | theta) proportional to q(a) * exp(lam * u(theta, a)),
    with q(a) = sum_theta pi(theta) p(a | theta).
    """

    utility: Matrix  # U[theta][a]
    prior: Prior
    lam: float
    iters: int = 2_000
    tol: float = 1e-12

    def __post_init__(self) -> None:
        if self.lam <= 0.0:
            raise ValueError("lam must be positive")
        if not self.utility or len(self.utility) != len(self.prior):
            raise ValueError("utility rows must match the prior")
        if any(len(r) != len(self.utility[0]) for r in self.utility):
            raise ValueError("utility must be rectangular")
        if abs(sum(self.prior) - 1.0) > 1e-9 or min(self.prior) < 0.0:
            raise ValueError("prior must be a probability vector")

    def solve(self) -> InattentionSolution:
        n_a = len(self.utility[0])
        res = FixedPoint(self._step, Vec.max_gap, self.tol, self.iters).solve(
            [1.0 / n_a] * n_a
        )
        q = res.value
        channel = self._channel(q)
        return InattentionSolution(
            channel=channel,
            marginal=tuple(q),
            prior=self.prior,
            mutual_info=self._mutual_info(channel, q),
            expected_utility=self._expected_utility(channel),
            converged=res.converged,
        )

    def _step(self, q: list[float]) -> list[float]:
        return self._marginal(self._channel(q))

    def _channel(self, q: Sequence[float]) -> Channel:
        return tuple(
            tuple(
                Vec.softmax(
                    [log(qa) + self.lam * u for qa, u in zip(q, row, strict=True)]
                )
            )
            for row in self.utility
        )

    def _marginal(self, channel: Channel) -> list[float]:
        n_a = len(self.utility[0])
        return [
            sum(pi * row[a] for pi, row in zip(self.prior, channel, strict=True))
            for a in range(n_a)
        ]

    def _mutual_info(self, channel: Channel, q: Sequence[float]) -> float:
        return sum(
            pi * p * log(p / qa)
            for pi, row in zip(self.prior, channel, strict=True)
            for p, qa in zip(row, q, strict=True)
            if p > 0.0
        )

    def _expected_utility(self, channel: Channel) -> float:
        return sum(
            pi * p * u
            for pi, row, urow in zip(self.prior, channel, self.utility, strict=True)
            for p, u in zip(row, urow, strict=True)
        )


## ── Heuristics: Take-the-Best vs Tally ───────────────────────────────────────


class Weighting(Protocol):
    """Weights on binary cues, ordered by validity. Sets the criterion."""

    @property
    def label(self) -> str: ...

    def weights(self, n: int) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class GeometricWeights:
    """weight_j = decay^j. Small decay is lexicographic; decay 1 is compensatory."""

    decay: float

    def __post_init__(self) -> None:
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("decay must lie in (0, 1]")

    @property
    def label(self) -> str:
        return f"decay={self.decay:.2f}"

    def weights(self, n: int) -> list[float]:
        return [self.decay**j for j in range(n)]


@dataclass(frozen=True, slots=True)
class EqualWeights:
    """Every cue counts equally."""

    @property
    def label(self) -> str:
        return "equal"

    def weights(self, n: int) -> list[float]:
        return [1.0] * n


class Strategy(Protocol):
    """Decides which of two objects is better, given their binary cues."""

    @property
    def name(self) -> str: ...

    def first_is_better(
        self, a: Sequence[int], b: Sequence[int], rng: Random
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class TakeTheBest:
    """Check cues in order; decide on the first one that discriminates."""

    @property
    def name(self) -> str:
        return "take-the-best"

    def first_is_better(self, a: Sequence[int], b: Sequence[int], rng: Random) -> bool:
        for x, y in zip(a, b, strict=True):
            if x != y:
                return x > y
        return rng.random() < 0.5


@dataclass(frozen=True, slots=True)
class Tally:
    """Count cues favouring each object, using all cues equally."""

    @property
    def name(self) -> str:
        return "tally"

    def first_is_better(self, a: Sequence[int], b: Sequence[int], rng: Random) -> bool:
        score = sum(a) - sum(b)
        if score == 0:
            return rng.random() < 0.5
        return score > 0


@dataclass(frozen=True)
class CueEnvironment:
    """Random binary objects. The true criterion is the sign of the weighted
    cue difference under the given Weighting."""

    n_cues: int
    weighting: Weighting

    def __post_init__(self) -> None:
        if self.n_cues < 1:
            raise ValueError("need at least one cue")

    def sample_pair(
        self, rng: Random
    ) -> tuple[tuple[int, ...], tuple[int, ...], bool] | None:
        """Two random objects and whether the first is better. None on a tie."""
        a = tuple(rng.randint(0, 1) for _ in range(self.n_cues))
        b = tuple(rng.randint(0, 1) for _ in range(self.n_cues))
        w = self.weighting.weights(self.n_cues)
        score = sum(wj * (x - y) for wj, x, y in zip(w, a, b, strict=True))
        if score == 0.0:
            return None
        return a, b, score > 0.0


@dataclass(frozen=True)
class HeuristicStudy:
    """Accuracy of each strategy against the environment's criterion."""

    env: CueEnvironment
    strategies: Sequence[Strategy]
    rng: Random

    def accuracy(self, n_pairs: int) -> dict[str, float]:
        hits = {s.name: 0 for s in self.strategies}
        counted = 0
        while counted < n_pairs:
            pair = self.env.sample_pair(self.rng)
            if pair is None:
                continue
            a, b, a_better = pair
            counted += 1
            for s in self.strategies:
                if s.first_is_better(a, b, self.rng) == a_better:
                    hits[s.name] += 1
        return {name: n / n_pairs for name, n in hits.items()}


## ── Search: optimal stopping ─────────────────────────────────────────────────


class ScalarDraw(Protocol):
    """A one-dimensional distribution with a closed-form expected excess."""

    def mean(self) -> float: ...

    def lower(self) -> float: ...

    def upper(self) -> float: ...

    def excess(self, r: float) -> float:
        """E[(X - r)^+]."""
        ...


@dataclass(frozen=True, slots=True)
class UniformDraw:
    """X ~ U[lo, hi]."""

    lo: float = 0.0
    hi: float = 1.0

    def __post_init__(self) -> None:
        if self.hi <= self.lo:
            raise ValueError("need hi > lo")

    def mean(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def lower(self) -> float:
        return self.lo

    def upper(self) -> float:
        return self.hi

    def excess(self, r: float) -> float:
        if r <= self.lo:
            return self.mean() - r
        if r >= self.hi:
            return 0.0
        return (self.hi - r) ** 2 / (2.0 * (self.hi - self.lo))


@dataclass(frozen=True, slots=True)
class ReservationSearch:
    """Sequential search, i.i.d. draws, cost c per draw, no recall.
    The reservation value r solves E[(X - r)^+] = c. Accept the first draw >= r
    (Weitzman 1979; the aspiration-level result behind Simon's satisficing)."""

    draw: ScalarDraw
    cost: float
    bisection: Bisection = field(default_factory=Bisection)

    def __post_init__(self) -> None:
        if self.cost <= 0.0:
            raise ValueError("cost must be positive")

    def reservation_value(self) -> float:
        if self.cost >= self.draw.mean() - self.draw.lower():
            raise ValueError("cost too high: search never pays")
        return self.bisection.root(
            lambda r: self.draw.excess(r) - self.cost,
            self.draw.lower(),
            self.draw.upper(),
        )


## ── Estimation: shrinkage versus unbiased ────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ShrinkageEstimator:
    """Linear shrinkage of the sample mean: theta_hat = alpha * Xbar, with n
    i.i.d. observations of variance sigma2 around the true theta. The unbiased
    estimator is alpha = 1. The optimal alpha is biased and has lower MSE."""

    theta: float
    sigma2: float
    n: int

    def __post_init__(self) -> None:
        if self.n < 1 or self.sigma2 < 0.0:
            raise ValueError("need n >= 1 and sigma2 >= 0")

    def variance(self) -> float:
        return self.sigma2 / self.n

    def mse(self, alpha: float) -> float:
        """MSE = bias^2 + variance, with bias = (alpha - 1) * theta."""
        return (1.0 - alpha) ** 2 * self.theta**2 + alpha**2 * self.variance()

    def optimal_alpha(self) -> float:
        t2, v = self.theta**2, self.variance()
        if t2 + v == 0.0:
            raise ValueError("degenerate: no signal and no noise")
        return t2 / (t2 + v)

    def mse_ratio(self) -> float:
        """MSE of the optimal shrinkage relative to the unbiased estimator."""
        v = self.variance()
        if v == 0.0:
            raise ValueError("unbiased MSE is zero; ratio undefined")
        return self.mse(self.optimal_alpha()) / v


## ── Simulation: samplers and summaries ───────────────────────────────────────


class Sampler(Protocol):
    """Generates individual choices."""

    def draw(self, n: int) -> list[float]: ...


@dataclass(frozen=True)
class DiscreteSampler:
    """Draws from a finite set of values with given weights. Atomic output."""

    values: Sequence[float]
    weights: Sequence[float]
    rng: Random

    def draw(self, n: int) -> list[float]:
        return self.rng.choices(list(self.values), weights=list(self.weights), k=n)


@dataclass(frozen=True)
class SmoothedSampler:
    """Wraps any sampler, adds Gaussian noise, clips to [lo, hi]. No atoms."""

    base: Sampler
    sd: float
    lo: float
    hi: float
    rng: Random

    def __post_init__(self) -> None:
        if self.sd < 0.0:
            raise ValueError("sd must be non-negative")

    def draw(self, n: int) -> list[float]:
        noisy = (x + self.rng.gauss(0.0, self.sd) for x in self.base.draw(n))
        return [min(self.hi, max(self.lo, x)) for x in noisy]


@dataclass(frozen=True)
class SampleSummary:
    n: int
    distinct: int
    modal_value: float
    modal_share: float
    mean: float


class Summarizer:
    """Atomicity diagnostics. Values are rounded to DECIMALS to detect ties."""

    DECIMALS: Final[int] = 1

    def summarize(self, xs: Sequence[float]) -> SampleSummary:
        if not xs:
            raise ValueError("cannot summarize an empty sample")
        rounded = [round(x, self.DECIMALS) for x in xs]
        counts = Counter(rounded)
        value, count = counts.most_common(1)[0]
        return SampleSummary(
            n=len(xs),
            distinct=len(counts),
            modal_value=value,
            modal_share=count / len(xs),
            mean=sum(xs) / len(xs),
        )


## ── Report: experiments, rendering, configuration ────────────────────────────


class Experiment(Protocol):
    """Anything that can be rendered as a table."""

    title: str
    headers: tuple[str, ...]

    def rows(self) -> list[tuple[object, ...]]: ...


@dataclass(frozen=True, slots=True)
class SweepExperiment[P, R](Experiment):
    """A sweep plus a formatter. Every numeric experiment is one of these."""

    title: str
    headers: tuple[str, ...]
    sweep: Sweep[P, R]
    format: Callable[[P, R], tuple[object, ...]]

    def results(self) -> list[tuple[P, R]]:
        return self.sweep.run()

    @override
    def rows(self) -> list[tuple[object, ...]]:
        return [self.format(p, r) for p, r in self.sweep.run()]


@dataclass(frozen=True, slots=True)
class SamplingExperiment(Experiment):
    """Atomicity diagnostics for several named samplers."""

    title: str
    sources: Sequence[tuple[str, Sampler]]
    n: int
    summarizer: Summarizer = field(default_factory=Summarizer)
    headers: tuple[str, ...] = (
        "model",
        "distinct",
        "modal value",
        "modal share",
        "mean",
    )

    def results(self) -> list[tuple[str, SampleSummary]]:
        return [
            (name, self.summarizer.summarize(sampler.draw(self.n)))
            for name, sampler in self.sources
        ]

    @override
    def rows(self) -> list[tuple[object, ...]]:
        return [
            (
                name,
                s.distinct,
                f"{s.modal_value:.1f}",
                f"{s.modal_share:.3f}",
                f"{s.mean:.2f}",
            )
            for name, s in self.results()
        ]


@dataclass(frozen=True, slots=True)
class TableSpec:
    title: str
    headers: Sequence[str]

    def render(self, rows: Iterable[Sequence[object]]) -> Table:
        table = Table(title=self.title)
        for h in self.headers:
            table.add_column(h, justify="right")
        for row in rows:
            table.add_row(*(str(c) for c in row))
        return table


@dataclass(frozen=True, slots=True)
class Report:
    experiments: Sequence[Experiment]

    def run(self) -> None:
        for e in self.experiments:
            console.print(TableSpec(e.title, e.headers).render(e.rows()))


@dataclass(frozen=True, slots=True)
class Config:
    """Every parameter the report depends on. Override fields to change an
    experiment; no model is hardcoded anywhere else."""

    game: PopulationGame = field(default_factory=TwoThirdsGame)
    qre_game: BimatrixGame = field(default_factory=BimatrixGame.stag_hunt)
    luce_game: BimatrixGame = field(
        default_factory=lambda: BimatrixGame.symmetric(((2.0, 0.0), (3.0, 1.0)))
    )
    tau: float = 1.5
    taus: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
    ks: tuple[int, ...] = (0, 1, 2, 3)
    level_zero_values: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0, 100.0)
    lams: tuple[float, ...] = (1.0, 3.0, 4.0, 6.0)
    mus: tuple[float, ...] = (0.5, 1.0, 2.0)
    inattention_lams: tuple[float, ...] = (0.5, 2.0, 5.0, 20.0)
    inattention_utility: Matrix = ((1.0, 0.0), (0.0, 1.0))
    inattention_prior: Prior = (0.7, 0.3)
    weightings: tuple[Weighting, ...] = (
        GeometricWeights(0.1),
        GeometricWeights(0.5),
        GeometricWeights(0.9),
        GeometricWeights(1.0),
    )
    n_cues: int = 6
    n_pairs: int = 5_000
    search_draw: ScalarDraw = field(default_factory=UniformDraw)
    search_costs: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
    shrink_thetas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
    shrink_sigma2: float = 1.0
    shrink_n: int = 10
    n_players: int = 10_000
    smooth_sd: float = 1.0
    seed: int = 0

    def report(self) -> Report:
        base = CognitiveHierarchy(self.game, Poisson(self.tau), response=ArgMax())
        rng = Random(self.seed)
        lo, hi = self.game.bounds()
        atomic = DiscreteSampler(*base.level_distribution(), rng=rng)
        smooth = SmoothedSampler(atomic, self.smooth_sd, lo, hi, rng)
        ttb, tally = TakeTheBest(), Tally()

        return Report(
            [
                SweepExperiment(
                    "Stag hunt: pure and mixed Nash",
                    ("solver", "result"),
                    Sweep(
                        ("pure", "mixed"),
                        lambda s: (
                            PureNash(self.qre_game).profiles()
                            if s == "pure"
                            else MixedNash2x2(self.qre_game).solve()
                        ),
                    ),
                    lambda s, r: (s, str(r)),
                ),
                SweepExperiment(
                    "Classical CH: population mean vs tau",
                    ("tau", "population mean"),
                    Sweep(
                        self.taus,
                        lambda t: CognitiveHierarchy(
                            self.game, Poisson(t), response=ArgMax()
                        ).population_mean(),
                    ),
                    lambda t, m: (f"{t:.2f}", f"{m:.2f}"),
                ),
                SweepExperiment(
                    "Level-k choices, level 0 uniform",
                    ("k", "x_k"),
                    Sweep(self.ks, lambda k: LevelK(self.game, k).choice()),
                    lambda k, x: (k, f"{x:.2f}"),
                ),
                SweepExperiment(
                    f"Level-zero sensitivity, tau = {self.tau}",
                    ("level-0 action", "population mean"),
                    Sweep(
                        self.level_zero_values,
                        lambda v: replace(
                            base, level_zero=ConstantLevelZero(v)
                        ).population_mean(),
                    ),
                    lambda v, m: (f"{v:.1f}", f"{m:.2f}"),
                ),
                SamplingExperiment(
                    f"Individual choices, N = {self.n_players}, tau = {self.tau}",
                    [
                        ("CH atomic", atomic),
                        (f"CH + noise sd={self.smooth_sd}", smooth),
                    ],
                    self.n_players,
                ),
                SweepExperiment(
                    "Rational inattention",
                    (
                        "lam",
                        "mutual info (nats)",
                        "match rate",
                        "expected utility",
                        "converged",
                    ),
                    Sweep(
                        self.inattention_lams,
                        lambda lam: RationalInattention(
                            self.inattention_utility, self.inattention_prior, lam
                        ).solve(),
                    ),
                    lambda lam, s: (
                        f"{lam:.1f}",
                        f"{s.mutual_info:.4f}",
                        f"{s.match_rate():.4f}",
                        f"{s.expected_utility:.4f}",
                        s.converged,
                    ),
                ),
                SweepExperiment(
                    f"Take-the-Best vs Tally by weighting ({self.n_cues} cues)",
                    ("weighting", ttb.name, tally.name),
                    Sweep(
                        self.weightings,
                        lambda w: HeuristicStudy(
                            CueEnvironment(self.n_cues, w),
                            [ttb, tally],
                            Random(self.seed),
                        ).accuracy(self.n_pairs),
                    ),
                    lambda w, acc: (
                        w.label,
                        f"{acc[ttb.name]:.3f}",
                        f"{acc[tally.name]:.3f}",
                    ),
                ),
                SweepExperiment(
                    "Stag hunt: symmetric QRE roots vs lambda",
                    ("lambda", "count", "roots"),
                    Sweep(self.lams, SymmetricQRE(self.qre_game).roots),
                    lambda lam, roots: (
                        f"{lam:.2f}",
                        len(roots),
                        ", ".join(f"{p:.4f}" for p in roots),
                    ),
                ),
                SweepExperiment(
                    "Optimal search: reservation value",
                    ("cost c", "r*", "E[(X - r*)^+]"),
                    Sweep(
                        self.search_costs,
                        lambda c: ReservationSearch(
                            self.search_draw, c
                        ).reservation_value(),
                    ),
                    lambda c, r: (
                        f"{c:.2f}",
                        f"{r:.4f}",
                        f"{self.search_draw.excess(r):.4f}",
                    ),
                ),
                SweepExperiment(
                    "Shrinkage vs unbiased estimator",
                    ("theta", "alpha*", "MSE(alpha*)", "MSE(1)", "ratio"),
                    Sweep(
                        self.shrink_thetas,
                        lambda t: ShrinkageEstimator(
                            t, self.shrink_sigma2, self.shrink_n
                        ),
                    ),
                    lambda t, e: (
                        f"{t:.2f}",
                        f"{e.optimal_alpha():.4f}",
                        f"{e.mse(e.optimal_alpha()):.5f}",
                        f"{e.mse(1.0):.5f}",
                        f"{e.mse_ratio():.4f}",
                    ),
                ),
                SweepExperiment(
                    "Luce (ratio) QRE: symmetric Pr(first action)",
                    ("mu", "Pr(first)", "converged"),
                    Sweep(
                        self.mus,
                        lambda mu: ResponseQRE(
                            self.luce_game, LuceResponse(mu)
                        ).solve(),
                    ),
                    lambda mu, s: (f"{mu:.2f}", f"{s.value[0][0]:.4f}", s.converged),
                ),
            ]
        )


if __name__ == "__main__":
    Config().report().run()


## ── Tests ────────────────────────────────────────────────────────────────────

DEFAULTS: Final[Config] = Config()
GRID_TOL: Final[float] = 0.1  # action grid has step 0.1 on [0, 100]


class TestNumerics:
    def test_fixed_point_converges(self) -> None:
        res = FixedPoint[float](lambda x: x / 2.0, lambda a, b: abs(a - b)).solve(1.0)
        assert res.converged
        assert res.value == pytest.approx(0.0, abs=1e-9)

    def test_fixed_point_reports_non_convergence(self) -> None:
        res = FixedPoint[float](
            lambda x: x + 1.0, lambda a, b: abs(a - b), max_iter=5
        ).solve(0.0)
        assert not res.converged

    def test_bisection_finds_root(self) -> None:
        root = Bisection().root(lambda x: x * x - 2.0, 0.0, 2.0)
        assert root == pytest.approx(2**0.5, abs=1e-9)


class TestPoisson:
    def test_pmf_sums_to_one(self) -> None:
        dist = Poisson(DEFAULTS.tau)
        assert sum(dist.pmf(k) for k in range(60)) == pytest.approx(1.0, abs=1e-12)

    def test_f0_matches_hand_value(self) -> None:
        assert Poisson(DEFAULTS.tau).pmf(0) == pytest.approx(0.2231, abs=1e-4)

    def test_rejects_nonpositive_tau(self) -> None:
        with pytest.raises(ValueError):
            _ = Poisson(0.0)


class TestLogit:
    def test_rejects_negative_lam(self) -> None:
        with pytest.raises(ValueError):
            _ = Logit(-1.0)


class TestSatisficer:
    def test_takes_first_action_meeting_aspiration(self) -> None:
        assert Satisficer(2.0).weights([1.0, 3.0, 5.0]) == [0.0, 1.0, 0.0]

    def test_falls_back_to_best_when_none_qualifies(self) -> None:
        assert Satisficer(9.0).weights([1.0, 3.0, 5.0]) == [0.0, 0.0, 1.0]


class TestNash:
    def test_stag_hunt_pure_equilibria(self) -> None:
        assert PureNash(BimatrixGame.stag_hunt()).profiles() == [(0, 0), (1, 1)]

    def test_stag_hunt_mixed_equilibrium(self) -> None:
        solved = MixedNash2x2(BimatrixGame.stag_hunt()).solve()
        assert solved is not None
        x, y = solved
        assert x == pytest.approx([0.75, 0.25], abs=1e-12)
        assert y == pytest.approx([0.75, 0.25], abs=1e-12)

    def test_mixed_equilibrium_makes_row_indifferent(self) -> None:
        game = BimatrixGame.stag_hunt()
        solved = MixedNash2x2(game).solve()
        assert solved is not None
        _, y = solved
        u = game.row_utilities(y)
        assert u[0] == pytest.approx(u[1], abs=1e-12)

    def test_luce_game_has_no_interior_mixed_equilibrium(self) -> None:
        # Action D strictly dominates C in the Luce game, so no mixing.
        assert MixedNash2x2(DEFAULTS.luce_game).solve() is None

    def test_qre_middle_root_approaches_mixed_nash(self) -> None:
        qre = SymmetricQRE(BimatrixGame.stag_hunt())
        lam = 200.0
        # Bracket the middle root explicitly: h changes sign on (0.75, 0.80).
        middle = Bisection().root(lambda p: qre.h(p, lam), 0.75, 0.80)
        assert middle == pytest.approx(0.75, abs=0.01)


class TestLuce:
    def test_mu_one_is_ratio_rule(self) -> None:
        w = LuceResponse(1.0).weights([1.0, 3.0])
        assert w == pytest.approx([0.25, 0.75])

    def test_rejects_negative_utility(self) -> None:
        with pytest.raises(ValueError):
            _ = LuceResponse(1.0).weights([1.0, -1.0])

    def test_rubinstein_ch7_fixed_point_is_one_quarter(self) -> None:
        # Rubinstein (1998) Ch. 7.2: q = 2q / (1 + 4q) gives q = 1/4.
        solved = ResponseQRE(DEFAULTS.luce_game, LuceResponse(1.0)).solve()
        assert solved.converged
        assert solved.value[0][0] == pytest.approx(0.25, abs=1e-6)


class TestCognitiveHierarchy:
    @staticmethod
    def _classical() -> CognitiveHierarchy:
        return CognitiveHierarchy(
            TwoThirdsGame(), Poisson(DEFAULTS.tau), response=ArgMax()
        )

    def test_classical_levels_match_hand_table(self) -> None:
        xs = self._classical().level_choices()
        for got, want in zip(xs, [50.0, 33.33, 26.67, 23.91], strict=False):
            assert got == pytest.approx(want, abs=GRID_TOL)

    def test_levels_decrease(self) -> None:
        xs = self._classical().level_choices()
        assert all(xs[k + 1] < xs[k] for k in range(4))

    def test_lam_zero_is_uniform_play(self) -> None:
        ch = replace(self._classical(), response=Logit(0.0))
        assert all(x == pytest.approx(50.0, abs=GRID_TOL) for x in ch.level_choices())

    def test_large_lam_recovers_argmax(self) -> None:
        hot = replace(self._classical(), response=Logit(1000.0))
        for a, b in zip(
            self._classical().level_choices(), hot.level_choices(), strict=True
        ):
            assert b == pytest.approx(a, abs=GRID_TOL)

    def test_replace_builds_variant_without_mutating_base(self) -> None:
        base = self._classical()
        _ = replace(base, response=Logit(0.0))
        assert isinstance(base.response, ArgMax)


class TestLevelK:
    def test_level_one(self) -> None:
        assert LevelK(TwoThirdsGame(), 1).choice() == pytest.approx(33.33, abs=GRID_TOL)

    def test_level_two(self) -> None:
        assert LevelK(TwoThirdsGame(), 2).choice() == pytest.approx(22.22, abs=GRID_TOL)

    def test_level_k_belief_rejects_level_zero(self) -> None:
        with pytest.raises(ValueError):
            _ = LevelKBelief().weights(0, Poisson(DEFAULTS.tau))


class TestLevelZero:
    def test_level_zero_fifty_matches_uniform(self) -> None:
        base = CognitiveHierarchy(
            TwoThirdsGame(), Poisson(DEFAULTS.tau), response=ArgMax()
        )
        swapped = replace(base, level_zero=ConstantLevelZero(50.0))
        assert swapped.population_mean() == pytest.approx(
            base.population_mean(), abs=1e-6
        )

    def test_zero_level_zero_gives_zero_everywhere(self) -> None:
        ch = replace(
            CognitiveHierarchy(
                TwoThirdsGame(), Poisson(DEFAULTS.tau), response=ArgMax()
            ),
            level_zero=ConstantLevelZero(0.0),
        )
        assert all(x == pytest.approx(0.0, abs=1e-9) for x in ch.level_choices())


class TestRationalInattention:
    @staticmethod
    def _solve(lam: float) -> InattentionSolution:
        return RationalInattention(
            DEFAULTS.inattention_utility, DEFAULTS.inattention_prior, lam
        ).solve()

    def test_channel_rows_are_distributions(self) -> None:
        for row in self._solve(2.0).channel:
            assert sum(row) == pytest.approx(1.0, abs=1e-12)

    def test_costly_information_gives_no_information(self) -> None:
        # At lam = 0.5 the cost per nat (1/lam = 2) exceeds the gain, so the
        # optimum is the constant action a = 0: zero information, and expected
        # utility equal to the prior weight on state 0.
        sol = self._solve(0.5)
        assert sol.converged
        assert sol.mutual_info < 1e-4
        assert sol.expected_utility == pytest.approx(0.7, abs=1e-3)

    def test_large_lam_is_nearly_correct(self) -> None:
        assert self._solve(50.0).match_rate() > 0.99

    def test_information_increases_with_lam(self) -> None:
        infos = [self._solve(lam).mutual_info for lam in (0.5, 2.0, 5.0)]
        assert infos[0] < infos[1] < infos[2]

    def test_rejects_bad_prior(self) -> None:
        with pytest.raises(ValueError):
            _ = RationalInattention(DEFAULTS.inattention_utility, (0.5, 0.6), 1.0)


class TestHeuristics:
    @staticmethod
    def _accuracy(decay: float, n_pairs: int) -> dict[str, float]:
        study = HeuristicStudy(
            CueEnvironment(6, GeometricWeights(decay)),
            [TakeTheBest(), Tally()],
            Random(DEFAULTS.seed),
        )
        return study.accuracy(n_pairs)

    def test_take_the_best_is_exact_in_lexicographic_environment(self) -> None:
        # decay = 0.1: the first cue outweighs all others combined.
        assert self._accuracy(0.1, 2_000)[TakeTheBest().name] == 1.0

    def test_tally_is_imperfect_in_lexicographic_environment(self) -> None:
        assert self._accuracy(0.1, 2_000)[Tally().name] < 1.0

    def test_environment_rejects_bad_decay(self) -> None:
        with pytest.raises(ValueError):
            _ = GeometricWeights(0.0)


class TestSearch:
    def test_reservation_value_matches_closed_form(self) -> None:
        # Uniform on [0, 1]: r* = 1 - sqrt(2c). For c = 0.1, r* = 1 - sqrt(0.2).
        r = ReservationSearch(UniformDraw(), 0.1).reservation_value()
        assert r == pytest.approx(1.0 - 0.2**0.5, abs=1e-6)

    def test_reservation_value_satisfies_defining_equation(self) -> None:
        draw = UniformDraw()
        r = ReservationSearch(draw, 0.2).reservation_value()
        assert draw.excess(r) == pytest.approx(0.2, abs=1e-9)

    def test_reservation_value_falls_as_cost_rises(self) -> None:
        rs = [
            ReservationSearch(UniformDraw(), c).reservation_value()
            for c in (0.05, 0.1, 0.2)
        ]
        assert rs[0] > rs[1] > rs[2]

    def test_rejects_cost_that_makes_search_pointless(self) -> None:
        # Mean minus lower bound is 0.5 for U[0, 1]; a cost of 0.5 never pays.
        with pytest.raises(ValueError):
            _ = ReservationSearch(UniformDraw(), 0.5).reservation_value()


class TestShrinkage:
    def test_one_observation_case(self) -> None:
        # theta = 1, sigma2 = 1, n = 1: alpha* = 1/2 and MSE = 1/2.
        est = ShrinkageEstimator(theta=1.0, sigma2=1.0, n=1)
        assert est.optimal_alpha() == pytest.approx(0.5, abs=1e-12)
        assert est.mse(est.optimal_alpha()) == pytest.approx(0.5, abs=1e-12)

    def test_optimal_beats_unbiased(self) -> None:
        est = ShrinkageEstimator(theta=0.5, sigma2=1.0, n=10)
        assert est.mse(est.optimal_alpha()) < est.mse(1.0)

    def test_optimal_beats_every_grid_alpha(self) -> None:
        est = ShrinkageEstimator(theta=0.5, sigma2=1.0, n=10)
        best = est.mse(est.optimal_alpha())
        assert all(best <= est.mse(a / 100) + 1e-12 for a in range(101))

    def test_mse_below_both_components(self) -> None:
        est = ShrinkageEstimator(theta=0.5, sigma2=1.0, n=10)
        assert est.mse(est.optimal_alpha()) <= min(0.25, 0.1) + 1e-12

    def test_rejects_bad_sample_size(self) -> None:
        with pytest.raises(ValueError):
            _ = ShrinkageEstimator(theta=0.0, sigma2=1.0, n=0)


class TestSymmetricQRE:
    @pytest.fixture
    def qre(self) -> SymmetricQRE:
        return SymmetricQRE(BimatrixGame.stag_hunt())

    def test_threshold_about_3_59(self, qre: SymmetricQRE) -> None:
        assert qre.threshold() == pytest.approx(3.59, abs=0.01)

    def test_unique_below_threshold(self, qre: SymmetricQRE) -> None:
        assert len(qre.roots(1.0)) == 1

    def test_three_above_threshold(self, qre: SymmetricQRE) -> None:
        assert len(qre.roots(4.0)) == 3

    def test_roots_at_lambda_4(self, qre: SymmetricQRE) -> None:
        lo, mid, hi = qre.roots(4.0)
        assert lo == pytest.approx(6e-6, rel=0.2)
        assert mid == pytest.approx(0.867, abs=0.005)
        assert hi == pytest.approx(0.972, abs=0.005)

    def test_finder_is_injectable(self) -> None:
        coarse = SymmetricQRE(
            BimatrixGame.stag_hunt(),
            SignChangeRoots(SplitGrid(n=500)),
        )
        assert len(coarse.roots(4.0)) == 3

    def test_rejects_non_symmetric_game(self) -> None:
        game = BimatrixGame(A=((1.0, 0.0), (0.0, 1.0)), B=((0.0, 0.0), (0.0, 0.0)))
        with pytest.raises(ValueError):
            _ = SymmetricQRE(game)


class TestResponseQRE:
    def test_logit_symmetric_game_gives_symmetric_profile(self) -> None:
        solved = ResponseQRE.logit(BimatrixGame.stag_hunt(), lam=1.0).solve()
        assert solved.converged
        x, y = solved.value
        assert x == pytest.approx(y, abs=1e-9)
        assert sum(x) == pytest.approx(1.0, abs=1e-12)


class TestSimulation:
    @staticmethod
    def _ch_sampler(seed: int) -> DiscreteSampler:
        ch = CognitiveHierarchy(
            TwoThirdsGame(), Poisson(DEFAULTS.tau), response=ArgMax()
        )
        values, weights = ch.level_distribution()
        return DiscreteSampler(values, weights, Random(seed))

    def test_ch_draws_only_level_values(self) -> None:
        sampler = self._ch_sampler(DEFAULTS.seed)
        allowed = set(sampler.values)
        assert all(x in allowed for x in sampler.draw(500))

    def test_ch_modal_share_is_level_one(self) -> None:
        # Level 1 has the largest Poisson mass (0.3347 at tau = 1.5).
        s = Summarizer().summarize(self._ch_sampler(DEFAULTS.seed).draw(20_000))
        assert s.modal_value == pytest.approx(33.3, abs=0.1)
        assert s.modal_share == pytest.approx(0.335, abs=0.02)

    def test_smoothing_removes_atoms(self) -> None:
        game = TwoThirdsGame()
        lo, hi = game.bounds()
        rng = Random(DEFAULTS.seed)
        atomic = self._ch_sampler(DEFAULTS.seed)
        atomic = DiscreteSampler(atomic.values, atomic.weights, rng)
        smooth = SmoothedSampler(atomic, DEFAULTS.smooth_sd, lo, hi, rng)
        summarizer = Summarizer()
        before = summarizer.summarize(atomic.draw(5_000))
        after = summarizer.summarize(smooth.draw(5_000))
        assert after.distinct > 10 * before.distinct
        assert after.modal_share < before.modal_share

    def test_seeded_sampling_is_reproducible(self) -> None:
        assert self._ch_sampler(7).draw(100) == self._ch_sampler(7).draw(100)

    def test_depth_is_decreasing_from_tau_one(self) -> None:
        means = [
            CognitiveHierarchy(
                TwoThirdsGame(), Poisson(t), response=ArgMax()
            ).population_mean()
            for t in (1.0, 1.5, 2.0)
        ]
        assert means[0] > means[1] > means[2]

    def test_qre_counts_across_lambda(self) -> None:
        qre = SymmetricQRE(BimatrixGame.stag_hunt())
        assert {lam: len(qre.roots(lam)) for lam in (1.0, 4.0)} == {1.0: 1, 4.0: 3}


class TestReport:
    def test_small_config_builds_and_renders_every_row(self) -> None:
        cfg = Config(n_players=200, n_pairs=200, taus=(1.0, 2.0))
        report = cfg.report()
        assert len(report.experiments) == 11
        for experiment in report.experiments:
            assert len(experiment.rows()) > 0
