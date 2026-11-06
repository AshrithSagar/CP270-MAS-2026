"""
Mathematical models of bounded rationality

Sections
    core         numerics, distributions, response rules, sweeps
    games        population and bimatrix games
    equilibrium  symmetric 2x2 QRE and bimatrix logit QRE
    bounded      cognitive hierarchy, level-k, level-zero sensitivity
    information  rational inattention (Blahut-Arimoto)
    heuristics   Take-the-Best vs Tally in cue environments
    simulation   samplers, summaries, experiments
    report       console entry point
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
from typing import Final, Protocol, Self

import pytest
from rich.console import Console
from rich.table import Table

console: Final = Console()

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
class FixedPoint[T]:
    """Iterate step from a start value until successive iterates are within tol.
    Returns the last iterate. Check convergence where it matters."""

    step: Callable[[T], T]
    gap: Callable[[T, T], float]
    tol: float = 1e-12
    max_iter: int = 10_000

    def solve(self, x: T) -> T:
        for _ in range(self.max_iter):
            nxt = self.step(x)
            if self.gap(x, nxt) < self.tol:
                return nxt
            x = nxt
        return x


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
    """Apply one function across parameters. The only sweep abstraction."""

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


## ── Games: payoffs only ──────────────────────────────────────────────────────


class PopulationGame(Protocol):
    """One player against a population: payoff depends on own action and the
    population mean action."""

    def actions(self) -> Sequence[float]: ...

    def payoff(self, own: float, population_mean: float) -> float: ...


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


Matrix = tuple[tuple[float, ...], ...]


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
            sum(xi * bi for xi, bi in zip(x, col, strict=True))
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


## ── Equilibrium: logit QRE ───────────────────────────────────────────────────


class SymmetricQRE:
    """Symmetric logit QREs of a symmetric 2x2 game.

    Let p = Pr(opponent plays action 0). Then uA(p) - uB(p) = slope*p + intercept,
    and a symmetric QRE is a zero in (0, 1) of

        h(p) = lam * (slope*p + intercept) - logit(p).
    """

    LOWER: Final[float] = 1e-12
    GRID_POINTS: Final[int] = 2000

    def __init__(self, game: BimatrixGame) -> None:
        if game.shape != (2, 2):
            raise ValueError("SymmetricQRE needs a 2x2 game")
        if not game.is_symmetric:
            raise ValueError("SymmetricQRE needs a symmetric game")
        a = game.A
        self.slope: float = a[0][0] - a[0][1] - a[1][0] + a[1][1]
        self.intercept: float = a[0][1] - a[1][1]
        self._bisection: Bisection = Bisection()

    def h(self, p: float, lam: float) -> float:
        return lam * (self.slope * p + self.intercept) - log(p / (1.0 - p))

    def roots(self, lam: float) -> list[float]:
        """All symmetric QREs in (0, 1), found by sign changes and bisection."""
        grid = self._grid()
        vals = [self.h(p, lam) for p in grid]
        roots: list[float] = []
        for (a, b), (fa, fb) in zip(itertools.pairwise(grid), itertools.pairwise(vals)):
            if fa == 0.0:
                roots.append(a)
            elif fa * fb < 0.0:
                roots.append(self._bisection.root(lambda p: self.h(p, lam), a, b))
        return roots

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

    def _grid(self) -> list[float]:
        """Log-spaced near 0 (to resolve small roots), linear on (1/2, 1)."""
        n = self.GRID_POINTS
        lo_log, hi_log = log(self.LOWER), log(0.5)
        lower = [exp(lo_log + i * (hi_log - lo_log) / n) for i in range(n + 1)]
        upper = [0.5 + i * (1.0 - self.LOWER - 0.5) / n for i in range(1, n + 1)]
        return sorted(set(lower + upper))


@dataclass(frozen=True)
class LogitQRE:
    """Logit QRE of a bimatrix game by damped fixed-point iteration.

    Convergence is not guaranteed for every game or lam. Check the result
    against the fixed-point condition before relying on it.
    """

    game: BimatrixGame
    lam: float
    iters: int = 10_000
    damping: float = 0.1
    tol: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.damping <= 1.0:
            raise ValueError("damping must lie in (0, 1]")

    def solve(self) -> tuple[list[float], list[float]]:
        m, n = self.game.shape
        start = ([1.0 / m] * m, [1.0 / n] * n)
        return FixedPoint(self._step, self._gap, self.tol, self.iters).solve(start)

    def _step(
        self, state: tuple[list[float], list[float]]
    ) -> tuple[list[float], list[float]]:
        x, y = state
        resp = Logit(self.lam)
        x_new = resp.weights(self.game.row_utilities(y))
        y_new = resp.weights(self.game.col_utilities(x))
        return self._mix(x, x_new), self._mix(y, y_new)

    @staticmethod
    def _gap(
        s: tuple[list[float], list[float]], t: tuple[list[float], list[float]]
    ) -> float:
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
class TruncatedBelief:
    """Classical CH: others are strictly lower levels, renormalised."""

    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        mass = {h: dist.pmf(h) for h in range(k)}
        total = sum(mass.values())
        if total == 0.0:
            raise ValueError(f"no mass below level {k}")
        return {h: m / total for h, m in mass.items()}


@dataclass(frozen=True, slots=True)
class LevelKBelief:
    """Level-k best-responds to level k-1 only (Nagel; Stahl-Wilson)."""

    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:  # pyright: ignore[reportUnusedParameter]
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

    def action(self, game: PopulationGame) -> float:  # pyright: ignore[reportUnusedParameter]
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
    mutual_info: float  # nats
    expected_utility: float


@dataclass(frozen=True)
class RationalInattention:
    """Discrete rational inattention (Matejka and McKay 2015), by Blahut-Arimoto.

    Maximizes E[u(theta, a)] - (1/lam) I(theta; a) over channels p(a | theta).
    The fixed point satisfies
        p(a | theta) proportional to q(a) * exp(lam * u(theta, a)),
    with q(a) = sum_theta pi(theta) p(a | theta). The channel is a logit
    response to the marginal, so the logit form comes from a bounded problem.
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
        start = [1.0 / n_a] * n_a
        q = FixedPoint(self._step, Vec.max_gap, self.tol, self.iters).solve(start)
        channel = self._channel(q)
        return InattentionSolution(
            channel=channel,
            marginal=tuple(q),
            mutual_info=self._mutual_info(channel, q),
            expected_utility=self._expected_utility(channel),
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
    """Binary cues ordered by validity. The criterion is the sign of
    sum_j decay^j * (a_j - b_j). Small decay is lexicographic (the first cue
    dominates); decay near 1 is compensatory."""

    n_cues: int
    decay: float

    def __post_init__(self) -> None:
        if self.n_cues < 1:
            raise ValueError("need at least one cue")
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("decay must lie in (0, 1]")

    def weights(self) -> list[float]:
        return [self.decay**j for j in range(self.n_cues)]

    def sample_pair(
        self, rng: Random
    ) -> tuple[tuple[int, ...], tuple[int, ...], bool] | None:
        """Two random objects and whether the first is better. None on a tie."""
        a = tuple(rng.randint(0, 1) for _ in range(self.n_cues))
        b = tuple(rng.randint(0, 1) for _ in range(self.n_cues))
        score = sum(w * (x - y) for w, x, y in zip(self.weights(), a, b, strict=True))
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


## ── Simulation: samplers and summaries ───────────────────────────────────────


class Sampler(Protocol):
    """Generates individual choices."""

    def draw(self, n: int) -> list[float]: ...


@dataclass(frozen=True)
class CHSampler:
    """Each simulated player draws a level k ~ Poisson and plays x_k exactly.
    Output is atomic: only the level values can occur."""

    levels: list[float]
    weights: list[float]
    rng: Random

    @classmethod
    def from_ch(cls, ch: CognitiveHierarchy, rng: Random) -> Self:
        levels = ch.level_choices()
        weights = [ch.dist.pmf(k) for k in range(len(levels))]
        return cls(levels=levels, weights=weights, rng=rng)

    def draw(self, n: int) -> list[float]:
        return self.rng.choices(self.levels, weights=self.weights, k=n)


@dataclass(frozen=True)
class SmoothedSampler:
    """Same level structure as a base sampler, but each choice is smeared by
    Gaussian noise and clipped to [lo, hi]. Output has no atoms."""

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


## ── Simulation: experiments as sweeps ────────────────────────────────────────


class Experiments:
    """Factories for parameter sweeps. Each returns a Sweep; nothing runs here."""

    @staticmethod
    def depth(
        taus: Sequence[float], game: PopulationGame | None = None
    ) -> Sweep[float, float]:
        g = game if game is not None else TwoThirdsGame()
        return Sweep(
            taus,
            lambda tau: CognitiveHierarchy(
                g, Poisson(tau), response=ArgMax()
            ).population_mean(),
        )

    @staticmethod
    def level_zero(
        values: Sequence[float], tau: float, game: PopulationGame | None = None
    ) -> Sweep[float, float]:
        g = game if game is not None else TwoThirdsGame()
        return Sweep(
            values,
            lambda v: CognitiveHierarchy(
                g,
                Poisson(tau),
                level_zero=ConstantLevelZero(v),
                response=ArgMax(),
            ).population_mean(),
        )

    @staticmethod
    def qre(game: BimatrixGame, lams: Sequence[float]) -> Sweep[float, list[float]]:
        return Sweep(lams, SymmetricQRE(game).roots)

    @staticmethod
    def heuristics(
        decays: Sequence[float],
        n_cues: int = 6,
        n_pairs: int = 5_000,
        seed: int = 0,
    ) -> Sweep[float, dict[str, float]]:
        return Sweep(
            decays,
            lambda d: HeuristicStudy(
                CueEnvironment(n_cues, d),
                [TakeTheBest(), Tally()],
                Random(seed),
            ).accuracy(n_pairs),
        )


## ── Report ───────────────────────────────────────────────────────────────────

TAU: Final[float] = 1.5
TAUS: Final[tuple[float, ...]] = (0.5, 1.0, 1.5, 2.0, 3.0)
LAMS: Final[tuple[float, ...]] = (1.0, 3.0, 4.0, 6.0)
LEVEL_ZERO_VALUES: Final[tuple[float, ...]] = (0.0, 25.0, 50.0, 75.0, 100.0)
INATTENTION_LAMS: Final[tuple[float, ...]] = (0.5, 2.0, 5.0, 20.0)
INATTENTION_UTILITY: Final[Matrix] = ((1.0, 0.0), (0.0, 1.0))
INATTENTION_PRIOR: Final[Prior] = (0.7, 0.3)
DECAYS: Final[tuple[float, ...]] = (0.1, 0.5, 0.9, 1.0)
SEED: Final[int] = 0
N_PLAYERS: Final[int] = 10_000
SMOOTH_SD: Final[float] = 1.0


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


class Report:
    """Runs the simulations and prints them as tables."""

    def run(self) -> None:
        self._depth()
        self._level_k()
        self._level_zero()
        self._sampling()
        self._inattention()
        self._heuristics()
        self._qre()

    @staticmethod
    def _show(
        title: str, headers: Sequence[str], rows: Iterable[Sequence[object]]
    ) -> None:
        console.print(TableSpec(title, headers).render(rows))

    def _depth(self) -> None:
        rows = [(f"{t:.2f}", f"{m:.2f}") for t, m in Experiments.depth(TAUS).run()]
        self._show(
            "Classical CH: population mean vs tau", ("tau", "population mean"), rows
        )

    def _level_k(self) -> None:
        rows = [
            (str(k), f"{LevelK(TwoThirdsGame(), k).choice():.2f}") for k in range(4)
        ]
        self._show("Level-k choices, 2/3 game, level 0 uniform", ("k", "x_k"), rows)

    def _level_zero(self) -> None:
        rows = [
            (f"{v:.1f}", f"{m:.2f}")
            for v, m in Experiments.level_zero(LEVEL_ZERO_VALUES, TAU).run()
        ]
        self._show(
            f"Level-zero sensitivity, tau = {TAU}",
            ("level-0 action", "population mean"),
            rows,
        )

    def _sampling(self) -> None:
        game = TwoThirdsGame()
        rng = Random(SEED)
        ch = CognitiveHierarchy(game, Poisson(TAU), response=ArgMax())
        atomic = CHSampler.from_ch(ch, rng)
        smooth = SmoothedSampler(atomic, SMOOTH_SD, game.lo, game.hi, rng)
        summarizer = Summarizer()
        rows: list[tuple[str, int, str, str, str]] = []
        for name, sampler in (
            ("CH atomic", atomic),
            (f"CH + noise sd={SMOOTH_SD}", smooth),
        ):
            s = summarizer.summarize(sampler.draw(N_PLAYERS))
            rows.append(
                (
                    name,
                    s.distinct,
                    f"{s.modal_value:.1f}",
                    f"{s.modal_share:.3f}",
                    f"{s.mean:.2f}",
                )
            )
        self._show(
            f"Individual choices, N = {N_PLAYERS}, tau = {TAU}",
            ("model", "distinct", "modal value", "modal share", "mean"),
            rows,
        )

    def _inattention(self) -> None:
        rows: list[tuple[str, str, str, str]] = []
        for lam in INATTENTION_LAMS:
            sol = RationalInattention(
                INATTENTION_UTILITY, INATTENTION_PRIOR, lam
            ).solve()
            correct = sum(
                pi * sol.channel[i][i] for i, pi in enumerate(INATTENTION_PRIOR)
            )
            rows.append(
                (
                    f"{lam:.1f}",
                    f"{sol.mutual_info:.4f}",
                    f"{correct:.4f}",
                    f"{sol.expected_utility:.4f}",
                )
            )
        self._show(
            "Rational inattention: 2 states, prior (0.7, 0.3)",
            ("lam", "mutual info (nats)", "P(correct)", "expected utility"),
            rows,
        )

    def _heuristics(self) -> None:
        ttb, tally = TakeTheBest().name, Tally().name
        rows = [
            (f"{d:.2f}", f"{acc[ttb]:.3f}", f"{acc[tally]:.3f}")
            for d, acc in Experiments.heuristics(DECAYS, seed=SEED).run()
        ]
        self._show(
            "Take-the-Best vs Tally by cue environment (6 cues)",
            ("decay", ttb, tally),
            rows,
        )

    def _qre(self) -> None:
        rows = [
            (f"{lam:.2f}", len(roots), ", ".join(f"{p:.4f}" for p in roots))
            for lam, roots in Experiments.qre(BimatrixGame.stag_hunt(), LAMS).run()
        ]
        self._show(
            "Stag hunt: symmetric QRE roots vs lambda",
            ("lambda", "count", "roots"),
            rows,
        )


if __name__ == "__main__":
    Report().run()


## ── Tests ────────────────────────────────────────────────────────────────────

GRID_TOL: Final[float] = 0.1  # action grid has step 0.1 on [0, 100]


class TestPoisson:
    def test_pmf_sums_to_one(self) -> None:
        dist = Poisson(TAU)
        assert sum(dist.pmf(k) for k in range(60)) == pytest.approx(1.0, abs=1e-12)

    def test_f0_matches_hand_value(self) -> None:
        assert Poisson(TAU).pmf(0) == pytest.approx(0.2231, abs=1e-4)

    def test_rejects_nonpositive_tau(self) -> None:
        with pytest.raises(ValueError):
            _ = Poisson(0.0)


class TestLogit:
    def test_rejects_negative_lam(self) -> None:
        with pytest.raises(ValueError):
            _ = Logit(-1.0)


class TestCognitiveHierarchy:
    @staticmethod
    def _classical() -> CognitiveHierarchy:
        return CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=ArgMax())

    def test_classical_levels_match_hand_table(self) -> None:
        xs = self._classical().level_choices()
        for got, want in zip(xs, [50.0, 33.33, 26.67, 23.91], strict=False):
            assert got == pytest.approx(want, abs=GRID_TOL)

    def test_levels_decrease(self) -> None:
        xs = self._classical().level_choices()
        assert all(xs[k + 1] < xs[k] for k in range(4))

    def test_lam_zero_is_uniform_play(self) -> None:
        ch = CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=Logit(0.0))
        assert all(x == pytest.approx(50.0, abs=GRID_TOL) for x in ch.level_choices())

    def test_large_lam_recovers_argmax(self) -> None:
        hot = CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=Logit(1000.0))
        for a, b in zip(
            self._classical().level_choices(), hot.level_choices(), strict=True
        ):
            assert b == pytest.approx(a, abs=GRID_TOL)

    def test_replace_builds_hybrid_variant(self) -> None:
        base = self._classical()
        hybrid = replace(base, response=Logit(0.0))
        assert all(
            x == pytest.approx(50.0, abs=GRID_TOL) for x in hybrid.level_choices()
        )


class TestLevelK:
    def test_level_one_is_two_thirds_of_uniform_mean(self) -> None:
        assert LevelK(TwoThirdsGame(), 1).choice() == pytest.approx(33.33, abs=GRID_TOL)

    def test_level_two(self) -> None:
        assert LevelK(TwoThirdsGame(), 2).choice() == pytest.approx(22.22, abs=GRID_TOL)

    def test_level_k_belief_rejects_level_zero(self) -> None:
        with pytest.raises(ValueError):
            _ = LevelKBelief().weights(0, Poisson(TAU))


class TestLevelZeroSweep:
    def test_level_zero_fifty_matches_uniform(self) -> None:
        classical = CognitiveHierarchy(
            TwoThirdsGame(), Poisson(TAU), response=ArgMax()
        ).population_mean()
        [(_, swept)] = Experiments.level_zero([50.0], TAU).run()
        assert swept == pytest.approx(classical, abs=1e-6)

    def test_zero_level_zero_gives_zero_everywhere(self) -> None:
        ch = CognitiveHierarchy(
            TwoThirdsGame(),
            Poisson(TAU),
            level_zero=ConstantLevelZero(0.0),
            response=ArgMax(),
        )
        assert all(x == pytest.approx(0.0, abs=1e-9) for x in ch.level_choices())


class TestRationalInattention:
    @staticmethod
    def _solve(lam: float) -> InattentionSolution:
        return RationalInattention(INATTENTION_UTILITY, INATTENTION_PRIOR, lam).solve()

    def test_channel_rows_are_distributions(self) -> None:
        for row in self._solve(2.0).channel:
            assert sum(row) == pytest.approx(1.0, abs=1e-12)

    def test_costly_information_gives_no_information(self) -> None:
        # At lam = 0.5 the cost per nat (1/lam = 2) exceeds the gain, so the
        # optimum is the constant action a = 0: zero information, and expected
        # utility equal to the prior weight on state 0.
        sol = self._solve(0.5)
        assert sol.mutual_info < 1e-4
        assert sol.expected_utility == pytest.approx(0.7, abs=1e-3)

    def test_large_lam_is_nearly_correct(self) -> None:
        sol = self._solve(50.0)
        correct = sum(pi * sol.channel[i][i] for i, pi in enumerate(INATTENTION_PRIOR))
        assert correct > 0.99

    def test_information_increases_with_lam(self) -> None:
        infos = [self._solve(lam).mutual_info for lam in (0.5, 2.0, 5.0)]
        assert infos[0] < infos[1] < infos[2]

    def test_rejects_bad_prior(self) -> None:
        with pytest.raises(ValueError):
            _ = RationalInattention(INATTENTION_UTILITY, (0.5, 0.6), 1.0)


class TestHeuristics:
    def test_take_the_best_is_exact_in_lexicographic_environment(self) -> None:
        # decay = 0.1: the first cue outweighs all others combined.
        [(_, acc)] = Experiments.heuristics([0.1], n_pairs=2_000).run()
        assert acc[TakeTheBest().name] == 1.0

    def test_tally_is_imperfect_in_lexicographic_environment(self) -> None:
        [(_, acc)] = Experiments.heuristics([0.1], n_pairs=2_000).run()
        assert acc[Tally().name] < 1.0

    def test_environment_rejects_bad_decay(self) -> None:
        with pytest.raises(ValueError):
            _ = CueEnvironment(3, 0.0)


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

    def test_rejects_non_symmetric_game(self) -> None:
        game = BimatrixGame(A=((1.0, 0.0), (0.0, 1.0)), B=((0.0, 0.0), (0.0, 0.0)))
        with pytest.raises(ValueError):
            _ = SymmetricQRE(game)


class TestLogitQRE:
    def test_symmetric_game_gives_symmetric_profile(self) -> None:
        x, y = LogitQRE(BimatrixGame.stag_hunt(), lam=1.0).solve()
        assert x == pytest.approx(y, abs=1e-9)
        assert sum(x) == pytest.approx(1.0, abs=1e-12)


class TestSimulation:
    @staticmethod
    def _ch_sampler(seed: int = SEED) -> CHSampler:
        ch = CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=ArgMax())
        return CHSampler.from_ch(ch, Random(seed))

    def test_ch_draws_only_level_values(self) -> None:
        sampler = self._ch_sampler()
        allowed = set(sampler.levels)
        assert all(x in allowed for x in sampler.draw(500))

    def test_ch_modal_share_is_level_one(self) -> None:
        # Level 1 has the largest Poisson mass (0.3347 at tau = 1.5).
        s = Summarizer().summarize(self._ch_sampler().draw(20_000))
        assert s.modal_value == pytest.approx(33.3, abs=0.1)
        assert s.modal_share == pytest.approx(0.335, abs=0.02)

    def test_smoothing_removes_atoms(self) -> None:
        game = TwoThirdsGame()
        rng = Random(SEED)
        ch = CognitiveHierarchy(game, Poisson(TAU), response=ArgMax())
        atomic = CHSampler.from_ch(ch, rng)
        smooth = SmoothedSampler(atomic, SMOOTH_SD, game.lo, game.hi, rng)
        summarizer = Summarizer()
        before = summarizer.summarize(atomic.draw(5_000))
        after = summarizer.summarize(smooth.draw(5_000))
        assert after.distinct > 10 * before.distinct
        assert after.modal_share < before.modal_share

    def test_seeded_sampling_is_reproducible(self) -> None:
        assert self._ch_sampler(7).draw(100) == self._ch_sampler(7).draw(100)

    def test_depth_sweep_is_decreasing_from_tau_one(self) -> None:
        means = [m for _, m in Experiments.depth([1.0, 1.5, 2.0]).run()]
        assert means[0] > means[1] > means[2]

    def test_qre_sweep_counts(self) -> None:
        counts = {
            lam: len(roots)
            for lam, roots in Experiments.qre(
                BimatrixGame.stag_hunt(), [1.0, 4.0]
            ).run()
        }
        assert counts == {1.0: 1, 4.0: 3}
