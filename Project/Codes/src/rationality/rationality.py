"""
Sections
    core         response rules (ArgMax, Logit)
    games        population and bimatrix games
    equilibrium  symmetric 2x2 QRE and bimatrix logit QRE
    bounded      cognitive hierarchy (Camerer, Ho, Chong 2004)
    simulation   samplers, summaries, sweeps
    report       console entry point
"""
# src/rationality/rationality.py

## ── Imports ──────────────────────────────────────────────────────────────────

import itertools
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import exp, factorial, log, sqrt
from random import Random
from typing import Final, Self, final, override

import pytest
from rich.console import Console
from rich.table import Table

console: Final = Console()

## ── Core: response rules ─────────────────────────────────────────────────────


class Response(ABC):
    """Maps utilities over actions to a probability vector over actions."""

    @abstractmethod
    def respond(self, utilities: Sequence[float]) -> list[float]: ...

    def expected_action(
        self, utilities: Sequence[float], actions: Sequence[float]
    ) -> float:
        """Expected value of the chosen action under this response."""
        probs = self.respond(utilities)
        return sum(p * a for p, a in zip(probs, actions, strict=True))


@dataclass(frozen=True)
class ArgMax(Response):
    """Classical best response: point mass on the highest-utility action."""

    @override
    def respond(self, utilities: Sequence[float]) -> list[float]:
        best = max(range(len(utilities)), key=utilities.__getitem__)
        return [1.0 if i == best else 0.0 for i in range(len(utilities))]


@dataclass(frozen=True)
class Logit(Response):
    """Logit (QRE-style) response with precision lam >= 0. lam = 0 is uniform."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam < 0.0:
            raise ValueError(f"lam must be non-negative, got {self.lam}")

    @override
    def respond(self, utilities: Sequence[float]) -> list[float]:
        scores = [self.lam * u for u in utilities]
        top = max(scores)  # shift for numerical stability
        weights = [exp(s - top) for s in scores]
        total = sum(weights)
        return [w / total for w in weights]


## ── Games: payoffs only ──────────────────────────────────────────────────────


class PopulationGame(ABC):
    """One player against a population. Payoff depends on own action and the
    population mean action."""

    @abstractmethod
    def actions(self) -> Sequence[float]: ...

    @abstractmethod
    def payoff(self, own: float, population_mean: float) -> float: ...

    def utilities(self, population_mean: float) -> list[float]:
        """Payoff of every action against a given population mean."""
        return [self.payoff(a, population_mean) for a in self.actions()]


@dataclass(frozen=True)
class TwoThirdsGame(PopulationGame):
    """Choose x in [lo, hi]; closest to ratio * population mean wins."""

    lo: float = 0.0
    hi: float = 100.0
    grid_size: int = 1001
    ratio: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        if self.grid_size < 2 or self.hi <= self.lo:
            raise ValueError("need grid_size >= 2 and hi > lo")

    @override
    def actions(self) -> Sequence[float]:
        step = (self.hi - self.lo) / (self.grid_size - 1)
        return [self.lo + i * step for i in range(self.grid_size)]

    @override
    def payoff(self, own: float, population_mean: float) -> float:
        return -abs(own - self.ratio * population_mean)


Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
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
    BISECT_ITERS: Final[int] = 200

    def __init__(self, game: BimatrixGame) -> None:
        if game.shape != (2, 2):
            raise ValueError("SymmetricQRE needs a 2x2 game")
        if not game.is_symmetric:
            raise ValueError("SymmetricQRE needs a symmetric game")
        a = game.A
        self.slope: float = a[0][0] - a[0][1] - a[1][0] + a[1][1]
        self.intercept: float = a[0][1] - a[1][1]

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
                roots.append(self._bisect(lambda p: self.h(p, lam), a, b))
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
        return self._bisect(self._upper_max, lo, hi)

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

    def _bisect(self, f: Callable[[float], float], a: float, b: float) -> float:
        """Root of f in [a, b], assuming f(a) and f(b) have opposite signs."""
        fa = f(a)
        for _ in range(self.BISECT_ITERS):
            m = 0.5 * (a + b)
            fm = f(m)
            if fa * fm <= 0.0:
                b = m
            else:
                a, fa = m, fm
        return 0.5 * (a + b)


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
        x = [1.0 / m] * m
        y = [1.0 / n] * n
        resp = Logit(self.lam)
        for _ in range(self.iters):
            x_new = resp.respond(self.game.row_utilities(y))
            y_new = resp.respond(self.game.col_utilities(x))
            x_next = self._mix(x, x_new)
            y_next = self._mix(y, y_new)
            delta = max(abs(a - b) for a, b in zip(x + y, x_next + y_next))
            x, y = x_next, y_next
            if delta < self.tol:
                break
        return x, y

    def _mix(self, old: list[float], new: list[float]) -> list[float]:
        d = self.damping
        return [(1.0 - d) * a + d * b for a, b in zip(old, new, strict=True)]


## ── Bounded: cognitive hierarchy ─────────────────────────────────────────────


class DepthDistribution(ABC):
    """Distribution over reasoning levels k = 0, 1, 2, ..."""

    @abstractmethod
    def pmf(self, k: int) -> float: ...


@dataclass(frozen=True)
class Poisson(DepthDistribution):
    tau: float

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError("tau must be positive")

    @override
    def pmf(self, k: int) -> float:
        return exp(-self.tau) * self.tau**k / factorial(k)


class BeliefRule(ABC):
    """How a level-k player weights the levels it believes others occupy."""

    @abstractmethod
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]: ...


class TruncatedBelief(BeliefRule):
    """Classical CH: others are strictly lower levels, renormalised."""

    @override
    def weights(self, k: int, dist: DepthDistribution) -> dict[int, float]:
        mass = {h: dist.pmf(h) for h in range(k)}
        total = sum(mass.values())
        if total == 0.0:
            raise ValueError(f"no mass below level {k}")
        return {h: m / total for h, m in mass.items()}


class LevelZero(ABC):
    """The default action of level 0."""

    @abstractmethod
    def action(self, game: PopulationGame) -> float: ...


class UniformLevelZero(LevelZero):
    """Level 0 plays the mean of a uniform random action."""

    @override
    def action(self, game: PopulationGame) -> float:
        acts = game.actions()
        return sum(acts) / len(acts)


@dataclass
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
            utilities = self.game.utilities(belief_mean)
            levels.append(self.response.expected_action(utilities, actions))
        return levels

    def population_mean(self) -> float:
        levels = self.level_choices()
        return sum(self.dist.pmf(k) * x for k, x in enumerate(levels))

    def _belief_mean(self, k: int, levels: list[float]) -> float:
        weights = self.belief.weights(k, self.dist)
        return sum(w * levels[h] for h, w in weights.items())


## ── Simulation ───────────────────────────────────────────────────────────────


class Sampler(ABC):
    """Generates individual choices."""

    @abstractmethod
    def draw(self, n: int) -> list[float]: ...


@final
class CHSampler(Sampler):
    """Each simulated player draws a level k ~ Poisson and plays x_k exactly.
    Output is atomic: only the level values can occur."""

    def __init__(self, ch: CognitiveHierarchy, rng: Random) -> None:
        self.levels: list[float] = ch.level_choices()
        self.weights: list[float] = [ch.dist.pmf(k) for k in range(len(self.levels))]
        self.rng = rng

    @override
    def draw(self, n: int) -> list[float]:
        return self.rng.choices(self.levels, weights=self.weights, k=n)


@final
class SmoothedSampler(Sampler):
    """Same level structure as a base sampler, but each choice is smeared by
    Gaussian noise and clipped to [lo, hi]. Output has no atoms."""

    def __init__(
        self, base: Sampler, sd: float, lo: float, hi: float, rng: Random
    ) -> None:
        if sd < 0.0:
            raise ValueError("sd must be non-negative")
        self.base = base
        self.sd = sd
        self.lo = lo
        self.hi = hi
        self.rng = rng

    @override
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


@final
class DepthSweep:
    """Population mean of classical CH across a range of tau."""

    def __init__(
        self, taus: Sequence[float], game: PopulationGame | None = None
    ) -> None:
        self.taus = list(taus)
        self.game = game if game is not None else TwoThirdsGame()

    def run(self) -> list[tuple[float, float]]:
        return [
            (
                tau,
                CognitiveHierarchy(
                    self.game, Poisson(tau), response=ArgMax()
                ).population_mean(),
            )
            for tau in self.taus
        ]


@final
class QREThresholdSweep:
    """Symmetric QRE roots of a symmetric 2x2 game across precision values."""

    def __init__(self, game: BimatrixGame, lams: Sequence[float]) -> None:
        self.qre = SymmetricQRE(game)
        self.lams = list(lams)

    def run(self) -> list[tuple[float, list[float]]]:
        return [(lam, self.qre.roots(lam)) for lam in self.lams]


## ── Report ───────────────────────────────────────────────────────────────────

TAU: Final[float] = 1.5
TAUS: Final[tuple[float, ...]] = (0.5, 1.0, 1.5, 2.0, 3.0)
LAMS: Final[tuple[float, ...]] = (1.0, 3.0, 4.0, 6.0)
SEED: Final[int] = 0
N_PLAYERS: Final[int] = 10_000
SMOOTH_SD: Final[float] = 1.0


class Report:
    """Runs the simulations and prints them as tables."""

    def run(self) -> None:
        self._depth_table()
        self._sampling_table()
        self._qre_table()

    def _depth_table(self) -> None:
        table = Table(title="Classical CH: population mean vs tau")
        table.add_column("tau")
        table.add_column("population mean", justify="right")
        for tau, mean in DepthSweep(TAUS).run():
            table.add_row(f"{tau:.2f}", f"{mean:.2f}")
        console.print(table)

    def _sampling_table(self) -> None:
        game = TwoThirdsGame()
        rng = Random(SEED)
        ch = CognitiveHierarchy(game, Poisson(TAU), response=ArgMax())
        atomic = CHSampler(ch, rng)
        smooth = SmoothedSampler(atomic, SMOOTH_SD, game.lo, game.hi, rng)
        summarizer = Summarizer()

        table = Table(title=f"Individual choices, N = {N_PLAYERS}, tau = {TAU}")
        for col in ("model", "distinct", "modal value", "modal share", "mean"):
            table.add_column(col, justify="right")
        for name, sampler in (
            ("CH atomic", atomic),
            (f"CH + noise sd={SMOOTH_SD}", smooth),
        ):
            s = summarizer.summarize(sampler.draw(N_PLAYERS))
            table.add_row(
                name,
                str(s.distinct),
                f"{s.modal_value:.1f}",
                f"{s.modal_share:.3f}",
                f"{s.mean:.2f}",
            )
        console.print(table)

    def _qre_table(self) -> None:
        table = Table(title="Stag hunt: symmetric QRE roots vs lambda")
        table.add_column("lambda")
        table.add_column("count", justify="right")
        table.add_column("roots")
        for lam, roots in QREThresholdSweep(BimatrixGame.stag_hunt(), LAMS).run():
            table.add_row(
                f"{lam:.2f}",
                str(len(roots)),
                ", ".join(f"{p:.4f}" for p in roots),
            )
        console.print(table)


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
        for got, want in zip(xs, [50.0, 33.33, 26.67, 23.91]):
            assert got == pytest.approx(want, abs=GRID_TOL)

    def test_levels_decrease(self) -> None:
        xs = self._classical().level_choices()
        assert all(xs[k + 1] < xs[k] for k in range(4))

    def test_lam_zero_is_uniform_play(self) -> None:
        ch = CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=Logit(0.0))
        assert all(x == pytest.approx(50.0, abs=GRID_TOL) for x in ch.level_choices())

    def test_large_lam_recovers_argmax(self) -> None:
        hot = CognitiveHierarchy(TwoThirdsGame(), Poisson(TAU), response=Logit(1000.0))
        for a, b in zip(self._classical().level_choices(), hot.level_choices()):
            assert b == pytest.approx(a, abs=GRID_TOL)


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
        return CHSampler(ch, Random(seed))

    def test_ch_draws_only_level_values(self) -> None:
        sampler = self._ch_sampler()
        allowed = set(sampler.levels)
        assert all(x in allowed for x in sampler.draw(500))

    def test_ch_modal_share_is_level_one(self) -> None:
        # Level 1 has the largest Poisson mass (0.3347 at tau = 1.5).
        sampler = self._ch_sampler()
        s = Summarizer().summarize(sampler.draw(20_000))
        assert s.modal_value == pytest.approx(33.3, abs=0.1)
        assert s.modal_share == pytest.approx(0.335, abs=0.02)

    def test_smoothing_removes_atoms(self) -> None:
        game = TwoThirdsGame()
        rng = Random(SEED)
        atomic = CHSampler(
            CognitiveHierarchy(game, Poisson(TAU), response=ArgMax()), rng
        )
        smooth = SmoothedSampler(atomic, SMOOTH_SD, game.lo, game.hi, rng)
        summarizer = Summarizer()
        before = summarizer.summarize(atomic.draw(5_000))
        after = summarizer.summarize(smooth.draw(5_000))
        assert after.distinct > 10 * before.distinct
        assert after.modal_share < before.modal_share

    def test_seeded_sampling_is_reproducible(self) -> None:
        assert self._ch_sampler(7).draw(100) == self._ch_sampler(7).draw(100)

    def test_depth_sweep_is_decreasing_from_tau_one(self) -> None:
        means = [m for _, m in DepthSweep([1.0, 1.5, 2.0]).run()]
        assert means[0] > means[1] > means[2]

    def test_qre_sweep_counts(self) -> None:
        counts = {
            lam: len(roots)
            for lam, roots in QREThresholdSweep(
                BimatrixGame.stag_hunt(), [1.0, 4.0]
            ).run()
        }
        assert counts == {1.0: 1, 4.0: 3}
