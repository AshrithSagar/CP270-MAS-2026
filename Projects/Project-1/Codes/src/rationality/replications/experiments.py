"""Replication experiments. Run with `python -m rationality.replications [output-dir]`.

Each experiment reproduces the paper's own examples first (with the paper's reported numbers kept
next to ours as facts), then adds one extension that connects the paper to our earlier results.
"""
# src/rationality/replications/experiments.py

from collections.abc import Callable, Sequence
from typing import ClassVar, override

import numpy as np

from ..experiments.framework import DataTable, Experiment, ExperimentResult, Fact
from ..models import (
    BimatrixGame,
    Bisection,
    BlahutArimotoSolver,
    GameLibrary,
    NormalFormGame,
    RationalInattentionProblem,
    ResponseRule,
)
from .correlated_qre import CorrelatedQRE, JointData, LogitQREModel, ModelFitter, Slack
from .limit_qre import CompteGames, LimitPrecisionSearch, SymmetricGameSpec
from .optimistic_beliefs import (
    BranchFollower,
    CloneExperiment,
    EquilibriumPath,
    ExponentialMarginals,
    ParetoMarginals,
    SymmetricTwoActionCorrespondence,
    TwoByTwoSolver,
    UniformMarginals,
)
from .robust_inattention import (
    CorrelatedOptions,
    GeneralisedArimotoBlahut,
    RobustInattentionProblem,
    RobustUninformedChoice,
)
from .sampling_logit import (
    BirthDeathSelection,
    CoordinationGame,
    DeltaApproximation,
    LinearPopulationGame,
    LogitRule,
    MixedSamplingRule,
    SamplingAgents,
    SamplingBestResponse,
    SamplingLogitRule,
    TwoActionFixedPoints,
)
from .satisficing_equilibrium import (
    PaperGames,
    RandomGames,
    SatisficingAnalysis,
    TopKDynamic,
)


class MultiplicityThreshold:
    """Parameter at which a correspondence switches between having ≥ `count` points and fewer (bisection)."""

    @staticmethod
    def locate(
        size_at: Callable[[float], int], low: float, high: float, count: int = 3
    ) -> float:
        many_high = size_at(high) >= count
        if (size_at(low) >= count) == many_high:
            raise ValueError("No change in multiplicity on the interval.")
        return Bisection(60).root(
            lambda x: 1.0 if (size_at(x) >= count) == many_high else -1.0, low, high
        )


# ---------------------------------------------------------------------------------------------
class OptimisticBeliefsReplication(Experiment):
    """Gui and Taşkesen (2026): train/bus clones, the two 2×2 games, and the stag hunt as an extension."""

    PARETO_SHAPE = 1.5

    @property
    @override
    def title(self) -> str:
        return "SE-OB (Gui–Taşkesen 2026): clones, 2×2 games, stag hunt"

    def _rules(self) -> dict[str, Callable[[float], ResponseRule]]:
        return {
            "logit": lambda g: ExponentialMarginals(g),
            "uniform": lambda g: UniformMarginals(g),
            "pareto": lambda g: ParetoMarginals(g, self.PARETO_SHAPE),
        }

    def _paths(
        self, game: BimatrixGame, scales: Sequence[float]
    ) -> dict[str, EquilibriumPath]:
        follower = BranchFollower(TwoByTwoSolver(game, grid=801))
        return {
            name: follower.follow(make, scales) for name, make in self._rules().items()
        }

    @staticmethod
    def _path_table(name: str, paths: dict[str, EquilibriumPath]) -> DataTable:
        scales = paths["logit"].scales
        rows = []
        for i, gamma in enumerate(scales):
            row = [gamma]
            for key in ("logit", "uniform", "pareto"):
                point = paths[key].points[i]
                row += [point.row, point.col]
            rows.append(tuple(row))
        columns = (
            "gamma",
            "plogit",
            "qlogit",
            "puniform",
            "quniform",
            "ppareto",
            "qpareto",
        )
        return DataTable(name, columns, tuple(rows))

    @staticmethod
    def _first_boundary(path: EquilibriumPath) -> float:
        """Largest γ (first along the path) at which some probability is exactly 0 or 1."""
        for gamma, e in zip(path.scales, path.points, strict=True):
            if min(e.row, e.col, 1 - e.row, 1 - e.col) <= 1e-9:
                return gamma
        return float("nan")

    @override
    def run(self) -> ExperimentResult:
        facts: list[Fact] = []
        tables: list[DataTable] = []

        # Section 7.1: clones.
        clones = CloneExperiment()
        buses = np.unique(np.geomspace(1, 1000, 40).astype(int))
        rules = {k: make(1.0) for k, make in self._rules().items()}
        tables.append(
            DataTable(
                "seob_clones",
                ("K", "logit", "uniform", "closed", "pareto"),
                tuple(
                    (
                        float(k),
                        clones.train_share(rules["logit"], int(k)),
                        clones.train_share(rules["uniform"], int(k)),
                        clones.uniform_closed_form(1.0, int(k)),
                        clones.train_share(rules["pareto"], int(k)),
                    )
                    for k in buses
                ),
            )
        )
        gap = max(
            abs(
                clones.train_share(rules["uniform"], int(k))
                - clones.uniform_closed_form(1.0, int(k))
            )
            for k in buses
        )
        facts += [
            Fact("SeobTrainLogitK", clones.train_share(rules["logit"], 1000), 4),
            Fact("SeobTrainUniformK", clones.train_share(rules["uniform"], 1000), 4),
            Fact("SeobTrainParetoK", clones.train_share(rules["pareto"], 1000), 4),
            Fact.scientific("SeobClosedFormGap", max(gap, 1e-16), 1),
        ]

        # Section 7.2: the two 2×2 games, paths as γ decreases.
        game_one = BimatrixGame(
            np.array([[1.0, 0.0], [0.0, 0.5]]),
            np.array([[0.0, 0.03], [0.032, 0.0]]),
            label="SE-OB game 1",
        )
        game_two = BimatrixGame(
            np.array([[0.0, 1.0], [8 / 15, 0.0]]),
            np.array([[0.0, 2 / 15], [1.0, 0.0]]),
            label="SE-OB game 2",
        )
        nash_one = TwoByTwoSolver(game_one).equilibria(
            UniformMarginals(1e-7), UniformMarginals(1e-7)
        )
        facts += [
            Fact("SeobGameOneP", nash_one[0].row, 4),
            Fact("SeobGameOneQ", nash_one[0].col, 4),
        ]
        for name, game, scales in (
            ("seob_game1", game_one, np.geomspace(1.0, 1e-4, 90).tolist()),
            ("seob_game2", game_two, np.geomspace(3.0, 1e-3, 90).tolist()),
        ):
            paths = self._paths(game, scales)
            tables.append(self._path_table(name, paths))
            word = "One" if name.endswith("1") else "Two"
            for key, path in paths.items():
                end = path.points[-1]
                tag = key.capitalize()
                facts += [
                    Fact(f"SeobGame{word}{tag}EndP", end.row, 3),
                    Fact(f"SeobGame{word}{tag}EndQ", end.col, 3),
                ]
            boundary = self._first_boundary(paths["uniform"])
            name_b = f"SeobGame{word}UniformBoundary"
            facts.append(
                Fact(name_b, "never")
                if np.isnan(boundary)
                else Fact(name_b, boundary, 3)
            )

        # Extension: the stag hunt correspondence under each marginal family (precision λ = 1/γ).
        stag = SymmetricTwoActionCorrespondence(
            np.array([[4.0, 0.0], [3.0, 3.0]]), grid=2001
        )
        lambdas = np.linspace(0.05, 8.0, 160)
        for key, make in self._rules().items():
            rows = [
                (float(lam), p)
                for lam in lambdas
                for p in stag.equilibria(make(1.0 / lam))
            ]
            tables.append(
                DataTable(f"seob_stag_{key}", ("lambda", "pstag"), tuple(rows))
            )
            fold = MultiplicityThreshold.locate(
                lambda lam, make=make: len(stag.equilibria(make(1.0 / lam))), 0.2, 10.0
            )
            facts.append(Fact(f"SeobStagFold{key.capitalize()}", fold, 3))
        dropped = Bisection(60).root(
            lambda lam: (
                0.5
                - (
                    1.0
                    if stag.equilibria(UniformMarginals(1.0 / lam))[-1] <= 1e-9
                    else 0.0
                )
            ),
            0.05,
            0.9,
        )
        facts.append(Fact("SeobStagDropUniform", dropped, 3))
        return ExperimentResult(tables=tables, facts=facts)


# ---------------------------------------------------------------------------------------------
class LimitQREReplication(Experiment):
    """Compte (2025): limit precision and limit QRE in centipede, traveler's dilemma, 11–20; stag hunt."""

    CASES: ClassVar[tuple[tuple[str, SymmetricGameSpec, float, float], ...]] = (
        ("Cent", CompteGames.centipede(0.7), 0.002, 0.30),
        ("TdTen", CompteGames.travelers_dilemma(10.0), 0.002, 0.31),
        ("TdTwentyFive", CompteGames.travelers_dilemma(25.0), 0.001, 0.12),
        ("TdEighty", CompteGames.travelers_dilemma(80.0), 0.0005, 0.04),
        ("Eleven", CompteGames.money_request(), 0.005, float("nan")),
    )

    @property
    @override
    def title(self) -> str:
        return "Limit QRE (Compte 2025): centipede, traveler's dilemma, 11–20"

    @override
    def run(self) -> ExperimentResult:
        facts: list[Fact] = []
        tables: list[DataTable] = []
        for tag, spec, step, paper_beta in self.CASES:
            result = LimitPrecisionSearch(step, max_precision=5.0).run(spec.payoffs)
            p = result.strategy
            facts += [
                Fact(f"Compte{tag}Beta", result.precision, 3),
                Fact(f"Compte{tag}Mode", int(spec.actions[int(np.argmax(p))])),
                Fact(f"Compte{tag}Mean", float(p @ spec.actions), 1),
            ]
            if not np.isnan(paper_beta):
                at_paper = LimitPrecisionSearch(step, max_precision=paper_beta).run(
                    spec.payoffs
                )
                facts.append(
                    Fact(
                        f"Compte{tag}ModeAtPaperBeta",
                        int(spec.actions[int(np.argmax(at_paper.strategy))]),
                    )
                )
            tables.append(
                DataTable(
                    f"compte_{tag.lower()}",
                    ("action", "prob"),
                    tuple(
                        (float(a), float(x))
                        for a, x in zip(spec.actions, p, strict=True)
                    ),
                )
            )
            if tag == "Cent":
                tables.append(
                    DataTable(
                        "compte_cent_radius",
                        ("beta", "radius"),
                        tuple(
                            zip(result.path_precision, result.path_radius, strict=True)
                        ),
                    )
                )
            if tag == "Eleven":
                facts.append(Fact("CompteElevenMass", float(p[6:9].sum()), 2))

        stag = LimitPrecisionSearch(0.01, max_precision=20.0).run(
            CompteGames.stag_hunt().payoffs
        )
        facts += [
            Fact("CompteStagBarrier", "yes" if stag.barrier_found else "no"),
            Fact("CompteStagMaxRadius", max(stag.path_radius), 3),
            Fact("CompteStagSearched", stag.precision, 0),
        ]
        return ExperimentResult(tables=tables, facts=facts)


# ---------------------------------------------------------------------------------------------
class SatisficingReplication(Experiment):
    """Pradelski and Tarbush (2026): example games, random-game existence, top-k dynamics."""

    def __init__(self, seed: int = 20261205) -> None:
        self.seed = seed

    @property
    @override
    def title(self) -> str:
        return "Satisficing equilibrium (Pradelski–Tarbush 2026)"

    @staticmethod
    def _format(profiles: list[tuple[int, ...]]) -> str:
        return ", ".join(f"({a},{b})" for a, b in profiles)

    @override
    def run(self) -> ExperimentResult:
        rng = np.random.default_rng(self.seed)
        facts: list[Fact] = []
        tables: list[DataTable] = []

        examples = {
            "Eleven": PaperGames.money_request(),
            "Td": PaperGames.travelers_dilemma(),
            "Dozen": PaperGames.double_or_dozen(),
            "Halving": PaperGames.halving(),
        }
        for tag, game in examples.items():
            analysis = SatisficingAnalysis(game)
            for k, word in ((1, "One"), (2, "Two"), (3, "Three"), (4, "Four")):
                eq = game.labels(analysis.equilibria([k, k]))
                facts.append(Fact(f"Sat{tag}{word}Count", len(eq)))
                if len(eq) <= 9:
                    facts.append(
                        Fact(f"Sat{tag}{word}List", self._format(eq) or "none")
                    )

        # Random games, m = 2: pure Nash and one agent 2-satisficed.
        rows_two = []
        for n in range(2, 11):
            draws = [
                SatisficingAnalysis(RandomGames(n, 2).draw(rng)) for _ in range(2000)
            ]
            rows_two.append(
                (
                    float(n),
                    np.mean([a.exists([1] * n) for a in draws]),
                    np.mean([a.exists_single_relaxed(0) for a in draws]),
                    np.mean([a.exists_single_relaxed() for a in draws]),
                )
            )
        tables.append(
            DataTable("sat_random_m2", ("n", "nash", "fixed", "any"), tuple(rows_two))
        )

        # Random games, m = 3: (2,…,2)-SE, precision, and the top-k dynamic.
        rows_three = []
        for n in range(2, 8):
            draws = [
                SatisficingAnalysis(RandomGames(n, 3).draw(rng)) for _ in range(600)
            ]
            literal = [
                TopKDynamic(a, (2,) * n, inclusive_window=False).run(rng).satisficing
                for a in draws[:200]
            ]
            inclusive = [TopKDynamic(a, (2,) * n).run(rng) for a in draws[:200]]
            rows_three.append(
                (
                    float(n),
                    np.mean([a.exists([1] * n) for a in draws]),
                    np.mean([a.exists([2] * n) for a in draws]),
                    np.mean([a.precision([2] * n) for a in draws]),
                    np.mean(literal),
                    np.mean([o.satisficing for o in inclusive]),
                    np.mean([o.absorbed for o in inclusive]),
                )
            )
        tables.append(
            DataTable(
                "sat_random_m3",
                ("n", "nash", "two", "precision", "literal", "inclusive", "absorbed"),
                tuple(rows_three),
            )
        )
        facts += [
            Fact("SatNashLimit", 1 - np.exp(-1), 3),
            Fact("SatFixedLimit", 1 - np.exp(-2), 3),
            Fact("SatNashTen", rows_two[-1][1], 3),
            Fact("SatFixedTen", rows_two[-1][2], 3),
            Fact("SatAnyTen", rows_two[-1][3], 3),
            Fact("SatTwoSeven", rows_three[-1][2], 3),
            Fact("SatPrecisionSeven", rows_three[-1][3], 3),
            Fact("SatPrecisionSevenTheory", 1 - (2 / 3) ** 7, 3),
            Fact("SatLiteralTwo", rows_three[0][4], 3),
            Fact("SatLiteralSeven", rows_three[-1][4], 3),
            Fact("SatInclusiveTwo", rows_three[0][5], 3),
            Fact("SatInclusiveSeven", rows_three[-1][5], 3),
        ]
        return ExperimentResult(tables=tables, facts=facts)


# ---------------------------------------------------------------------------------------------
class SamplingLogitReplication(Experiment):
    """Osawa (2026): the rule L^{k,η}, SLE branches, Proposition 5, accuracy of the delta approximation."""

    SAMPLES: ClassVar[dict[int, str]] = {
        1: "One",
        2: "Two",
        3: "Three",
        5: "Five",
        20: "Twenty",
        50: "Fifty",
    }

    @property
    @override
    def title(self) -> str:
        return "Sampling logit equilibrium (Osawa 2026)"

    @override
    def run(self) -> ExperimentResult:
        game = CoordinationGame.matrix()
        xs = np.linspace(0.0, 1.0, 101)
        points = [np.array([x, 1 - x]) for x in xs]
        tables: list[DataTable] = []
        facts: list[Fact] = []

        # Figure 1A: k = 5, several η, plus BR^k. Figure 1B: η = 0.25, several k, plus P^η.
        etas = (0.05, 0.25, 1.0)
        best = SamplingBestResponse(game, 5)
        tables.append(
            DataTable(
                "sle_rule_k5",
                ("x", "br", *(f"eta{i}" for i in range(len(etas)))),
                tuple(
                    (
                        float(x),
                        float(best(z)[0]),
                        *(float(SamplingLogitRule(game, 5, e)(z)[0]) for e in etas),
                    )
                    for x, z in zip(xs, points, strict=True)
                ),
            )
        )
        ks = (1, 3, 10, 50)
        logit = LogitRule(game, 0.25)
        tables.append(
            DataTable(
                "sle_rule_eta",
                ("x", "logit", *(f"k{k}" for k in ks)),
                tuple(
                    (
                        float(x),
                        float(logit(z)[0]),
                        *(float(SamplingLogitRule(game, k, 0.25)(z)[0]) for k in ks),
                    )
                    for x, z in zip(xs, points, strict=True)
                ),
            )
        )

        # Figure 8: SLE against η for several k; Proposition 5.
        finder = TwoActionFixedPoints(2001)
        noise_grid = np.linspace(
            0.05, 1.0, 96
        )  # below ≈0.05, e^{-1/η} underflows the root test
        rows = []
        consistent = True
        for k in self.SAMPLES:
            counts = []
            for eta in noise_grid:
                roots = finder.find(SamplingLogitRule(game, k, float(eta)))
                counts.append(len(roots))
                rows += [(float(k), float(eta), r) for r in roots]
            unique_always = all(c == 1 for c in counts)
            consistent &= unique_always == CoordinationGame.unique_for_all_noise(k)
            if counts[0] >= 3:
                fold = MultiplicityThreshold.locate(
                    lambda e, k=k: len(finder.find(SamplingLogitRule(game, k, e))),
                    0.05,
                    1.0,
                )
                facts.append(Fact(f"SleFoldK{self.SAMPLES[k]}", fold, 3))
        for eta in noise_grid:
            rows += [
                (0.0, float(eta), r) for r in finder.find(LogitRule(game, float(eta)))
            ]
        logit_fold = MultiplicityThreshold.locate(
            lambda e: len(finder.find(LogitRule(game, e))), 0.05, 1.0
        )
        facts.append(Fact("SleFoldLogit", logit_fold, 3))
        tables.append(DataTable("sle_branches", ("k", "eta", "x"), tuple(rows)))
        facts.append(Fact("SlePropFiveHolds", "yes" if consistent else "no"))

        # Theorem 1: sup-norm error of L̃ (and of plain logit) against the exact rule, η = 0.5.
        interior = [np.array([x, 1 - x]) for x in np.linspace(0.001, 0.999, 300)]
        error_rows = []
        for k in (2, 4, 8, 16, 32, 64, 128):
            exact = SamplingLogitRule(game, k, 0.5)
            delta = DeltaApproximation(game, k, 0.5)
            plain = LogitRule(game, 0.5)
            error_rows.append(
                (
                    float(k),
                    max(abs(exact(z)[0] - delta(z)[0]) for z in interior),
                    max(abs(exact(z)[0] - plain(z)[0]) for z in interior),
                )
            )
        tables.append(
            DataTable("sle_error", ("k", "delta", "logit"), tuple(error_rows))
        )
        ks_arr = np.log([r[0] for r in error_rows[3:]])
        slope_delta = float(
            np.polyfit(ks_arr, np.log([r[1] for r in error_rows[3:]]), 1)[0]
        )
        slope_logit = float(
            np.polyfit(ks_arr, np.log([r[2] for r in error_rows[3:]]), 1)[0]
        )
        facts += [
            Fact("SleSlopeDelta", slope_delta, 2),
            Fact("SleSlopeLogit", slope_logit, 2),
        ]

        # Figure 2: variance premium shape σ̂₁ = 2kη² v̂₁.
        sigma_etas = (0.25, 0.5, 1.0)
        tables.append(
            DataTable(
                "sle_variance",
                ("x", *(f"eta{i}" for i in range(len(sigma_etas)))),
                tuple(
                    (
                        float(x),
                        *(
                            float(DeltaApproximation(game, 10, e).variance_term(z)[0])
                            for e in sigma_etas
                        ),
                    )
                    for x, z in zip(xs[1:-1], points[1:-1], strict=True)
                ),
            )
        )
        return ExperimentResult(tables=tables, facts=facts)


# ---------------------------------------------------------------------------------------------
class SamplingStagHunt(Experiment):
    """Extension of Osawa (2026) to the stag hunt: how sample size k moves the cooperation threshold."""

    STAG: ClassVar[np.ndarray] = np.array([[4.0, 0.0], [3.0, 3.0]])
    SAMPLES: ClassVar[dict[int, str]] = {
        2: "Two",
        4: "Four",
        5: "Five",
        10: "Ten",
        20: "Twenty",
        50: "Fifty",
    }

    def __init__(self, max_precision: float = 12.0, step: float = 0.1) -> None:
        self.max_precision = max_precision
        self.step = step

    @property
    @override
    def title(self) -> str:
        return "SLE in the stag hunt: sample size and the cooperation threshold"

    def _rule(self, k: int, precision: float) -> SamplingLogitRule | LogitRule:
        game = LinearPopulationGame(self.STAG)
        return (
            LogitRule(game, 1.0 / precision)
            if k == 0
            else SamplingLogitRule(game, k, 1.0 / precision)
        )

    @override
    def run(self) -> ExperimentResult:
        finder = TwoActionFixedPoints(2001)
        grid = np.arange(0.2, self.max_precision + 1e-9, self.step)
        rows: list[tuple[float, float, float]] = []
        facts: list[Fact] = []
        for k in (0, *self.SAMPLES):
            for lam in grid:
                stable = self._stable(k, float(lam), finder)
                rows.append((float(k), float(lam), stable))
            label = "Logit" if k == 0 else self.SAMPLES[k]
            count = lambda lam, k=k: len(finder.find(self._rule(k, lam)))
            if count(40.0) >= 3:
                facts.append(
                    Fact(
                        f"SleStagFold{label}",
                        MultiplicityThreshold.locate(count, 0.5, 40.0),
                        2,
                    )
                )
            else:
                facts.append(Fact(f"SleStagFold{label}", "never"))
        return ExperimentResult(
            tables=[DataTable("sle_stag", ("k", "lambda", "pstag"), tuple(rows))],
            facts=facts,
        )

    def _stable(self, k: int, precision: float, finder: TwoActionFixedPoints) -> float:
        """Highest fixed point whose map has slope below one (a stable rest point)."""
        rule = self._rule(k, precision)
        shift = lambda s: float(rule(np.array([s, 1.0 - s]))[0])
        for root in sorted(finder.find(rule), reverse=True):
            h = 1e-6
            low, high = max(root - h, 0.0), min(root + h, 1.0)
            if (shift(high) - shift(low)) / (high - low) < 1.0:
                return root
        return float("nan")


# ---------------------------------------------------------------------------------------------
class SamplingStagHuntAgents(Experiment):
    """Proposition 5 in the stag hunt, checked on the response curve and with simulated agents."""

    STAG: ClassVar[np.ndarray] = np.array([[4.0, 0.0], [3.0, 3.0]])

    def __init__(self, precision: float = 10.0, periods: int = 300) -> None:
        self.precision = precision
        self.periods = periods
        self.game = LinearPopulationGame(self.STAG)

    @property
    @override
    def title(self) -> str:
        return "SLE stag hunt: Proposition 5 and agent simulation"

    def _rule(self, k: int) -> SamplingLogitRule:
        return SamplingLogitRule(self.game, k, 1.0 / self.precision)

    def _uniqueness(
        self, finder: TwoActionFixedPoints
    ) -> list[tuple[float, float, float]]:
        """For k = 1..8: theory says unique iff 3 >= k - 1; count SLE over a precision grid.

        The grid stops at λ = 20: beyond that, logit probabilities round to exactly 0 or 1 in
        floating point and spurious roots appear at the pure states, which are never SLE.
        """
        rows = []
        for k in range(1, 9):
            most = max(
                len(finder.find(SamplingLogitRule(self.game, k, 1.0 / lam)))
                for lam in np.linspace(0.5, 20.0, 79)
            )
            rows.append((float(k), float(3.0 >= k - 1), float(most)))
        return rows

    @override
    def run(self) -> ExperimentResult:
        finder = TwoActionFixedPoints(2001)
        grid = np.linspace(0.0, 1.0, 201)
        sizes = (2, 3, 4, 5, 10)
        response = tuple(
            (
                float(x),
                *(float(self._rule(k)(np.array([x, 1.0 - x]))[0]) for k in sizes),
            )
            for x in grid
        )
        runs = {
            "ktwo": (2, 0.95),
            "kthree": (3, 0.95),
            "kfour": (4, 0.95),
            "kfive": (5, 0.95),
            "kfivelow": (5, 0.90),
            "kten": (10, 0.95),
        }
        paths = {
            name: SamplingAgents(self.game, k, 1.0 / self.precision).path(
                np.array([start, 1.0 - start]), self.periods, seed=1
            )[:, 0]
            for name, (k, start) in runs.items()
        }
        path_rows = tuple(
            (float(t), *(float(paths[name][t]) for name in runs))
            for t in range(self.periods + 1)
        )
        uniqueness = self._uniqueness(finder)
        agrees = all((u == 1.0) == (m == 1.0) for _, u, m in uniqueness)
        middle = sorted(finder.find(self._rule(5)))[1]
        return ExperimentResult(
            tables=[
                DataTable(
                    "sle_stag_response", ("x", *(f"k{k}" for k in sizes)), response
                ),
                DataTable("sle_stag_agents", ("t", *runs), path_rows),
                DataTable(
                    "sle_stag_unique", ("k", "theory", "count"), tuple(uniqueness)
                ),
            ],
            facts=[
                Fact("SleAgentPrecision", self.precision, 0),
                Fact("SleAgentMiddleFive", middle, 3),
                Fact("SleAgentEndTwo", float(paths["ktwo"][-50:].mean()), 2),
                Fact("SleAgentEndThree", float(paths["kthree"][-50:].mean()), 2),
                Fact("SleAgentEndFour", float(paths["kfour"][-50:].mean()), 2),
                Fact("SleAgentEndFive", float(paths["kfive"][-50:].mean()), 2),
                Fact("SleAgentEndFiveLow", float(paths["kfivelow"][-50:].mean()), 2),
                Fact("SleAgentEndTen", float(paths["kten"][-50:].mean()), 2),
                Fact("SlePropFiveAgrees", "yes" if agrees else "no"),
            ],
        )


# ---------------------------------------------------------------------------------------------
class SamplingStagHuntBasins(Experiment):
    """Stag hunt with k >= 5: which starting shares lead to cooperation, in theory and with agents."""

    STAG: ClassVar[np.ndarray] = np.array([[4.0, 0.0], [3.0, 3.0]])
    SAMPLES: ClassVar[tuple[int, ...]] = (5, 6, 8, 10, 20)
    LABELS: ClassVar[dict[int, str]] = {
        5: "Five",
        6: "Six",
        8: "Eight",
        10: "Ten",
        20: "Twenty",
        50: "Fifty",
    }

    def __init__(self, precision: float = 10.0, periods: int = 300) -> None:
        self.precision, self.periods = precision, periods
        self.game = LinearPopulationGame(self.STAG)
        self.finder = TwoActionFixedPoints(4001)

    @property
    @override
    def title(self) -> str:
        return "SLE stag hunt, k >= 5: basins of cooperation"

    def _rule(self, k: int, precision: float) -> SamplingLogitRule | LogitRule:
        noise = 1.0 / precision
        return (
            LogitRule(self.game, noise)
            if k == 0
            else SamplingLogitRule(self.game, k, noise)
        )

    def tipping_point(self, k: int, precision: float) -> float:
        """The unstable middle SLE (nan if there is only one SLE)."""
        roots = sorted(self.finder.find(self._rule(k, precision)))
        return roots[1] if len(roots) >= 3 else float("nan")

    @override
    def run(self) -> ExperimentResult:
        starts = np.round(np.arange(0.80, 0.995, 0.01), 2)
        grid_rows, agree, total = [], 0, 0
        for k in self.SAMPLES:
            tip = self.tipping_point(k, self.precision)
            agents = SamplingAgents(self.game, k, 1.0 / self.precision)
            for start in starts:
                final = float(
                    agents.path(np.array([start, 1.0 - start]), self.periods, seed=7)[
                        -50:, 0
                    ].mean()
                )
                cooperative = final > 0.5
                grid_rows.append((float(k), float(start), final, float(cooperative)))
                if abs(start - tip) > 0.01:
                    total += 1
                    agree += int(cooperative == (start > tip))
        tips = tuple(
            (float(k), self.tipping_point(k, self.precision)) for k in self.SAMPLES
        )
        precisions = np.arange(3.0, 20.01, 0.25)
        tip_rows = tuple(
            (
                float(lam),
                *(self.tipping_point(k, float(lam)) for k in (5, 10, 20, 50, 0)),
            )
            for lam in precisions
        )
        facts = [
            Fact(f"BasinTip{self.LABELS[k]}", tip, 3)
            for k, tip in ((int(k), t) for k, t in tips)
        ]
        facts += [
            Fact("BasinPrecision", self.precision, 0),
            Fact("BasinAgree", agree),
            Fact("BasinTotal", total),
            Fact("BasinTipFiveAtTwenty", self.tipping_point(5, 20.0), 3),
            Fact("BasinTipLogitAtTwenty", self.tipping_point(0, 20.0), 3),
        ]
        return ExperimentResult(
            tables=[
                DataTable(
                    "basin_grid", ("k", "start", "final", "coop"), tuple(grid_rows)
                ),
                DataTable("basin_tips", ("k", "tip"), tips),
                DataTable(
                    "basin_tip_lambda",
                    ("lambda", "k5", "k10", "k20", "k50", "logit"),
                    tip_rows,
                ),
            ],
            facts=facts,
        )


# ---------------------------------------------------------------------------------------------
class SamplingStagHuntExtensions(Experiment):
    """Stag hunt SLE: mixed sample sizes, and long-run selection in small populations."""

    STAG: ClassVar[np.ndarray] = np.array([[4.0, 0.0], [3.0, 3.0]])
    LABELS: ClassVar[dict[int, str]] = {0: "Logit", 5: "Five", 10: "Ten", 20: "Twenty"}

    def __init__(self, precision: float = 10.0, small_sample: int = 3) -> None:
        self.precision, self.small_sample = precision, small_sample
        self.game = LinearPopulationGame(self.STAG)
        self.finder = TwoActionFixedPoints(4001)

    @property
    @override
    def title(self) -> str:
        return "SLE stag hunt: mixed sample sizes and long-run selection"

    def _rule(self, k: int) -> SamplingLogitRule | LogitRule:
        noise = 1.0 / self.precision
        return (
            LogitRule(self.game, noise)
            if k == 0
            else SamplingLogitRule(self.game, k, noise)
        )

    def critical_share(self, large: int) -> float:
        """Largest share of small-sample agents for which cooperation is still an equilibrium."""
        small, big = self._rule(self.small_sample), self._rule(large)

        def cooperative(q: float) -> bool:
            mixed = MixedSamplingRule((small, big), (q, 1.0 - q))
            return len(self.finder.find(mixed)) >= 3

        low, high = 0.0, 1.0
        for _ in range(30):
            middle = (low + high) / 2
            low, high = (middle, high) if cooperative(middle) else (low, middle)
        return low

    @override
    def run(self) -> ExperimentResult:
        facts: list[Fact] = [
            Fact("ExtPrecision", self.precision, 0),
            Fact("ExtSmallSample", self.small_sample),
        ]
        for large in (10, 20):
            facts.append(
                Fact(f"MixShare{self.LABELS[large]}", self.critical_share(large), 2)
            )
        rows = []
        for k in (5, 10, 0):
            for agents in (10, 20, 50, 100):
                ratio = BirthDeathSelection(self._rule(k), agents).log10_time_ratio()
                rows.append((float(k), float(agents), ratio))
                if agents == 10:
                    facts.append(Fact(f"LongRun{self.LABELS[k]}", ratio, 0))
        return ExperimentResult(
            tables=[DataTable("longrun", ("k", "agents", "log10ratio"), tuple(rows))],
            facts=facts,
        )


# ---------------------------------------------------------------------------------------------
class RobustInattentionReplication(Experiment):
    """Hansen, Miao and Xing (2025): Section 5 figures, plus robustness in our safe-option problem."""

    @property
    @override
    def title(self) -> str:
        return "Robust rational inattention (Hansen–Miao–Xing 2025)"

    @staticmethod
    def _threshold_no_information(r: float) -> float:
        """λ = ∞: option 3 enters against option 1 when π₁/π₂ > (u₁(x₂) − u₃(x₂))/(u₃(x₁) − u₁(x₁)),
        with the worst case π ∝ π̂ e^{−u₁/θ}: θ* = (u₁(x₂) − u₁(x₁)) / log(ratio)."""
        u = CorrelatedOptions(r).utilities()
        ratio = (u[0, 1] - u[2, 1]) / (u[2, 0] - u[0, 0])
        return float((u[0, 1] - u[0, 0]) / np.log(ratio))

    @override
    def run(self) -> ExperimentResult:
        facts: list[Fact] = []
        tables: list[DataTable] = []
        baseline = CorrelatedOptions.baseline()
        uninformed = RobustUninformedChoice()

        # Figure 1: λ = ∞, risk neutral, r = 7 and 7.5.
        thetas = np.geomspace(0.5, 200.0, 60)
        for r, tag in ((7.0, "Seven"), (7.5, "SevenHalf")):
            values = CorrelatedOptions(r).utilities()
            rows = []
            for theta in thetas:
                p, prior = uninformed.solve(baseline, values, float(theta))
                rows.append((float(theta), *map(float, p), float(prior[0])))
            tables.append(
                DataTable(
                    f"rri_uninformed_{tag.lower()}",
                    ("theta", "p1", "p2", "p3", "prior1"),
                    tuple(rows),
                )
            )
            numeric = Bisection(60).root(
                lambda th, values=values: (
                    uninformed.solve(baseline, values, th)[0][2] - 1e-7
                ),
                1.0,
                200.0,
            )
            facts += [
                Fact(f"RriThreshold{tag}", numeric, 2),
                Fact(f"RriThresholdClosed{tag}", self._threshold_no_information(r), 2),
                Fact(f"RriMaxOptionTwo{tag}", max(row[2] for row in rows), 3),
            ]

        # Figure 2: λ = 10, risk neutral, r = 7, θ varies.
        solver = GeneralisedArimotoBlahut()
        values = CorrelatedOptions(7.0).utilities()
        rows = []
        for theta in [*np.geomspace(0.2, 200.0, 40), np.inf]:
            sol = solver.solve(
                RobustInattentionProblem(baseline, values, 10.0, float(theta))
            )
            rows.append(
                (
                    min(float(theta), 1e4),
                    *map(float, sol.marginal),
                    float(sol.worst_prior[0]),
                    sol.mutual_information,
                )
            )
        tables.append(
            DataTable(
                "rri_attention",
                ("theta", "q1", "q2", "q3", "prior1", "info"),
                tuple(rows),
            )
        )
        facts += [
            Fact("RriQTwoStandard", rows[-1][2], 3),
            Fact("RriQTwoRobust", rows[0][2], 3),
            Fact("RriPriorRobust", rows[0][4], 3),
            Fact("RriInfoMin", min(r[5] for r in rows), 3),
            Fact("RriInfoMax", max(r[5] for r in rows), 3),
        ]

        # Figure 3: λ = 10, θ = ∞, r = 7, curvature γ varies.
        rows = []
        for g in np.linspace(0.0, 0.8, 81):
            sol = solver.solve(
                RobustInattentionProblem(
                    baseline, CorrelatedOptions(7.0, float(g)).utilities(), 10.0, np.inf
                )
            )
            rows.append((float(g), *map(float, sol.marginal), sol.mutual_information))
        tables.append(
            DataTable("rri_curvature", ("gamma", "q1", "q2", "q3", "info"), tuple(rows))
        )
        option_two_gone = next(r[0] for r in rows if r[2] < 1e-6)
        option_three_in = next(r[0] for r in rows if r[3] > 1e-6)
        only_three = next(r[0] for r in rows if r[3] > 1 - 1e-6)
        facts += [
            Fact("RriCurvTwoGone", option_two_gone, 2),
            Fact("RriCurvThreeIn", option_three_in, 2),
            Fact("RriCurvOnlyThree", only_three, 2),
        ]

        # Extension: our safe-option problem with an asymmetric baseline prior (0.7, 0.3).
        safe_values = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.6]])
        prior = np.array([0.7, 0.3])
        costs = np.geomspace(0.1, 20.0, 40)
        robustness = (np.inf, 2.0, 1.0, 0.5)
        rows = []
        for mu in costs:
            row = [float(mu)]
            for theta in robustness:
                sol = solver.solve(
                    RobustInattentionProblem(prior, safe_values, float(mu), theta)
                )
                row.append(float(sol.marginal[2]))
            rows.append(tuple(row))
        tables.append(
            DataTable(
                "rri_safe",
                ("mu", "standard", "theta2", "theta1", "thetahalf"),
                tuple(rows),
            )
        )
        facts.append(Fact("RriSafeStandardMax", max(r[1] for r in rows), 3))
        stop_learning = Bisection(40).root(
            lambda mu: (
                BlahutArimotoSolver(tolerance=1e-10, max_iterations=50_000)
                .solve(RationalInattentionProblem(prior, safe_values, mu))
                .marginal[1]
                - 1e-6
            ),
            0.5,
            5.0,
        )
        facts.append(Fact("RriStandardStopsLearning", stop_learning, 3))
        loose = GeneralisedArimotoBlahut(
            max_iterations=20_000, min_step=0.25, strict=False
        )
        for column, (theta, tag) in zip(
            (2, 3, 4), ((2.0, "Two"), (1.0, "One"), (0.5, "Half")), strict=True
        ):
            entry = Bisection(40).root(
                lambda mu, theta=theta: (
                    loose.solve(
                        RobustInattentionProblem(prior, safe_values, mu, theta)
                    ).marginal[2]
                    - 1e-7
                ),
                0.1,
                20.0,
            )
            facts += [
                Fact(f"RriSafeEntry{tag}", entry, 3),
                Fact(f"RriSafeLarge{tag}", rows[-1][column], 2),
            ]
        return ExperimentResult(tables=tables, facts=facts)


# ---------------------------------------------------------------------------------------------
class CorrelatedQREReplication(Experiment):
    """Zhao, Jain and Subramanian (2026): CQRE in three 2×2 games, and QRE/CQRE cross-fits."""

    def __init__(
        self, seed: int = 20261206, replications: int = 10, sample: int = 500
    ) -> None:
        self.seed, self.replications, self.sample = seed, replications, sample

    @property
    @override
    def title(self) -> str:
        return "Correlated QRE (Zhao–Jain–Subramanian 2026)"

    @staticmethod
    def games() -> dict[str, BimatrixGame]:
        return {
            "Stag": GameLibrary.stag_hunt(),
            "Pennies": GameLibrary.asymmetric_pennies(),
            "Chicken": BimatrixGame.symmetric(
                np.array([[6.0, 2.0], [7.0, 0.0]]), "chicken"
            ),
        }

    @override
    def run(self) -> ExperimentResult:
        rng = np.random.default_rng(self.seed)
        facts: list[Fact] = []
        tables: list[DataTable] = []
        fitter = ModelFitter()

        # CQRE along the common slack ε in each game: γ = 0 is the max-entropy CE.
        slacks = np.linspace(0.0, 1.0, 41)
        for tag, game in self.games().items():
            cqre = CorrelatedQRE(NormalFormGame.from_bimatrix(game.row, game.col))
            rows = []
            for eps in slacks:
                joint = cqre.joint(Slack.COMMON, [float(eps)])
                rows.append(
                    (
                        float(eps),
                        *map(float, joint.ravel()),
                        cqre.mutual_information(joint),
                    )
                )
            tables.append(
                DataTable(
                    f"cqre_path_{tag.lower()}",
                    ("eps", "r11", "r12", "r21", "r22", "info"),
                    tuple(rows),
                )
            )
            ce = cqre.joint(Slack.COMMON, [0.0])
            facts += [
                Fact(f"CqreCe{tag}", ", ".join(f"{x:.3f}" for x in ce.ravel())),
                Fact(f"CqreCeInfo{tag}", cqre.mutual_information(ce), 3),
                Fact.scientific(
                    f"CqreCeViolation{tag}", max(cqre.violation(ce), 1e-16), 1
                ),
            ]

        # Cross-fits: data from QRE (λ = 1) or from CQRE (common ε = 0.1); fit QRE, CQRE-c, CQRE-pa.
        rows = []
        for index, (tag, game) in enumerate(self.games().items()):
            cqre = CorrelatedQRE(NormalFormGame.from_bimatrix(game.row, game.col))
            qre = LogitQREModel(game)
            for source, truth in (
                ("qre", qre.joint(1.0)),
                ("cqre", cqre.joint(Slack.COMMON, [0.1])),
            ):
                fresh = JointData(truth * 1e6)  # population, for out-of-sample KL
                scores = np.zeros((self.replications, 6))
                for rep in range(self.replications):
                    data = JointData.sample(truth, self.sample, rng)
                    fits = (
                        fitter.fit_qre(qre, data),
                        fitter.fit_cqre(cqre, Slack.COMMON, data),
                        fitter.fit_cqre(cqre, Slack.PER_ACTION, data),
                    )
                    scores[rep] = [f.kl for f in fits] + [
                        fresh.kl_to(f.joint) for f in fits
                    ]
                mean = scores.mean(axis=0)
                rows.append(
                    (float(index), 0.0 if source == "qre" else 1.0, *map(float, mean))
                )
                word = "Q" if source == "qre" else "C"
                facts += [
                    Fact(f"CqreFit{tag}{word}OutQre", mean[3], 3),
                    Fact(f"CqreFit{tag}{word}OutCommon", mean[4], 3),
                    Fact(f"CqreFit{tag}{word}OutAction", mean[5], 3),
                    Fact(f"CqreFit{tag}{word}InAction", mean[2], 3),
                ]
        tables.append(
            DataTable(
                "cqre_fits",
                (
                    "game",
                    "source",
                    "inqre",
                    "incommon",
                    "inaction",
                    "outqre",
                    "outcommon",
                    "outaction",
                ),
                tuple(rows),
            )
        )
        facts += [Fact("CqreReps", self.replications), Fact("CqreSample", self.sample)]
        return ExperimentResult(tables=tables, facts=facts)


class ReplicationCatalogue:
    @staticmethod
    def all() -> list[Experiment]:
        return [
            OptimisticBeliefsReplication(),
            LimitQREReplication(),
            SatisficingReplication(),
            SamplingLogitReplication(),
            SamplingStagHunt(),
            SamplingStagHuntAgents(),
            SamplingStagHuntBasins(),
            SamplingStagHuntExtensions(),
            RobustInattentionReplication(),
            CorrelatedQREReplication(),
        ]
