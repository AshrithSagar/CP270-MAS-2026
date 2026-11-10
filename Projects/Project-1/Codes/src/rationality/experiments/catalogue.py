"""The experiments reported in Report/main.tex."""
# src/rationality/experiments/catalogue.py

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, log
from typing import override

import numpy as np

from ..models import (
    BeautyContest,
    BestResponse,
    BlahutArimotoSolver,
    BoltzmannQLearning,
    CHChoiceModel,
    CognitiveHierarchy,
    GameLibrary,
    Generator,
    LevelK,
    LogitBenchmark,
    LogitQRESolver,
    LogitResponse,
    ModelRecoveryStudy,
    ParameterRange,
    PoissonLevels,
    QRECorrespondenceTracer,
    QREChoiceModel,
    RationalInattentionProblem,
    Simplex,
    SmoothFictitiousPlay,
    TabulatedChoiceModel,
)
from ..models.simplex import Vector
from .framework import DataTable, Experiment, ExperimentResult, Fact


@dataclass(frozen=True)
class Bisection:
    """Root of a monotone scalar function on [low, high]."""

    iterations: int = 200

    def root(self, fn: Callable[[float], float], low: float, high: float) -> float:
        f_low = fn(low)
        if f_low * fn(high) > 0.0:
            raise ValueError("Bisection needs a sign change on the interval.")
        for _ in range(self.iterations):
            mid = 0.5 * (low + high)
            f_mid = fn(mid)
            if f_low * f_mid <= 0.0:
                high = mid
            else:
                low, f_low = mid, f_mid
        return 0.5 * (low + high)


class StagHuntCorrespondence(Experiment):
    """QRE correspondence of the stag hunt: principal branch, the second branch, and its fold."""

    def __init__(self, max_precision: float = 8.0) -> None:
        self.max_precision = max_precision

    @property
    @override
    def title(self) -> str:
        return "Stag hunt: QRE correspondence and fold"

    @override
    def run(self) -> ExperimentResult:
        game = GameLibrary.stag_hunt()
        correspondence = QRECorrespondenceTracer(game).trace(self.max_precision)
        principal = DataTable(
            "stag_principal",
            ("lambda", "pstag"),
            tuple(
                (p.precision, float(p.profile[0][0]))
                for p in correspondence.principal.points
            ),
        )
        others = [
            DataTable(
                f"stag_branch{chr(ord('a') + i)}",
                ("lambda", "pstag"),
                tuple((p.precision, float(p.profile[0][0])) for p in b.points),
            )
            for i, b in enumerate(correspondence.others)
        ]
        (fold,) = correspondence.folds
        at_six = LogitQRESolver(game).all_equilibria(6.0)
        return ExperimentResult(
            tables=[principal, *others],
            facts=[
                Fact("FoldLambda", fold.precision, 4),
                Fact("FoldStag", float(fold.profile[0][0]), 4),
                Fact("StagQREsAtSix", len(at_six)),
                Fact("StagAtSixLow", float(at_six[0].profile[0][0]), 4),
                Fact("StagAtSixMid", float(at_six[1].profile[0][0]), 4),
                Fact("StagAtSixHigh", float(at_six[2].profile[0][0]), 4),
                Fact("StagBranches", 1 + len(correspondence.others)),
            ],
        )


class BeautyContestPredictions(Experiment):
    """Level-k, CH, quantal CH and QRE in the 2/3 beauty contest on the grid {0, ..., 100}."""

    def __init__(self, tau: float = 1.5, ch_precision: float = 0.05) -> None:
        self.tau, self.ch_precision = tau, ch_precision
        self.game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))

    @property
    @override
    def title(self) -> str:
        return "Beauty contest: CH, quantal CH and QRE"

    def _ch(self, tau: float, quantal: bool) -> Vector:
        response = LogitResponse(self.ch_precision) if quantal else BestResponse()
        return CognitiveHierarchy(
            self.game, PoissonLevels(tau), response, max_level=15
        ).aggregate()

    @override
    def run(self) -> ExperimentResult:
        game = self.game
        taus = np.linspace(0.0, 4.0, 41)
        ch_means = tuple(
            (float(t), game.mean(self._ch(t, False)), game.mean(self._ch(t, True)))
            for t in taus
        )
        qre_model = QREChoiceModel(game, ParameterRange(1e-4, 1.0, log_scale=True))
        lambdas = np.geomspace(1e-4, 1.0, 41)
        qre_means = tuple(
            (float(lam), game.mean(qre_model.predict(float(lam)))) for lam in lambdas
        )

        quantal = self._ch(self.tau, True)
        target_mean = game.mean(quantal)
        log_lam = Bisection(80).root(
            lambda z: game.mean(qre_model.predict(exp(z))) - target_mean,
            log(1e-4),
            log(1.0),
        )
        matched = qre_model.predict(exp(log_lam))
        exact = self._ch(self.tau, False)
        distribution = tuple(
            (float(x), float(a), float(b), float(c))
            for x, a, b, c in zip(game.grid, exact, quantal, matched, strict=True)
        )
        modes = [
            int(game.grid[np.argmax(s)])
            for s in LevelK(game, PoissonLevels(1.0), max_level=4).level_strategies()[
                1:
            ]
        ]
        ch_levels = CognitiveHierarchy(
            game, PoissonLevels(self.tau), BestResponse(), max_level=4
        ).level_strategies()[1:]
        ch_choices = [int(game.grid[np.argmax(s)]) for s in ch_levels]
        return ExperimentResult(
            tables=[
                DataTable("bc_ch_mean", ("tau", "ch", "qch"), ch_means),
                DataTable("bc_qre_mean", ("lambda", "qre"), qre_means),
                DataTable("bc_dist", ("x", "ch", "qch", "qre"), distribution),
            ],
            facts=[
                Fact("BcTau", self.tau, 1),
                Fact("BcChPrecision", self.ch_precision, 2),
                Fact("BcChMean", game.mean(exact), 1),
                Fact("BcQchMean", target_mean, 1),
                Fact.scientific("BcQreMatchLambda", exp(log_lam)),
                Fact("BcLevelModes", ", ".join(str(m) for m in modes)),
                Fact("BcChLevelChoices", ", ".join(str(m) for m in ch_choices)),
                Fact("BcQreMode", int(game.grid[np.argmax(matched)])),
            ],
        )


class InattentionVersusLogit(Experiment):
    """Two risky actions (pay 1 in their own state) and one safe action; rational inattention vs logit."""

    SAFE: float = 0.6

    @property
    @override
    def title(self) -> str:
        return "Rational inattention vs logit: consideration sets"

    def problem(self, cost: float) -> RationalInattentionProblem:
        values = np.array([[1.0, 0.0], [0.0, 1.0], [self.SAFE, self.SAFE]])
        return RationalInattentionProblem(np.array([0.5, 0.5]), values, cost)

    @override
    def run(self) -> ExperimentResult:
        solver, logit = BlahutArimotoSolver(), LogitBenchmark()
        rows = []
        for cost in np.geomspace(0.05, 3.0, 80):
            problem = self.problem(float(cost))
            solution = solver.solve(
                problem, initial=Simplex.normalise(np.array([1.0, 1.0, 1.0]))
            )
            rows.append(
                (
                    float(cost),
                    float(solution.marginal[2]),
                    float(logit.marginal(problem)[2]),
                    solution.mutual_information,
                )
            )
        # Closed form: the safe action is used iff e^{s/μ} > (e^{1/μ} + 1)/2 (compare the two corner solutions).
        threshold = Bisection().root(
            lambda m: exp(self.SAFE / m) - 0.5 * (exp(1.0 / m) + 1.0), 0.05, 3.0
        )
        below = solver.solve(self.problem(0.9 * threshold))
        above = solver.solve(self.problem(1.1 * threshold))
        return ExperimentResult(
            tables=[DataTable("ri_safe", ("mu", "ri", "logit", "info"), tuple(rows))],
            facts=[
                Fact("RiSafeValue", self.SAFE, 1),
                Fact("RiThreshold", threshold, 3),
                Fact("RiSafeBelow", float(below.marginal[2]), 4),
                Fact("RiSafeAbove", float(above.marginal[2]), 4),
                Fact(
                    "LogitSafeAtThreshold",
                    float(logit.marginal(self.problem(threshold))[2]),
                    2,
                ),
            ],
        )


class LearningToQRE(Experiment):
    """Smooth fictitious play and Boltzmann Q-learning converge to logit QRE."""

    def __init__(self, precision: float = 2.0, stag_precision: float = 5.0) -> None:
        self.precision, self.stag_precision = precision, stag_precision

    @property
    @override
    def title(self) -> str:
        return "Learning dynamics converge to QRE"

    @override
    def run(self) -> ExperimentResult:
        game = GameLibrary.asymmetric_pennies()
        target = LogitQRESolver(game).solve(self.precision)
        assert target is not None
        steps = 20000
        sfp = (
            SmoothFictitiousPlay(game, self.precision)
            .run(steps)
            .distances_to(target.profile)
        )
        qlearn = (
            BoltzmannQLearning(game, self.precision, learning_rate=0.05)
            .run(steps)
            .distances_to(target.profile)
        )
        sample = np.unique(np.geomspace(1, steps, 60).astype(int)) - 1
        rows = tuple((float(t + 1), sfp[t], max(qlearn[t], 1e-16)) for t in sample)

        stag = GameLibrary.stag_hunt()
        learner = BoltzmannQLearning(stag, self.stag_precision, learning_rate=0.1)
        from_uniform = learner.run(4000).final
        stag_heavy = (np.array([0.95, 0.05]), np.array([0.95, 0.05]))
        from_stag = learner.run(4000, initial=stag_heavy).final
        solver = LogitQRESolver(stag)
        return ExperimentResult(
            tables=[DataTable("learning_conv", ("t", "sfp", "q"), rows)],
            facts=[
                Fact("LearnPrecision", self.precision, 1),
                Fact("LearnQreRow", float(target.profile[0][0]), 3),
                Fact("LearnQreCol", float(target.profile[1][0]), 3),
                Fact.scientific("LearnSfpFinal", sfp[-1]),
                Fact("LearnStagPrecision", self.stag_precision, 1),
                Fact("LearnStagFromUniform", float(from_uniform[0][0]), 4),
                Fact("LearnStagFromStag", float(from_stag[0][0]), 4),
                Fact.scientific(
                    "LearnStagResidualUniform",
                    solver.residual(from_uniform, self.stag_precision),
                    1,
                ),
                Fact.scientific(
                    "LearnStagResidualStag",
                    solver.residual(from_stag, self.stag_precision),
                    1,
                ),
            ],
        )


class ModelRecovery(Experiment):
    """Can maximum likelihood tell QRE from quantal CH, from aggregate beauty-contest data of size n?"""

    def __init__(
        self,
        replications: int = 200,
        sizes: tuple[int, ...] = (10, 20, 40, 80, 160, 320),
    ) -> None:
        self.replications, self.sizes = replications, sizes
        self.game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0, 5.0))

    @property
    @override
    def title(self) -> str:
        return "Model recovery: QRE vs quantal CH"

    @override
    def run(self) -> ExperimentResult:
        game = self.game
        ch = TabulatedChoiceModel(
            CHChoiceModel(game, LogitResponse(0.05), ParameterRange(0.05, 5.0))
        )
        qre = TabulatedChoiceModel(
            QREChoiceModel(game, ParameterRange(1e-4, 1.0, log_scale=True))
        )
        tau = 1.5
        target = game.mean(ch.predict(tau))
        lam = exp(
            Bisection(80).root(
                lambda z: game.mean(qre.predict(exp(z))) - target, log(1e-4), log(1.0)
            )
        )
        rows = ModelRecoveryStudy(
            generators=[Generator(ch, tau), Generator(qre, lam)],
            candidates=[ch, qre],
            sample_sizes=list(self.sizes),
            replications=self.replications,
        ).run()
        by_size = {
            n: {r.true_model: r.recovery_rate for r in rows if r.sample_size == n}
            for n in self.sizes
        }
        table = tuple(
            (float(n), by_size[n]["CH"], by_size[n]["QRE"]) for n in self.sizes
        )
        first_reliable = next(
            (n for n in self.sizes if min(by_size[n].values()) >= 0.95), 0
        )
        return ExperimentResult(
            tables=[DataTable("recovery", ("n", "ch", "qre"), table)],
            facts=[
                Fact("RecTau", tau, 1),
                Fact.scientific("RecLambda", lam),
                Fact("RecMean", target, 1),
                Fact("RecReps", self.replications),
                Fact("RecSmallN", self.sizes[0]),
                Fact("RecChSmall", by_size[self.sizes[0]]["CH"], 2),
                Fact("RecQreSmall", by_size[self.sizes[0]]["QRE"], 2),
                Fact("RecReliableN", first_reliable),
            ],
        )


class Catalogue:
    @staticmethod
    def all() -> list[Experiment]:
        return [
            StagHuntCorrespondence(),
            BeautyContestPredictions(),
            InattentionVersusLogit(),
            LearningToQRE(),
            ModelRecovery(),
        ]
