"""The experiments reported in Report/main.tex."""
# src/rationality/experiments/catalogue.py

from fractions import Fraction
from math import ceil, exp, floor, log
from typing import override

import numpy as np

from ..models import (
    BeautyContest,
    BestResponse,
    Bisection,
    BlahutArimotoSolver,
    BoltzmannQLearning,
    CHChoiceModel,
    CognitiveHierarchy,
    DepthLearning,
    EqualMemory,
    FictitiousPlay,
    GameLibrary,
    Generator,
    LastPeriod,
    LeastSquaresLearner,
    LevelK,
    LevelShareMemory,
    LinearModel,
    LogitBenchmark,
    LogitQRESolver,
    LogitResponse,
    MachineGame,
    MachineLibrary,
    MachinePayoffTable,
    MachineSpace,
    MisspecifiedDecisionProblem,
    ModelRecoveryStudy,
    ParameterRange,
    PoissonLevels,
    PowerReturns,
    QREChoiceModel,
    QRECorrespondenceTracer,
    RationalInattentionProblem,
    RepeatedGame,
    SatisficingRule,
    ScaledPowerModel,
    SearchProblem,
    SearchSimulator,
    Simplex,
    SmoothFictitiousPlay,
    TabulatedChoiceModel,
    TruncatedLearners,
    UniformOffers,
)
from ..models.enclosure import StagHuntFoldEnclosure
from ..models.population import BeautyContestSession, SessionSimulator
from ..models.simplex import Vector
from .framework import DataTable, Experiment, ExperimentResult, Fact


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


class BeautyContestSessions(Experiment):
    """Finite groups playing the beauty contest with CH or level-k agents."""

    def __init__(
        self,
        tau: float = 1.5,
        players: int = 20,
        sessions: int = 2000,
        max_level: int = 8,
    ) -> None:
        self.tau, self.players, self.sessions, self.max_level = (
            tau,
            players,
            sessions,
            max_level,
        )
        self.game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))

    @property
    @override
    def title(self) -> str:
        return "Beauty contest sessions: finite groups of CH and level-k agents"

    def _simulate(self, model_class: type[CognitiveHierarchy | LevelK], tau: float):
        model = model_class(self.game, PoissonLevels(tau), max_level=self.max_level)
        return SessionSimulator(
            BeautyContestSession(model, self.players), self.sessions
        ).run()

    @override
    def run(self) -> ExperimentResult:
        ch = self._simulate(CognitiveHierarchy, self.tau)
        lk = self._simulate(LevelK, self.tau)
        predicted = CognitiveHierarchy(
            self.game, PoissonLevels(self.tau), max_level=self.max_level
        ).aggregate()
        histogram = tuple(
            (float(x), float(a), float(b))
            for x, a, b in zip(
                self.game.grid, ch.choice_histogram(), predicted, strict=True
            )
        )
        ch_rate, lk_rate = ch.win_rate_per_agent(), lk.win_rate_per_agent()
        shown = range(1, 6)
        win_rows = tuple(
            (
                float(k),
                float(np.nan_to_num(ch_rate[k])),
                float(np.nan_to_num(lk_rate[k])),
            )
            for k in shown
        )
        tau_rows = []
        for tau in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            means = self._simulate(CognitiveHierarchy, tau).session_means()
            tau_rows.append(
                (
                    tau,
                    float(np.mean(means)),
                    float(np.quantile(means, 0.05)),
                    float(np.quantile(means, 0.95)),
                )
            )
        ch_means = ch.session_means()
        lk_best = int(np.nanargmax(lk_rate[1:]) + 1)
        return ExperimentResult(
            tables=[
                DataTable("sessions_hist", ("x", "sim", "pred"), histogram),
                DataTable("sessions_win", ("level", "ch", "lk"), win_rows),
                DataTable(
                    "sessions_tau", ("tau", "mean", "low", "high"), tuple(tau_rows)
                ),
            ],
            facts=[
                Fact("SessPlayers", self.players),
                Fact("SessCount", self.sessions),
                Fact("SessTau", self.tau, 1),
                Fact("SessChMean", float(np.mean(ch_means)), 1),
                Fact("SessChLow", float(np.quantile(ch_means, 0.05)), 1),
                Fact("SessChHigh", float(np.quantile(ch_means, 0.95)), 1),
                Fact("SessLkMean", float(np.mean(lk.session_means())), 1),
                Fact("SessChWinOne", float(ch_rate[1]), 3),
                Fact("SessChWinThree", float(ch_rate[3]), 2),
                Fact("SessChWinFive", float(ch_rate[5]), 2),
                Fact("SessLkBestLevel", lk_best),
                Fact("SessLkWinTwo", float(lk_rate[2]), 2),
                Fact("SessLkWinFour", float(lk_rate[4]), 3),
            ],
        )


class StagHuntFoldCertificate(Experiment):
    """Proved enclosure of the stag-hunt fold λ* (open question of the preliminary talk)."""

    @property
    @override
    def title(self) -> str:
        return "Stag hunt: rigorous enclosure of the fold λ*"

    @staticmethod
    def _decimal(value: Fraction, digits: int, upward: bool) -> str:
        scaled = value * 10**digits
        whole = ceil(scaled) if upward else floor(scaled)
        return f"{whole / 10**digits:.{digits}f}"

    @override
    def run(self) -> ExperimentResult:
        certificate = StagHuntFoldEnclosure().certify()
        if not certificate.proved:
            raise ArithmeticError("Fold enclosure not proved.")
        lam, stag = certificate.precision, certificate.stag
        return ExperimentResult(
            tables=[],
            facts=[
                Fact("FoldCertLow", self._decimal(lam.low, 12, upward=False)),
                Fact("FoldCertHigh", self._decimal(lam.high, 12, upward=True)),
                Fact("FoldCertStagLow", self._decimal(stag.low, 12, upward=False)),
                Fact("FoldCertStagHigh", self._decimal(stag.high, 12, upward=True)),
            ],
        )


class HierarchyAcrossTau(Experiment):
    """CH and level-k in the beauty contest for τ = 1.5 (the paper's value), 2 and 3."""

    TAUS: tuple[tuple[float, str], ...] = ((1.5, "A"), (2.0, "B"), (3.0, "C"))

    def __init__(
        self, players: int = 20, sessions: int = 2000, max_level: int = 8
    ) -> None:
        self.players, self.sessions, self.max_level = players, sessions, max_level
        self.game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))

    @property
    @override
    def title(self) -> str:
        return "Beauty contest: CH and level-k for τ = 1.5, 2, 3"

    def _model(self, model_class: type[CognitiveHierarchy | LevelK], tau: float):
        return model_class(self.game, PoissonLevels(tau), max_level=self.max_level)

    def _choices(self, model) -> list[int]:
        return [
            int(self.game.grid[np.argmax(s)]) for s in model.level_strategies()[1:6]
        ]

    @override
    def run(self) -> ExperimentResult:
        facts: list[Fact] = []
        distribution_columns: list[Vector] = []
        level_k_columns: list[Vector] = []
        win_columns: list[Vector] = []
        level_rows = []
        for tau, tag in self.TAUS:
            ch, lk = self._model(CognitiveHierarchy, tau), self._model(LevelK, tau)
            ch_choices, lk_choices = self._choices(ch), self._choices(lk)
            for level, (a, b) in enumerate(
                zip(ch_choices, lk_choices, strict=True), start=1
            ):
                level_rows.append((tau, float(level), float(a), float(b)))
            aggregate = ch.aggregate()
            distribution_columns.append(aggregate)
            level_k_columns.append(lk.aggregate())
            ch_stats = SessionSimulator(
                BeautyContestSession(ch, self.players), self.sessions
            ).run()
            lk_stats = SessionSimulator(
                BeautyContestSession(lk, self.players), self.sessions
            ).run()
            means = ch_stats.session_means()
            ch_rate = np.nan_to_num(ch_stats.win_rate_per_agent())
            lk_rate = np.nan_to_num(lk_stats.win_rate_per_agent())
            win_columns += [ch_rate[1:6], lk_rate[1:6]]
            facts += [
                Fact(f"Tau{tag}", tau, 1),
                Fact(f"Tau{tag}ChChoices", ", ".join(map(str, ch_choices))),
                Fact(f"Tau{tag}LkChoices", ", ".join(map(str, lk_choices))),
                Fact(f"Tau{tag}ChMean", self.game.mean(aggregate), 1),
                Fact(f"Tau{tag}LkMean", self.game.mean(lk.aggregate()), 1),
                Fact(
                    f"Tau{tag}LevelZero",
                    float(PoissonLevels(tau).weights(self.max_level)[0]),
                    2,
                ),
                Fact(f"Tau{tag}SessMean", float(np.mean(means)), 1),
                Fact(f"Tau{tag}SessLow", float(np.quantile(means, 0.05)), 1),
                Fact(f"Tau{tag}SessHigh", float(np.quantile(means, 0.95)), 1),
                Fact(f"Tau{tag}ChBest", int(np.argmax(ch_rate[1:]) + 1)),
                Fact(f"Tau{tag}LkBest", int(np.argmax(lk_rate[1:]) + 1)),
            ]
        distribution = tuple(
            (
                float(x),
                *(float(c[i]) for c in distribution_columns),
                *(float(c[i]) for c in level_k_columns),
            )
            for i, x in enumerate(self.game.grid)
        )
        wins = tuple(
            (float(level), *(float(c[level - 1]) for c in win_columns))
            for level in range(1, 6)
        )
        return ExperimentResult(
            tables=[
                DataTable(
                    "tau_levels", ("tau", "level", "ch", "lk"), tuple(level_rows)
                ),
                DataTable(
                    "tau_dist", ("x", "a", "b", "c", "la", "lb", "lc"), distribution
                ),
                DataTable(
                    "tau_wins",
                    ("level", "cha", "lka", "chb", "lkb", "chc", "lkc"),
                    wins,
                ),
            ],
            facts=facts,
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


class SatisficingSearch(Experiment):
    """Costly search with uniform offers: the optimal rule is satisficing at r* = 1 − √(2c)."""

    def __init__(
        self, cost: float = 0.02, episodes: int = 20_000, seed: int = 20261204
    ) -> None:
        self.cost, self.episodes, self.seed = cost, episodes, seed

    @property
    @override
    def title(self) -> str:
        return "Search: satisficing is optimal under a search cost"

    @override
    def run(self) -> ExperimentResult:
        problem = SearchProblem(UniformOffers(), self.cost)
        simulator = SearchSimulator(problem)
        rng = np.random.default_rng(self.seed)
        rows = []
        for r in np.linspace(0.0, 0.96, 25):
            rule = SatisficingRule(float(r))
            outcome = simulator.run(rule, self.episodes, rng)
            rows.append((float(r), problem.value(rule), outcome.mean_payoff))
        costs = np.geomspace(1e-3, 0.4, 40)
        reservation = tuple(
            (float(c), SearchProblem(UniformOffers(), float(c)).reservation_value())
            for c in costs
        )
        optimal = problem.optimal_rule()
        check = simulator.run(optimal, 10 * self.episodes, rng)
        return ExperimentResult(
            tables=[
                DataTable("search_value", ("r", "exact", "sim"), tuple(rows)),
                DataTable("search_reservation", ("c", "r"), reservation),
            ],
            facts=[
                Fact("SearchCost", self.cost, 2),
                Fact("SearchReservation", optimal.aspiration, 3),
                Fact("SearchValue", problem.value(optimal), 3),
                Fact("SearchSimValue", check.mean_payoff, 4),
                Fact("SearchSimSE", check.standard_error, 4),
                Fact("SearchSimDraws", check.mean_draws, 2),
                Fact("SearchEpisodes", 10 * self.episodes),
            ],
        )


class AutomataPrisonersDilemma(Experiment):
    """Equilibria of the repeated prisoner's dilemma among machines with ≤ k states, with and without state costs."""

    def __init__(
        self, max_states: tuple[int, ...] = (2, 3), state_cost: float = 1e-3
    ) -> None:
        self.max_states, self.state_cost = max_states, state_cost

    @property
    @override
    def title(self) -> str:
        return "Automata: complexity costs in the repeated prisoner's dilemma"

    @override
    def run(self) -> ExperimentResult:
        stage = GameLibrary.prisoners_dilemma()
        repeated = RepeatedGame(stage)
        grim, tft = MachineLibrary.grim_trigger(), MachineLibrary.tit_for_tat()
        facts: list[Fact] = []
        tables: list[DataTable] = []
        for k in self.max_states:
            space = MachineSpace(k)
            table = MachinePayoffTable(repeated, space)
            free = MachineGame(table, 0.0)
            costly = MachineGame(table, self.state_cost)
            if not costly.is_lexicographic:
                raise ValueError("State cost is not small enough to only break ties.")
            eq_free, eq_costly = free.pure_equilibria(), costly.pure_equilibria()
            outcomes: dict[tuple[float, float], int] = {}
            for e in eq_costly:
                outcomes[e.payoffs] = outcomes.get(e.payoffs, 0) + 1
            free_outcomes = {e.payoffs for e in eq_free}
            word = {2: "Two", 3: "Three", 4: "Four"}[k]
            cooperative = outcomes.get((3.0, 3.0), 0)
            facts += [
                Fact(f"Aut{word}Machines", len(space.machines)),
                Fact(f"Aut{word}EqFree", len(eq_free)),
                Fact(f"Aut{word}EqCostly", len(eq_costly)),
                Fact(f"Aut{word}OutcomesFree", len(free_outcomes)),
                Fact(f"Aut{word}OutcomesCostly", len(outcomes)),
                Fact(f"Aut{word}CoopEqCostly", cooperative),
                Fact(
                    f"Aut{word}GrimFree",
                    "yes" if free.is_equilibrium(grim, grim) else "no",
                ),
                Fact(
                    f"Aut{word}GrimCostly",
                    "yes" if costly.is_equilibrium(grim, grim) else "no",
                ),
                Fact(
                    f"Aut{word}TftCostly",
                    "yes" if costly.is_equilibrium(tft, tft) else "no",
                ),
            ]
            tables.append(
                DataTable(
                    f"automata_outcomes_k{k}",
                    ("u1", "u2", "free", "costly"),
                    tuple(
                        (u1, u2, 1.0, float(outcomes.get((u1, u2), 0)))
                        for u1, u2 in sorted(free_outcomes)
                    ),
                )
            )
        facts.append(Fact.scientific("AutStateCost", self.state_cost, 0))
        return ExperimentResult(tables=tables, facts=facts)


class MisspecifiedLearning(Experiment):
    """A least-squares learner with a linear model of concave returns converges to Berk–Nash, not the optimum."""

    def __init__(self, periods: int = 5000, seed: int = 20261205) -> None:
        self.periods, self.seed = periods, seed

    @property
    @override
    def title(self) -> str:
        return "Misspecified beliefs: learning converges to Berk–Nash"

    @override
    def run(self) -> ExperimentResult:
        law = PowerReturns(exponent=0.5, noise_sd=0.3)
        wrong = MisspecifiedDecisionProblem(law, LinearModel())
        right = MisspecifiedDecisionProblem(law, ScaledPowerModel(0.5))
        paths = [
            LeastSquaresLearner(problem).run(
                self.periods, np.random.default_rng(self.seed)
            )
            for problem in (wrong, right)
        ]
        sample = np.unique(np.geomspace(1, self.periods, 80).astype(int)) - 1
        rows = tuple(
            (float(t + 1), paths[0].actions[t], paths[1].actions[t]) for t in sample
        )
        berk_nash, optimum = wrong.berk_nash(), wrong.true_optimum()
        loss = 1.0 - wrong.true_payoff(berk_nash) / wrong.true_payoff(optimum)
        tail = self.periods // 10
        return ExperimentResult(
            tables=[DataTable("bn_path", ("t", "linear", "correct"), rows)],
            facts=[
                Fact("BnExponent", law.exponent, 1),
                Fact("BnNoise", law.noise_sd, 1),
                Fact("BnPeriods", self.periods),
                Fact("BnAction", berk_nash, 3),
                Fact("BnOptimum", optimum, 3),
                Fact("BnCorrectEquilibrium", right.berk_nash(), 3),
                Fact("BnPayoff", wrong.true_payoff(berk_nash), 3),
                Fact("BnOptPayoff", wrong.true_payoff(optimum), 3),
                Fact("BnLossPct", 100.0 * loss, 1),
                Fact("BnLearnedLinear", float(np.mean(paths[0].actions[-tail:])), 3),
                Fact("BnLearnedCorrect", float(np.mean(paths[1].actions[-tail:])), 3),
            ],
        )


class FictitiousPlayCycles(Experiment):
    """Classical fictitious play: beliefs converge in matching pennies, cycle forever in Shapley's game."""

    def __init__(self, periods: int = 200_000) -> None:
        self.periods = periods

    @property
    @override
    def title(self) -> str:
        return "Fictitious play: convergence and Shapley cycles"

    @override
    def run(self) -> ExperimentResult:
        pennies, shapley = GameLibrary.matching_pennies(), GameLibrary.shapley()
        runs = {
            "mp": (pennies, (Simplex.vertex(2, 0), Simplex.vertex(2, 0))),
            "shapley": (shapley, (Simplex.vertex(3, 0), Simplex.vertex(3, 1))),
        }
        trajectories = {
            key: FictitiousPlay(game, BestResponse()).run(self.periods, initial)
            for key, (game, initial) in runs.items()
        }
        distances = {
            key: trajectories[key].distances_to(
                tuple(Simplex.uniform(n) for n in game.action_counts)
            )
            for key, (game, _) in runs.items()
        }
        sample = np.unique(np.geomspace(1, self.periods, 120).astype(int)) - 1
        rows = tuple(
            (float(t + 1), distances["mp"][t], distances["shapley"][t]) for t in sample
        )
        shapley_runs = trajectories["shapley"].run_lengths()
        pennies_runs = trajectories["mp"].run_lengths()
        complete = shapley_runs[1:-1]  # first and last runs are cut by the time window
        ratios = np.array(complete[1:]) / np.array(complete[:-1])
        late = distances["shapley"][self.periods // 2 :]
        return ExperimentResult(
            tables=[
                DataTable("fp_distance", ("t", "mp", "shapley"), rows),
                DataTable(
                    "fp_runs",
                    ("k", "length"),
                    tuple((float(i + 1), float(n)) for i, n in enumerate(complete)),
                ),
            ],
            facts=[
                Fact("FpPeriods", self.periods),
                Fact.scientific("FpMpFinal", distances["mp"][-1], 1),
                Fact("FpMpRuns", len(pennies_runs)),
                Fact("FpShapleyMinLate", float(min(late)), 2),
                Fact("FpShapleyFinal", distances["shapley"][-1], 2),
                Fact("FpShapleyRuns", len(shapley_runs)),
                Fact("FpShapleyRatio", float(np.exp(np.log(ratios[-10:]).mean())), 2),
            ],
        )


class DepthLearningFoundations(Experiment):
    """Level-k and CH as truncated learning; QRE as the rest point of noisy learning (beauty contest)."""

    def __init__(
        self, tau: float = 1.5, precision: float = 0.05, periods: int = 60
    ) -> None:
        self.tau, self.precision, self.periods = tau, precision, periods

    @property
    @override
    def title(self) -> str:
        return "Learning foundations for finite depth"

    @override
    def run(self) -> ExperimentResult:
        game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))
        levels = PoissonLevels(self.tau)
        kernels = {
            "cournot": LastPeriod(),
            "fp": EqualMemory(),
            "primacy": LevelShareMemory(levels),
        }
        paths = {}
        for key, kernel in kernels.items():
            paths[key] = DepthLearning(game, kernel).trajectory(self.periods)
            paths[key + "logit"] = DepthLearning(
                game, kernel, LogitResponse(self.precision)
            ).trajectory(self.periods)
        rows = tuple(
            (float(t), *(game.mean(paths[k][t]) for k in paths))
            for t in range(self.periods + 1)
        )
        depth = 10
        level_k = LevelK(game, levels, max_level=depth).level_strategies()
        hierarchy = CognitiveHierarchy(game, levels, max_level=depth)
        gap_level = max(
            Simplex.total_variation(a, b)
            for a, b in zip(level_k, paths["cournot"], strict=False)
        )
        gap_ch = max(
            Simplex.total_variation(a, b)
            for a, b in zip(
                hierarchy.level_strategies(), paths["primacy"], strict=False
            )
        )
        population = TruncatedLearners(
            DepthLearning(game, LevelShareMemory(levels)), levels, depth
        ).aggregate()
        gap_population = Simplex.total_variation(population, hierarchy.aggregate())
        long_run = DepthLearning(
            game, LastPeriod(), LogitResponse(self.precision)
        ).trajectory(400)[-1]
        residual = Simplex.total_variation(
            long_run,
            LogitResponse(self.precision).respond(game.payoffs_against(long_run)),
        )
        fp_long = DepthLearning(game, EqualMemory()).trajectory(2000)[-1]
        return ExperimentResult(
            tables=[DataTable("depth_learning", ("t", *paths.keys()), rows)],
            facts=[
                Fact("DlTau", self.tau, 1),
                Fact("DlPrecision", self.precision, 2),
                Fact("DlGapLevel", "0")
                if gap_level == 0.0
                else Fact.scientific("DlGapLevel", gap_level, 0),
                Fact("DlGapCh", "0")
                if gap_ch == 0.0
                else Fact.scientific("DlGapCh", gap_ch, 0),
                Fact("DlGapPopulation", "0")
                if gap_population == 0.0
                else Fact.scientific("DlGapPopulation", gap_population, 0),
                Fact("DlPrimacyRest", game.mean(paths["primacy"][-1]), 1),
                Fact("DlPrimacyLogitRest", game.mean(paths["primacylogit"][-1]), 1),
                Fact("DlCournotRest", game.mean(paths["cournot"][-1]), 1),
                Fact("DlCournotLogitRest", game.mean(long_run), 2),
                Fact("DlQreResidual", "0")
                if residual == 0.0
                else Fact.scientific("DlQreResidual", residual, 0),
                Fact("DlFpAtSixty", game.mean(paths["fp"][-1]), 1),
                Fact("DlFpAtTwoThousand", game.mean(fp_long), 1),
                Fact("DlChLimitLevel", game.mean(hierarchy.level_strategies()[-1]), 1),
            ],
        )


class OwnPayoffEffect(Experiment):
    """McKelvey and Palfrey (1995) / Goeree and Holt (2001): in asymmetric matching pennies the
    Nash row strategy ignores the row player's own payoffs, while QRE does not."""

    def __init__(self, max_precision: float = 10.0, step: float = 0.05) -> None:
        self.max_precision, self.step = max_precision, step

    @property
    @override
    def title(self) -> str:
        return "QRE: own-payoff effect in asymmetric matching pennies"

    @override
    def run(self) -> ExperimentResult:
        game = GameLibrary.asymmetric_pennies()
        solver = LogitQRESolver(game)
        profile = None
        rows = []
        for lam in np.arange(0.0, self.max_precision + 1e-9, self.step):
            solved = solver.solve(float(lam), profile)
            if solved is None:
                raise RuntimeError(f"QRE continuation failed at λ = {lam:g}")
            profile = solved.profile
            rows.append((float(lam), float(profile[0][0]), float(profile[1][0])))
        at = {round(r[0], 2): r for r in rows}
        return ExperimentResult(
            tables=[DataTable("amp_qre", ("lambda", "row", "col"), tuple(rows))],
            facts=[
                Fact("AmpRowAtOne", at[1.0][1], 3),
                Fact("AmpRowAtTen", at[10.0][1], 3),
                Fact("AmpColAtTen", at[10.0][2], 3),
                Fact("AmpRowMax", max(r[1] for r in rows), 3),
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
            SatisficingSearch(),
            AutomataPrisonersDilemma(),
            MisspecifiedLearning(),
            FictitiousPlayCycles(),
            DepthLearningFoundations(),
            OwnPayoffEffect(),
            BeautyContestSessions(),
            StagHuntFoldCertificate(),
            HierarchyAcrossTau(),
        ]
