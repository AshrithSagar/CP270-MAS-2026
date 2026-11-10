"""Tests for rationality.models, each against a property known independently of the code."""
# tests/test_models.py

from math import log

import numpy as np
import pytest

from rationality.models import (
    BeautyContest,
    BestResponse,
    BimatrixGame,
    BlahutArimotoSolver,
    BoltzmannQLearning,
    CHChoiceModel,
    ChoiceData,
    CognitiveHierarchy,
    GameLibrary,
    LevelK,
    LogitBenchmark,
    LogitQRESolver,
    LogitResponse,
    MatrixPopulationGame,
    MaximumLikelihoodEstimator,
    ParameterRange,
    PoissonLevels,
    QRECorrespondenceTracer,
    QREChoiceModel,
    RationalInattentionProblem,
    Simplex,
    SmoothFictitiousPlay,
)


class StagHuntFoldReference:
    """Independent closed form for the symmetric stag hunt: with p = P(stag),
    QRE solves h(p) = log(p/(1-p)) − λ(4p − 3) = 0, and a fold has h(p) = 0 and h'(p) = 0,
    i.e. 4λ p(1−p) = 1. Eliminating λ gives one equation in p, solved by bisection."""

    def fold(self) -> tuple[float, float]:
        def g(p: float) -> float:
            lam = 1.0 / (4.0 * p * (1.0 - p))
            return log(p / (1.0 - p)) - lam * (4.0 * p - 3.0)

        lo, hi = 0.75, 0.999
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if g(lo) * g(mid) <= 0.0:
                hi = mid
            else:
                lo = mid
        p = 0.5 * (lo + hi)
        return 1.0 / (4.0 * p * (1.0 - p)), p


class TestSimplexAndResponses:
    def test_logit_maximises_entropy_regularised_value(self) -> None:
        rule = LogitResponse(2.0)
        payoffs = np.array([1.0, 0.3, -0.5])
        best = rule.respond(payoffs)
        rng = np.random.default_rng(0)
        for _ in range(200):
            other = rng.dirichlet(np.ones(3))
            assert (
                rule.objective(best, payoffs) >= rule.objective(other, payoffs) - 1e-12
            )

    def test_best_response_splits_ties(self) -> None:
        assert np.allclose(
            BestResponse().respond(np.array([1.0, 1.0, 0.0])), [0.5, 0.5, 0.0]
        )


class TestQRE:
    def test_zero_precision_is_uniform(self) -> None:
        qre = LogitQRESolver(GameLibrary.stag_hunt()).solve(0.0)
        assert qre is not None
        assert all(np.allclose(s, 0.5) for s in qre.profile)

    def test_matching_pennies_qre_is_uniform_for_all_precisions(self) -> None:
        solver = LogitQRESolver(GameLibrary.matching_pennies())
        for lam in (0.5, 2.0, 10.0):
            qre = solver.solve(lam)
            assert qre is not None and all(
                np.allclose(s, 0.5, atol=1e-9) for s in qre.profile
            )

    def test_qre_is_fixed_point_of_logit_response(self) -> None:
        game = GameLibrary.asymmetric_pennies()
        solver = LogitQRESolver(game)
        qre = solver.solve(1.5)
        assert qre is not None and solver.residual(qre.profile, 1.5) < 1e-9

    def test_principal_branch_approaches_a_nash_equilibrium(self) -> None:
        branch = QRECorrespondenceTracer(
            GameLibrary.stag_hunt()
        ).follower.principal_branch(25.0)
        row, col = branch.end.profile
        assert row[1] > 0.999 and col[1] > 0.999  # (hare, hare)

    def test_asymmetric_pennies_limit_is_the_mixed_nash(self) -> None:
        # Nash: column mixes so row is indifferent: 9q = 1 - q -> q = 0.1; row mixes 50/50.
        game = GameLibrary.asymmetric_pennies()
        branch = QRECorrespondenceTracer(game).follower.principal_branch(200.0)
        row, col = branch.end.profile
        assert row[0] == pytest.approx(0.5, abs=0.02)
        assert col[0] == pytest.approx(0.1, abs=0.02)

    def test_stag_hunt_fold_matches_closed_form(self) -> None:
        lam_star, p_star = StagHuntFoldReference().fold()
        folds = QRECorrespondenceTracer(GameLibrary.stag_hunt()).trace(6.0).folds
        assert len(folds) == 1
        assert folds[0].precision == pytest.approx(lam_star, abs=1e-6)
        assert folds[0].profile[0][0] == pytest.approx(p_star, abs=1e-5)

    def test_stag_hunt_equilibrium_count_changes_at_fold(self) -> None:
        lam_star, _ = StagHuntFoldReference().fold()
        solver = LogitQRESolver(GameLibrary.stag_hunt())
        assert len(solver.all_equilibria(lam_star - 0.05)) == 1
        assert len(solver.all_equilibria(lam_star + 0.05)) == 3


class TestHierarchy:
    def test_level_k_beauty_contest_levels(self) -> None:
        game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))
        levels = LevelK(game, PoissonLevels(1.0), max_level=3).level_strategies()
        modes = [float(game.grid[np.argmax(s)]) for s in levels[1:]]
        assert modes == [
            33.0,
            22.0,
            15.0,
        ]  # 2/3·50 = 33.3, 2/3·33 = 22, 2/3·22 = 14.7 on the integer grid

    def test_ch_with_tau_zero_is_level_zero(self) -> None:
        game = BeautyContest()
        assert np.allclose(
            CognitiveHierarchy(game, PoissonLevels(0.0)).aggregate(),
            Simplex.uniform(101),
        )

    def test_ch_mean_falls_with_tau(self) -> None:
        game = BeautyContest()
        means = [
            game.mean(CognitiveHierarchy(game, PoissonLevels(t)).aggregate())
            for t in (0.5, 1.5, 3.0)
        ]
        assert means[0] > means[1] > means[2]


class TestRationalInattention:
    def test_symmetric_problem_reduces_to_logit(self) -> None:
        values = np.eye(3)  # action i pays 1 in state i
        problem = RationalInattentionProblem(Simplex.uniform(3), values, cost=0.4)
        solution = BlahutArimotoSolver().solve(problem)
        assert np.allclose(solution.marginal, 1.0 / 3.0, atol=1e-9)
        assert np.allclose(
            solution.conditional, LogitBenchmark().conditional(problem), atol=1e-9
        )

    def test_mediocre_safe_option_is_never_considered(self) -> None:
        # two states; risky actions pay 1 in their state, 0 otherwise; the safe action pays 0.45 always.
        values = np.array([[1.0, 0.0], [0.0, 1.0], [0.45, 0.45]])
        problem = RationalInattentionProblem(np.array([0.5, 0.5]), values, cost=0.5)
        solution = BlahutArimotoSolver().solve(problem)
        assert solution.marginal[2] < 1e-6
        assert LogitBenchmark().marginal(problem)[2] > 0.1

    def test_objective_beats_logit(self) -> None:
        values = np.array([[1.0, 0.0], [0.0, 1.0], [0.45, 0.45]])
        problem = RationalInattentionProblem(np.array([0.7, 0.3]), values, cost=0.3)
        optimum = BlahutArimotoSolver().solve(problem)
        logit = BlahutArimotoSolver(max_iterations=1).solve(
            problem, initial=Simplex.uniform(3)
        )
        assert optimum.objective >= logit.objective - 1e-12


class TestLearning:
    @pytest.mark.parametrize(
        "game", [GameLibrary.asymmetric_pennies(), GameLibrary.stag_hunt()]
    )
    def test_q_learning_rest_point_is_qre(self, game: BimatrixGame) -> None:
        beta = 1.2
        final = BoltzmannQLearning(game, beta, learning_rate=0.2).run(3000).final
        assert LogitQRESolver(game).residual(final, beta) < 1e-8

    def test_smooth_fictitious_play_approaches_qre(self) -> None:
        game = GameLibrary.asymmetric_pennies()
        target = LogitQRESolver(game).solve(1.2)
        assert target is not None
        trajectory = SmoothFictitiousPlay(game, 1.2).run(20000)
        distances = trajectory.distances_to(target.profile)
        assert distances[-1] < 0.01 and distances[-1] < distances[100]


class TestEstimation:
    def test_two_action_models_have_identical_ranges(self) -> None:
        """In the population stag hunt, QRE and best-response CH both cover p(stag) ∈ (0, 1/2]."""
        game = MatrixPopulationGame(np.array([[4.0, 0.0], [3.0, 3.0]]))
        ch = [
            CognitiveHierarchy(game, PoissonLevels(t)).aggregate()[0]
            for t in (0.1, 1.0, 3.0)
        ]
        assert ch == pytest.approx(
            [0.5 * PoissonLevels(t).weights(10)[0] for t in (0.1, 1.0, 3.0)]
        )  # 0.5·e^{-τ}, truncated at level 10
        qre = QREChoiceModel(game, ParameterRange(1e-3, 50.0, log_scale=True))
        assert qre.predict(1e-3)[0] == pytest.approx(0.5, abs=1e-3)
        assert qre.predict(50.0)[0] < 1e-6

    def test_mle_recovers_ch_tau(self) -> None:
        game = BeautyContest(grid=np.arange(0.0, 101.0, 5.0))
        model = CHChoiceModel(game, LogitResponse(0.05), ParameterRange(0.05, 5.0))
        data = ChoiceData(model.predict_with_tremble(1.5) * 100_000)
        fit = MaximumLikelihoodEstimator().fit(model, data)
        assert fit.value == pytest.approx(1.5, rel=1e-3)

    def test_mle_recovers_qre_lambda(self) -> None:
        game = BeautyContest(grid=np.arange(0.0, 101.0, 5.0))
        model = QREChoiceModel(game, ParameterRange(1e-4, 1.0, log_scale=True))
        data = ChoiceData(model.predict_with_tremble(0.01) * 100_000)
        fit = MaximumLikelihoodEstimator().fit(model, data)
        assert fit.value == pytest.approx(0.01, rel=1e-3)
