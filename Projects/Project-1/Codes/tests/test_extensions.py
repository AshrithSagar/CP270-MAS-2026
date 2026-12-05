"""Tests for search, automata, misspecified learning and classical fictitious play,
each against a property known independently of the code."""
# tests/test_extensions.py

from itertools import pairwise

import numpy as np
import pytest

from rationality.models import (
    BeautyContest,
    BestResponse,
    CognitiveHierarchy,
    DepthLearning,
    FictitiousPlay,
    GameLibrary,
    LastPeriod,
    LeastSquaresLearner,
    LevelK,
    LevelShareMemory,
    LinearModel,
    LogitResponse,
    MachineGame,
    MachineLibrary,
    MachinePayoffTable,
    MachineSpace,
    MisspecifiedDecisionProblem,
    MooreMachine,
    PoissonLevels,
    PowerReturns,
    ProfileOps,
    RepeatedGame,
    SatisficingRule,
    ScaledPowerModel,
    SearchProblem,
    SearchSimulator,
    Simplex,
    SmoothFictitiousPlay,
    TruncatedLearners,
    UniformOffers,
)


class TestSearch:
    @pytest.mark.parametrize("cost", [0.005, 0.02, 0.1])
    def test_reservation_value_matches_closed_form(self, cost: float) -> None:
        # U[0,1]: E[(X − r)^+] = (1 − r)²/2 = c  ⇒  r* = 1 − √(2c).
        r = SearchProblem(UniformOffers(), cost).reservation_value()
        assert r == pytest.approx(1.0 - np.sqrt(2.0 * cost), abs=1e-10)

    def test_value_at_optimum_equals_reservation_value(self) -> None:
        problem = SearchProblem(UniformOffers(), 0.03)
        rule = problem.optimal_rule()
        assert problem.value(rule) == pytest.approx(rule.aspiration, abs=1e-10)

    def test_optimal_threshold_beats_neighbours(self) -> None:
        problem = SearchProblem(UniformOffers(), 0.02)
        r = problem.reservation_value()
        best = problem.value(SatisficingRule(r))
        for other in (r - 0.05, r + 0.05, 0.0, 0.95):
            assert problem.value(SatisficingRule(other)) < best

    def test_simulation_agrees_with_exact_value(self) -> None:
        problem = SearchProblem(UniformOffers(), 0.02)
        rule = SatisficingRule(0.6)
        outcome = SearchSimulator(problem).run(rule, 100_000, np.random.default_rng(0))
        assert (
            abs(outcome.mean_payoff - problem.value(rule)) < 5 * outcome.standard_error
        )
        assert outcome.mean_draws == pytest.approx(1.0 / 0.4, rel=0.02)

    def test_prohibitive_cost_stops_at_first_draw(self) -> None:
        assert SearchProblem(UniformOffers(), 0.6).reservation_value() == 0.0


class TestAutomata:
    PD = GameLibrary.prisoners_dilemma()

    def test_minimisation_merges_equivalent_states(self) -> None:
        # Two cooperating states that only lead to each other behave like ALLC.
        redundant = MooreMachine((0, 0), ((1, 1), (0, 0)))
        assert redundant.complexity == 1
        assert redundant.minimised() == MachineLibrary.always(0)
        unreachable = MooreMachine((1, 0), ((0, 0), (1, 1)))
        assert unreachable.minimised() == MachineLibrary.always(1)

    def test_grim_and_tft_are_already_minimal(self) -> None:
        assert MachineLibrary.grim_trigger().complexity == 2
        assert MachineLibrary.tit_for_tat().complexity == 2

    def test_limit_average_payoffs(self) -> None:
        repeated = RepeatedGame(self.PD)
        grim, alld = MachineLibrary.grim_trigger(), MachineLibrary.always(1)
        assert repeated.payoffs(grim, grim) == (3.0, 3.0)
        assert repeated.payoffs(grim, alld) == (
            1.0,
            1.0,
        )  # one sucker round, then mutual defection
        path = repeated.path(grim, alld)
        assert path.prefix == ((0, 1),) and path.cycle == ((1, 1),)

    def test_space_sizes(self) -> None:
        # 1-state machines: ALLC, ALLD. The 2-state count is fixed by direct enumeration.
        assert len(MachineSpace(1).machines) == 2
        assert all(m.complexity == m.states for m in MachineSpace(2).machines)

    def test_state_costs_remove_grim_trigger(self) -> None:
        table = MachinePayoffTable(RepeatedGame(self.PD), MachineSpace(2))
        grim = MachineLibrary.grim_trigger()
        assert MachineGame(table, 0.0).is_equilibrium(grim, grim)
        costly = MachineGame(table, 1e-3)
        assert costly.is_lexicographic
        # ALLC earns the same 3 against grim trigger with one state fewer.
        assert not costly.is_equilibrium(grim, grim)

    def test_alld_pair_survives_costs(self) -> None:
        table = MachinePayoffTable(RepeatedGame(self.PD), MachineSpace(2))
        alld = MachineLibrary.always(1)
        assert MachineGame(table, 1e-3).is_equilibrium(alld, alld)


class TestMisspecification:
    LAW = PowerReturns(exponent=0.5, noise_sd=0.3)

    def test_closed_forms(self) -> None:
        # Linear model: θ*(a) = a^{-1/2}, response θ/c, fixed point c a² = √a ⇒ a = c^{-2/3}.
        # True optimum: d/da [√a − c a²/2] = 0 ⇒ a = (2c)^{-2/3}.
        for cost in (0.8, 1.0, 1.5):
            problem = MisspecifiedDecisionProblem(self.LAW, LinearModel(), cost=cost)
            assert problem.berk_nash() == pytest.approx(cost ** (-2 / 3), rel=1e-6)
            assert problem.true_optimum() == pytest.approx(
                (2 * cost) ** (-2 / 3), rel=1e-6
            )

    def test_correct_model_gives_optimum(self) -> None:
        problem = MisspecifiedDecisionProblem(self.LAW, ScaledPowerModel(0.5))
        assert problem.berk_nash() == pytest.approx(problem.true_optimum(), rel=1e-6)

    def test_learner_converges_to_berk_nash(self) -> None:
        problem = MisspecifiedDecisionProblem(self.LAW, LinearModel())
        path = LeastSquaresLearner(problem).run(3000, np.random.default_rng(1))
        assert np.mean(path.actions[-300:]) == pytest.approx(
            problem.berk_nash(), abs=0.03
        )

    def test_batch_fit_is_least_squares(self) -> None:
        a = np.array([0.5, 1.0, 2.0])
        y = 2.0 * a
        assert LinearModel().fit(a, y) == pytest.approx(2.0)


class TestFictitiousPlay:
    def test_smooth_fp_is_fp_with_logit_response(self) -> None:
        game = GameLibrary.asymmetric_pennies()
        a = SmoothFictitiousPlay(game, 1.5).run(500)
        b = FictitiousPlay(game, LogitResponse(1.5)).run(500)
        assert ProfileOps.distance(a.final, b.final) == 0.0

    def test_matching_pennies_beliefs_converge_to_nash(self) -> None:
        start = (Simplex.vertex(2, 0), Simplex.vertex(2, 0))
        trajectory = FictitiousPlay(GameLibrary.matching_pennies(), BestResponse()).run(
            50_000, start
        )
        nash = (Simplex.uniform(2), Simplex.uniform(2))
        assert ProfileOps.distance(trajectory.final, nash) < 5e-3
        runs = trajectory.run_lengths()
        assert runs[-2] > 10 * runs[1]  # play cycles in ever longer runs

    def test_shapley_beliefs_do_not_converge(self) -> None:
        start = (Simplex.vertex(3, 0), Simplex.vertex(3, 1))
        trajectory = FictitiousPlay(GameLibrary.shapley(), BestResponse()).run(
            50_000, start
        )
        nash = (Simplex.uniform(3), Simplex.uniform(3))
        assert min(trajectory.distances_to(nash)[25_000:]) > 0.1
        runs = trajectory.run_lengths()[1:-1]
        assert all(b > a for a, b in pairwise(runs[3:]))


class TestDepthLearning:
    GAME = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))
    LEVELS = PoissonLevels(1.5)

    def test_cournot_path_is_level_k(self) -> None:
        levels = LevelK(self.GAME, self.LEVELS, max_level=8).level_strategies()
        path = DepthLearning(self.GAME, LastPeriod()).trajectory(8)
        assert all(np.allclose(a, b) for a, b in zip(levels, path, strict=True))

    def test_level_share_memory_path_is_ch(self) -> None:
        model = CognitiveHierarchy(self.GAME, self.LEVELS, max_level=8)
        path = DepthLearning(self.GAME, LevelShareMemory(self.LEVELS)).trajectory(8)
        assert all(
            np.allclose(a, b)
            for a, b in zip(model.level_strategies(), path, strict=True)
        )
        population = TruncatedLearners(
            DepthLearning(self.GAME, LevelShareMemory(self.LEVELS)), self.LEVELS, 8
        )
        assert np.allclose(population.aggregate(), model.aggregate())

    def test_noisy_cournot_rests_at_qre(self) -> None:
        rule = LogitResponse(0.05)
        end = DepthLearning(self.GAME, LastPeriod(), rule).trajectory(300)[-1]
        assert np.allclose(
            end, rule.respond(self.GAME.payoffs_against(end)), atol=1e-12
        )


class TestBeautyContestSessions:
    def test_session_mean_matches_ch_prediction(self) -> None:
        import numpy as np

        from rationality.models.games import BeautyContest
        from rationality.models.hierarchy import CognitiveHierarchy, PoissonLevels
        from rationality.models.population import BeautyContestSession, SessionSimulator

        game = BeautyContest(p=2.0 / 3.0, grid=np.arange(0.0, 101.0))
        model = CognitiveHierarchy(game, PoissonLevels(1.5), max_level=8)
        stats = SessionSimulator(BeautyContestSession(model, 20), sessions=400).run()
        predicted = game.mean(model.aggregate())
        assert abs(stats.session_means().mean() - predicted) < 1.0
        assert abs(stats.win_share_by_level().sum() - 1.0) < 1e-9


class TestFoldEnclosure:
    def test_enclosure_is_proved_and_contains_numerical_fold(self) -> None:
        from rationality.models.enclosure import StagHuntFoldEnclosure

        certificate = StagHuntFoldEnclosure().certify()
        assert certificate.proved
        assert float(certificate.precision.width) < 1e-9
        # The enclosed fold must satisfy the fold equations to floating-point accuracy.
        import math

        p = float(certificate.stag.low)
        lam = 1.0 / (4.0 * p * (1.0 - p))
        assert abs(math.log(p / (1.0 - p)) - lam * (4.0 * p - 3.0)) < 1e-9
        assert abs(float(certificate.precision.low) - 3.5890) < 1e-3
