"""Replications checked against the papers' own statements and against closed forms."""
# tests/test_replications.py

import numpy as np
import pytest

from rationality.models import (
    BimatrixGame,
    BlahutArimotoSolver,
    NormalFormGame,
    RationalInattentionProblem,
    Simplex,
)
from rationality.replications.correlated_qre import CorrelatedQRE, Slack
from rationality.replications.limit_qre import (
    CompteGames,
    LimitPrecisionSearch,
    LogitMap,
)
from rationality.replications.optimistic_beliefs import (
    CloneExperiment,
    ExponentialMarginals,
    ParetoMarginals,
    Sparsemax,
    SymmetricTwoActionCorrespondence,
    TwoByTwoSolver,
    UniformMarginals,
)
from rationality.replications.robust_inattention import (
    CorrelatedOptions,
    GeneralisedArimotoBlahut,
    RobustInattentionProblem,
    RobustUninformedChoice,
)
from rationality.replications.sampling_logit import (
    CoordinationGame,
    DeltaApproximation,
    LogitRule,
    SamplingBestResponse,
    SamplingLogitRule,
    TwoActionFixedPoints,
)
from rationality.replications.satisficing_equilibrium import (
    PaperGames,
    RandomGames,
    SatisficingAnalysis,
    TopKDynamic,
)


class TestOptimisticBeliefs:
    def test_sparsemax_is_projection(self) -> None:
        z = np.array([0.3, 1.2, -0.4, 0.9])
        p = Sparsemax.project(z)
        assert Simplex.contains(p)
        # Projection: no other simplex point is closer (check against random points).
        rng = np.random.default_rng(0)
        for _ in range(200):
            other = rng.dirichlet(np.ones(4))
            assert np.sum((z - p) ** 2) <= np.sum((z - other) ** 2) + 1e-12

    def test_exponential_with_equal_weights_is_logit(self) -> None:
        u = np.array([1.0, 0.2, -0.5])
        assert np.allclose(
            ExponentialMarginals(0.5).respond(u), Simplex.softmax(u / 0.5)
        )

    def test_pareto_shape_two_is_sparsemax(self) -> None:
        # q = 2: argmax p·u − γ Σ (p² − p)  ⇒  sparsemax((u + γ)/(2γ)).
        u = np.array([1.0, 0.7, 0.1, -0.3])
        gamma = 0.4
        expected = Sparsemax.project((u + gamma) / (2 * gamma))
        assert np.allclose(ParetoMarginals(gamma, 2.0).respond(u), expected, atol=1e-9)

    def test_pareto_response_maximises_its_objective(self) -> None:
        rule = ParetoMarginals(0.3, 1.5)
        u = np.array([0.4, 0.5, 0.1])
        best = rule.respond(u)
        rng = np.random.default_rng(1)
        for _ in range(300):
            other = rng.dirichlet(np.ones(3))
            assert rule.objective(best, u) >= rule.objective(other, u) - 1e-9

    @pytest.mark.parametrize("buses", [1, 10, 1000])
    def test_clones_closed_form(self, buses: int) -> None:
        clones = CloneExperiment()
        uniform = clones.train_share(UniformMarginals(1.0), buses)
        assert uniform == pytest.approx(clones.uniform_closed_form(1.0, buses))
        logit = clones.train_share(ExponentialMarginals(1.0), buses)
        assert logit == pytest.approx(np.e / (np.e + buses * np.exp(0.9)))

    def test_game_two_nash_equilibria(self) -> None:
        game = BimatrixGame(
            np.array([[0.0, 1.0], [8 / 15, 0.0]]), np.array([[0.0, 2 / 15], [1.0, 0.0]])
        )
        sharp = UniformMarginals(1e-8)
        found = {
            (round(e.row, 4), round(e.col, 4))
            for e in TwoByTwoSolver(game).equilibria(sharp, sharp)
        }
        assert found == {(0.0, 1.0), (round(15 / 17, 4), round(15 / 23, 4)), (1.0, 0.0)}

    def test_game_one_equilibrium_from_printed_matrices(self) -> None:
        # The paper states q* = 1/4; its printed U₁ gives q* = 1/3 (p* = 16/31 agrees).
        game = BimatrixGame(
            np.array([[1.0, 0.0], [0.0, 0.5]]), np.array([[0.0, 0.03], [0.032, 0.0]])
        )
        sharp = UniformMarginals(1e-8)
        (eq,) = TwoByTwoSolver(game).equilibria(sharp, sharp)
        assert eq.row == pytest.approx(16 / 31, abs=1e-6)
        assert eq.col == pytest.approx(1 / 3, abs=1e-6)

    def test_stag_hunt_sparsemax_closed_form(self) -> None:
        # p = clip(½ + λ(4p − 3)/2): interior root (½ − 3λ/2)/(1 − 2λ) for λ < 1/3, only p = 0 for
        # 1/3 ≤ λ < 1, and {0, (3λ/2 − ½)/(2λ − 1), 1} for λ ≥ 1.
        stag = SymmetricTwoActionCorrespondence(np.array([[4.0, 0.0], [3.0, 3.0]]))
        assert stag.equilibria(UniformMarginals(1 / 0.2)) == pytest.approx(
            [(0.5 - 0.3) / 0.6]
        )
        assert stag.equilibria(UniformMarginals(1 / 0.6)) == pytest.approx([0.0])
        assert stag.equilibria(UniformMarginals(1 / 2.0)) == pytest.approx(
            [0.0, 2.5 / 3, 1.0]
        )


class TestLimitQRE:
    def test_jacobian_matches_finite_differences(self) -> None:
        spec = CompteGames.money_request()
        logit = LogitMap(spec.payoffs, 0.3)
        p = np.random.default_rng(2).dirichlet(np.ones(10))
        h = 1e-7
        numeric = np.column_stack(
            [(logit(p + h * e) - logit(p - h * e)) / (2 * h) for e in np.eye(10)]
        )
        assert np.allclose(logit.jacobian(p), numeric, atol=1e-6)

    def test_centipede_matches_paper(self) -> None:
        # Compte: a = 0.7, linear pie, β* ≈ 0.3 with mode at date 42.
        spec = CompteGames.centipede(0.7)
        result = LimitPrecisionSearch(0.002).run(spec.payoffs)
        assert result.barrier_found
        assert result.precision == pytest.approx(0.30, abs=0.01)
        assert spec.actions[np.argmax(result.strategy)] == 42

    @pytest.mark.parametrize(("penalty", "paper"), [(25.0, 0.12), (80.0, 0.04)])
    def test_travelers_dilemma_barrier(self, penalty: float, paper: float) -> None:
        spec = CompteGames.travelers_dilemma(penalty)
        result = LimitPrecisionSearch(0.0005).run(spec.payoffs)
        assert result.precision == pytest.approx(paper, abs=0.01)

    def test_eleven_twenty_mode(self) -> None:
        spec = CompteGames.money_request()
        result = LimitPrecisionSearch(0.005).run(spec.payoffs)
        assert spec.actions[np.argmax(result.strategy)] == 18
        assert 0.6 < result.strategy[6:9].sum() < 0.75

    def test_branch_point_is_a_fixed_point(self) -> None:
        spec = CompteGames.centipede(0.7)
        result = LimitPrecisionSearch(0.002).run(spec.payoffs)
        logit = LogitMap(spec.payoffs, result.precision)
        assert np.abs(logit(result.strategy) - result.strategy).max() < 1e-10


class TestSatisficing:
    @staticmethod
    def _labelled(game: NormalFormGame, k: int) -> set[tuple[int, ...]]:
        return set(game.labels(SatisficingAnalysis(game).equilibria([k, k])))

    def test_eleven_twenty(self) -> None:
        game = PaperGames.money_request()
        assert self._labelled(game, 1) == set()
        assert self._labelled(game, 2) == {(20, 20), (19, 20), (20, 19)}

    def test_travelers_dilemma(self) -> None:
        game = PaperGames.travelers_dilemma()
        assert self._labelled(game, 1) == {(2, 2)}
        expected = {(t, t) for t in range(2, 12)} | {(2, 3), (3, 2), (2, 4), (4, 2)}
        assert self._labelled(game, 2) == expected

    def test_double_or_dozen(self) -> None:
        assert self._labelled(PaperGames.double_or_dozen(), 2) == {(10, 10)}

    def test_halving(self) -> None:
        game = PaperGames.halving()
        assert self._labelled(game, 2) == {(10, 10)}
        assert self._labelled(game, 3) == {(10, 10), (10, 9), (9, 10), (9, 9)}
        assert self._labelled(game, 4) == self._labelled(game, 3) | {
            (10, 8),
            (8, 10),
            (9, 8),
            (8, 9),
            (8, 8),
        }

    def test_expected_count_and_precision(self) -> None:
        # E[#k-SE] = Π k_i for i.i.d. continuous payoffs (paper's proof of Theorem 1).
        rng = np.random.default_rng(3)
        counts = [
            SatisficingAnalysis(RandomGames(4, 3).draw(rng)).mask([2] * 4).sum()
            for _ in range(800)
        ]
        assert np.mean(counts) == pytest.approx(2**4, rel=0.05)

    def test_inclusive_dynamic_stops_only_at_satisficing_equilibria(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(50):
            analysis = SatisficingAnalysis(RandomGames(4, 3).draw(rng))
            outcome = TopKDynamic(analysis, (2,) * 4).run(rng)
            assert not outcome.absorbed or outcome.satisficing


class TestSamplingLogit:
    GAME = CoordinationGame.matrix()

    def test_rule_is_a_distribution_and_has_logit_limit(self) -> None:
        x = np.array([0.3, 0.7])
        assert Simplex.contains(SamplingLogitRule(self.GAME, 5, 0.4)(x))
        big = SamplingLogitRule(self.GAME, 400, 0.4)(x)
        assert np.allclose(big, LogitRule(self.GAME, 0.4)(x), atol=5e-3)

    def test_small_noise_limit_is_sampling_best_response(self) -> None:
        x = np.array([0.4, 0.6])
        assert np.allclose(
            SamplingLogitRule(self.GAME, 5, 0.01)(x),
            SamplingBestResponse(self.GAME, 5)(x),
            atol=1e-6,
        )

    def test_delta_approximation_error_is_second_order(self) -> None:
        xs = [np.array([s, 1 - s]) for s in np.linspace(0.01, 0.99, 50)]

        def error(k: int) -> float:
            exact, approx = (
                SamplingLogitRule(self.GAME, k, 0.5),
                DeltaApproximation(self.GAME, k, 0.5),
            )
            return max(abs(exact(x)[0] - approx(x)[0]) for x in xs)

        assert error(20) / error(80) > 10.0  # O(k^{-2}) would give 16

    def test_approximation_sums_to_one(self) -> None:
        x = np.array([0.25, 0.75])
        assert DeltaApproximation(self.GAME, 10, 0.5)(x).sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_proposition_five_unique(self, k: int) -> None:
        finder = TwoActionFixedPoints(1001)
        for eta in (0.08, 0.2, 0.5, 1.0):
            assert len(finder.find(SamplingLogitRule(self.GAME, k, eta))) == 1

    def test_proposition_five_multiple(self) -> None:
        assert not CoordinationGame.unique_for_all_noise(5)
        assert (
            len(TwoActionFixedPoints(1001).find(SamplingLogitRule(self.GAME, 5, 0.1)))
            == 3
        )


class TestRobustInattention:
    BASE = np.array([0.5, 0.5])

    def test_infinite_robustness_is_standard_ri(self) -> None:
        values = CorrelatedOptions(7.0).utilities()
        robust = GeneralisedArimotoBlahut().solve(
            RobustInattentionProblem(self.BASE, values, 10.0, np.inf)
        )
        standard = BlahutArimotoSolver().solve(
            RationalInattentionProblem(self.BASE, values, 10.0)
        )
        assert np.allclose(robust.marginal, standard.marginal, atol=1e-6)
        assert np.allclose(robust.worst_prior, self.BASE)

    def test_worst_case_prior_is_the_tilt(self) -> None:
        problem = RobustInattentionProblem(
            self.BASE, CorrelatedOptions(7.0).utilities(), 10.0, 5.0
        )
        sol = GeneralisedArimotoBlahut().solve(problem)
        assert np.allclose(
            sol.worst_prior, problem.tilt(problem.state_values(sol.marginal)), atol=1e-8
        )
        assert (
            sol.worst_prior[0] > 0.5
        )  # tilts toward the state where option 1 pays nothing

    def test_no_information_threshold_matches_closed_form(self) -> None:
        # Option 3 enters iff exp(14/θ) > 9/5, i.e. θ < 14 / log(1.8) ≈ 23.8 (paper: "θ ≤ 25").
        values = CorrelatedOptions(7.0).utilities()
        solver = RobustUninformedChoice()
        assert solver.solve(self.BASE, values, 25.0)[0][2] == pytest.approx(
            0.0, abs=1e-9
        )
        p, _ = solver.solve(self.BASE, values, 20.0)
        assert p[2] > 0.05 and p[1] == pytest.approx(0.0, abs=1e-9)

    def test_curvature_drops_option_two(self) -> None:
        # Paper, Fig. 3: option 2 leaves and option 3 enters around γ = 0.2; option 3 only above 0.5.
        solver = GeneralisedArimotoBlahut()
        low = solver.solve(
            RobustInattentionProblem(
                self.BASE, CorrelatedOptions(7.0, 0.1).utilities(), 10.0, np.inf
            )
        )
        high = solver.solve(
            RobustInattentionProblem(
                self.BASE, CorrelatedOptions(7.0, 0.6).utilities(), 10.0, np.inf
            )
        )
        assert low.marginal[1] > 0.1 and low.marginal[2] < 1e-6
        assert high.marginal[2] == pytest.approx(1.0, abs=1e-6)


class TestCorrelatedQRE:
    CHICKEN = NormalFormGame.from_bimatrix(
        np.array([[6.0, 2.0], [7.0, 0.0]]), np.array([[6.0, 7.0], [2.0, 0.0]])
    )

    def test_zero_slack_gives_a_correlated_equilibrium(self) -> None:
        cqre = CorrelatedQRE(self.CHICKEN)
        joint = cqre.joint(Slack.COMMON, [0.0])
        assert cqre.violation(joint) < 1e-7
        assert (
            cqre.mutual_information(joint) > 0.01
        )  # genuinely correlated, not a product

    def test_large_slack_gives_uniform_play(self) -> None:
        joint = CorrelatedQRE(self.CHICKEN).joint(Slack.COMMON, [10.0])
        assert np.allclose(joint, 0.25, atol=1e-8)

    def test_slack_constraint_is_respected(self) -> None:
        cqre = CorrelatedQRE(self.CHICKEN)
        joint = cqre.joint(Slack.COMMON, [0.3])
        assert cqre.violation(joint) <= 0.3 + 1e-7

    def test_max_entropy_beats_other_feasible_points(self) -> None:
        cqre = CorrelatedQRE(self.CHICKEN)
        best = cqre.joint(Slack.COMMON, [0.2])
        entropy = -(best * np.log(best)).sum()
        rng = np.random.default_rng(5)
        for _ in range(500):
            other = rng.dirichlet(np.ones(4)).reshape(2, 2)
            if cqre.violation(other) <= 0.2:
                assert -(other * np.log(other)).sum() <= entropy + 1e-8


class TestSamplingAgents:
    def test_small_samples_lose_cooperation_large_samples_keep_it(self) -> None:
        import numpy as np

        from rationality.replications.sampling_logit import (
            LinearPopulationGame,
            SamplingAgents,
        )

        game = LinearPopulationGame(np.array([[4.0, 0.0], [3.0, 3.0]]))
        start = np.array([0.95, 0.05])
        four = SamplingAgents(game, 4, 0.1, agents=1000).path(start, 150)[-1, 0]
        ten = SamplingAgents(game, 10, 0.1, agents=1000).path(start, 150)[-1, 0]
        assert four < 0.05
        assert ten > 0.9


class TestSamplingExtensions:
    def test_mixed_rule_and_long_run_selection(self) -> None:
        import numpy as np

        from rationality.replications.sampling_logit import (
            BirthDeathSelection,
            LinearPopulationGame,
            MixedSamplingRule,
            SamplingLogitRule,
        )

        game = LinearPopulationGame(np.array([[4.0, 0.0], [3.0, 3.0]]))
        small, large = SamplingLogitRule(game, 3, 0.1), SamplingLogitRule(game, 10, 0.1)
        x = np.array([0.9, 0.1])
        pure = MixedSamplingRule((small, large), (0.0, 1.0))
        assert np.allclose(pure(x), large(x))
        # In the long run a small population spends far more time near all-hare.
        assert BirthDeathSelection(large, 10).log10_time_ratio() > 5
