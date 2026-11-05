"""Verification of cognitive hierarchy against the hand-computed 2/3-game table."""
# tests/test_ch.py

## ── Imports ──────────────────────────────────────────────────────────────────

import pytest

from rationality.bounded import CognitiveHierarchy, Poisson
from rationality.core import ArgMax, Logit
from rationality.games import TwoThirdsGame

## ── Constants ────────────────────────────────────────────────────────────────

GRID_TOL: float = 0.1  # action grid has step 0.1 on [0, 100]
TAU: float = 1.5

## ── Tests ────────────────────────────────────────────────────────────────────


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
