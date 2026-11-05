"""Verification of symmetric and bimatrix logit QRE on the stag hunt."""
# tests/test_qre.py

## ── Imports ──────────────────────────────────────────────────────────────────

import pytest

from rationality.equilibrium import LogitQRE, SymmetricQRE
from rationality.games import BimatrixGame

## ── Tests ────────────────────────────────────────────────────────────────────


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
