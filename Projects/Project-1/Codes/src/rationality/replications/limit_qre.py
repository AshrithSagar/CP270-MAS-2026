"""Compte (2025), *Endogenous Barriers to Learning* (arXiv 2306.16904 v2).

Players use logit responses h_β(u) ∝ exp(β u) to raw (unnormalised) payoffs. Starting at β = 0
(uniform play), precision rises in small steps; at each step play must settle at a locally stable
fixed point of the discrete-time logit-response map φ_β. The *limit precision* β* is the first β at
which this fails, and the *limit QRE* p* is play there. Precision is thus fixed by the game's
stability rather than fitted.

All games used here are symmetric two-player games given by the row player's matrix A.
On the symmetric branch the two-player map has Jacobian [[0, M], [M, 0]] with
M = β (diag(p) − p pᵀ) A, whose eigenvalues are ±eig(M); so local stability of the two-player
iteration is equivalent to the spectral radius of M being below one. We follow the branch with
Newton's method and locate β* as the first β where that spectral radius reaches one, refined by
bisection. (Compte uses r̄ < 1 as the sufficient condition and, for generic games with a unique
QRE, identifies β* with its first crossing; his Proposition 1.)
"""
# src/rationality/replications/limit_qre.py

from dataclasses import dataclass, field

import numpy as np

from ..models import Simplex
from ..models.simplex import Matrix, Vector


@dataclass(frozen=True)
class SymmetricGameSpec:
    """A symmetric two-player game: `payoffs[i, j]` is the payoff of action i against j; `actions` labels them."""

    name: str
    payoffs: Matrix
    actions: Vector


class CompteGames:
    """The games of Compte's applications, as specified in his text."""

    @staticmethod
    def centipede(share: float = 0.7, horizon: int = 100) -> SymmetricGameSpec:
        """Exit times t ∈ {1..T}, linear pie S(τ) = τ at τ = min(t_i, t_j).

        The earlier exiter gets a·S(τ), the other (1 − a)·S(τ); equal exits split the pie equally.
        """
        t = np.arange(1, horizon + 1, dtype=float)
        mine, theirs = np.meshgrid(t, t, indexing="ij")
        pie = np.minimum(mine, theirs)
        payoffs = np.where(
            mine < theirs,
            share * pie,
            np.where(mine > theirs, (1 - share) * pie, pie / 2),
        )
        return SymmetricGameSpec(f"centipede (a={share:g})", payoffs, t)

    @staticmethod
    def travelers_dilemma(
        penalty: float = 10.0, low: int = 80, high: int = 200
    ) -> SymmetricGameSpec:
        """Claims t ∈ {low..high}; τ = min claim; lower claimant gets τ + Δ, higher τ − Δ, equal τ."""
        t = np.arange(low, high + 1, dtype=float)
        mine, theirs = np.meshgrid(t, t, indexing="ij")
        tau = np.minimum(mine, theirs)
        payoffs = tau + penalty * np.sign(theirs - mine)
        return SymmetricGameSpec(f"traveler's dilemma (Δ={penalty:g})", payoffs, t)

    @staticmethod
    def money_request(bonus: float = 20.0) -> SymmetricGameSpec:
        """Arad–Rubinstein 11–20 game: claim t, plus `bonus` if t is exactly one below the other claim."""
        t = np.arange(11, 21, dtype=float)
        mine, theirs = np.meshgrid(t, t, indexing="ij")
        payoffs = mine + bonus * (mine == theirs - 1)
        return SymmetricGameSpec("11–20 game", payoffs, t)

    @staticmethod
    def stag_hunt() -> SymmetricGameSpec:
        return SymmetricGameSpec(
            "stag hunt", np.array([[4.0, 0.0], [3.0, 3.0]]), np.array([0.0, 1.0])
        )


@dataclass(frozen=True)
class LogitMap:
    """φ_β(p) = softmax(β A p) on the symmetric branch, with its Jacobian."""

    payoffs: Matrix
    precision: float

    def __call__(self, p: Vector) -> Vector:
        return Simplex.softmax(self.precision * (self.payoffs @ p))

    def jacobian(self, p: Vector) -> Matrix:
        image = self(p)
        covariance = np.diag(image) - np.outer(image, image)
        return self.precision * covariance @ self.payoffs

    def spectral_radius(self, p: Vector) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.jacobian(p)))))


@dataclass(frozen=True)
class FixedPointNewton:
    """Newton's method for p = φ(p), started from a nearby point."""

    tolerance: float = 1e-12
    iterations: int = 100

    def solve(self, logit: LogitMap, start: Vector) -> Vector | None:
        p = start.copy()
        size = p.size
        for _ in range(self.iterations):
            residual = logit(p) - p
            if float(np.abs(residual).max()) < self.tolerance:
                return p
            system = logit.jacobian(p) - np.eye(size)
            try:
                step = np.linalg.solve(system, -residual)
            except np.linalg.LinAlgError:
                return None
            p = np.clip(p + step, 1e-300, None)
            p = p / p.sum()
        return None


@dataclass
class LimitQRE:
    precision: float
    strategy: Vector
    barrier_found: bool
    path_precision: list[float] = field(default_factory=list)
    path_radius: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class LimitPrecisionSearch:
    """Raise β from 0 in steps of `step`, follow the branch, stop at the first loss of stability."""

    step: float
    max_precision: float = 10.0
    refinements: int = 40

    def run(self, payoffs: Matrix) -> LimitQRE:
        newton = FixedPointNewton()
        p = Simplex.uniform(payoffs.shape[0])
        result = LimitQRE(0.0, p, False)
        beta = 0.0
        while beta + self.step <= self.max_precision:
            candidate_beta = beta + self.step
            logit = LogitMap(payoffs, candidate_beta)
            q = newton.solve(logit, p)
            radius = logit.spectral_radius(q) if q is not None else np.inf
            if q is None or radius >= 1.0:
                beta, p = self._refine(payoffs, beta, p, candidate_beta)
                result.precision, result.strategy, result.barrier_found = beta, p, True
                return result
            beta, p = candidate_beta, q
            result.path_precision.append(beta)
            result.path_radius.append(radius)
        result.precision, result.strategy = beta, p
        return result

    def _refine(
        self, payoffs: Matrix, stable: float, p: Vector, unstable: float
    ) -> tuple[float, Vector]:
        """Bisection on β between the last stable and the first unstable step."""
        newton = FixedPointNewton()
        for _ in range(self.refinements):
            middle = 0.5 * (stable + unstable)
            logit = LogitMap(payoffs, middle)
            q = newton.solve(logit, p)
            if q is not None and logit.spectral_radius(q) < 1.0:
                stable, p = middle, q
            else:
                unstable = middle
        return stable, p
