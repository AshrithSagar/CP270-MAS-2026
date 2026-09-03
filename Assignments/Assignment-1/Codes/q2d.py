"""
Question-2 (iv)
==============
Implement the Jacobi relaxation algorithm using a computer language of your choice and test it for different A and b.
Illustrate the convergence to the solution of Ax = b through plots.
"""

# pyright: standard

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from typing import Final, TypeAlias, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from rich.table import Table
from typingkit.numpy import TypedNDArray

# ── Typings ───────────────────────────────────────────────────────────────────

npDType = np.float64
N = TypeVar("N", bound=int, default=int)
Vector: TypeAlias = TypedNDArray[tuple[N], np.dtype[npDType]]
Matrix: TypeAlias = TypedNDArray[tuple[N, N], np.dtype[npDType]]

# ── Utils ─────────────────────────────────────────────────────────────────────

console: Final[Console] = Console()

SEED: Final[int] = 2026
random.seed(SEED)
np.random.seed(SEED)


## ── Jacobi Relaxation Core ───────────────────────────────────────────────────


def compute_spectral_radius(A: Matrix) -> float:
    """Compute the spectral radius of the Jacobi iteration matrix M = I - D^{-1}A."""
    _D = np.diag(np.diag(A))
    D_inv = np.diag(1.0 / np.diag(A))
    M = np.eye(A.shape[0]) - D_inv @ A
    eigenvalues = np.linalg.eigvals(M)
    return float(np.max(np.abs(eigenvalues)))  # type: ignore  # pyright: ignore[reportAny]


def jacobi_relaxation(
    A: Matrix,
    b: Vector,
    x0: Vector | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[Vector, list[Vector], list[float]]:
    """Perform Jacobi relaxation iteration for Ax = b.

    Returns:
        x_final: Final estimated solution vector.
        history: Sequence of state vectors x(k) across iterations.
        residuals: Sequence of norm residuals ||Ax(k) - b||_2.
    """
    n: int = A.shape[0]
    x_k: Vector
    if x0 is None:
        x_k = Vector(np.zeros(n, dtype=npDType))
    else:
        x_k = x0.copy()

    history: list[Vector] = [x_k.copy()]
    residuals: list[float] = [float(np.linalg.norm(A @ x_k - b))]

    D_diag: Vector = Vector(np.diag(A))
    R: Matrix = Matrix(A - np.diag(D_diag))

    for _ in range(max_iter):
        # Component-wise Jacobi update: x_{k+1} = D^{-1} * (b - R * x_k)
        x_next: Vector = Vector((b - R @ x_k) / D_diag)
        history.append(x_next.copy())

        res = float(np.linalg.norm(A @ x_next - b))
        residuals.append(res)

        if res < tol:
            break

        x_k = x_next

    return history[-1], history, residuals


## ── Visualization ────────────────────────────────────────────────────────────


def plot_convergence(
    history: list[Vector],
    residuals: list[float],
    x_exact: Vector,
    title: str = "Jacobi Relaxation Convergence",
) -> None:
    """Plot convergence trajectories of x(k) and residual ||Ax(k) - b||_2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    history_arr = np.array(history)
    n_nodes = history_arr.shape[1]
    iterations = np.arange(len(history))

    # Plot 1: State Component Trajectories x_i(k)
    for i in range(n_nodes):
        ax1.plot(
            iterations,
            history_arr[:, i],
            label=f"$x_{i + 1}(k)$",
            linewidth=2.0,
        )
        ax1.axhline(
            x_exact[i],
            color="black",
            linestyle="--",
            alpha=0.4,
            linewidth=1.2,
        )

    ax1.set_title("State Components $x_i(k)$ over Time", fontsize=12, pad=10)
    ax1.set_xlabel("Iteration Step $k$")
    ax1.set_ylabel("Value")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="best")

    # Plot 2: Residual Norm ||Ax(k) - b||_2 (Log Scale)
    ax2.semilogy(
        iterations,
        residuals,
        color="#D62828",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="$\\|Ax(k) - b\\|_2$",
    )
    ax2.set_title("Residual Norm Convergence (Log Scale)", fontsize=12, pad=10)
    ax2.set_xlabel("Iteration Step $k$")
    ax2.set_ylabel("Residual Norm (Log Scale)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="best")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


## ── Test Generators ──────────────────────────────────────────────────────────


def get_explicit_test_cases() -> list[tuple[str, Matrix, Vector]]:
    """Return explicit test scenarios covering convergent and divergent setups."""
    # Case 1: Strictly Row Diagonally Dominant (Convergent)
    A1 = Matrix(
        [
            [5.0, -1.0, 1.0, 0.0],
            [-1.0, 6.0, -2.0, 1.0],
            [1.0, -2.0, 7.0, -1.0],
            [0.0, 1.0, -1.0, 4.0],
        ],
        dtype=npDType,
    )
    b1 = Vector([5.0, 10.0, 12.0, 8.0], dtype=npDType)

    # Case 2: Convergent Matrix without Row Diagonal Dominance (rho < 1)
    A2 = Matrix(
        [
            [2.0, 1.0, 1.0],
            [2.0, 3.0, 1.0],
            [-1.0, 1.0, 2.0],
        ],
        dtype=npDType,
    )
    b2 = Vector([4.0, 6.0, 2.0], dtype=npDType)

    # Case 3: Non-Convergent Matrix (rho > 1)
    A3 = Matrix(
        [
            [1.0, 2.0, -2.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=npDType,
    )
    b3 = Vector([1.0, 3.0, 5.0], dtype=npDType)

    return [
        ("Strictly Diagonally Dominant Matrix (rho < 1)", A1, b1),
        ("Non-Diagonally Dominant but Convergent (rho < 1)", A2, b2),
        ("Non-Convergent Matrix Setup (rho > 1)", A3, b3),
    ]


if __name__ == "__main__":
    cases = get_explicit_test_cases()

    for i, (name, A, b) in enumerate(cases, start=1):
        console.rule(f"Case {i}: {name}")

        rho = compute_spectral_radius(A)
        x_exact = Vector(np.linalg.solve(A, b))
        x_final, history, residuals = jacobi_relaxation(A, b, max_iter=40)

        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Property", style="dim")
        table.add_column("Value")

        table.add_row("Spectral Radius ρ(I - D⁻¹A)", f"{rho:.4f}")
        table.add_row("Convergence Status", "CONVERGED" if rho < 1 else "DIVERGED")
        table.add_row("Exact Solution x*", np.array2string(x_exact, precision=4))
        table.add_row("Jacobi Estimate x(k)", np.array2string(x_final, precision=4))
        table.add_row("Final Residual ||Ax - b||", f"{residuals[-1]:.4e}")

        console.print(table)
        plot_convergence(history, residuals, x_exact, title=name)

## ─────────────────────────────────────────────────────────────────────────────
