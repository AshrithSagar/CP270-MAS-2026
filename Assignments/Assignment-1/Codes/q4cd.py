"""
Question-4 (c) & (d)
====================
Numerical simulation of consensus dynamics under delayed node update bug.
Compares standard discrete-time consensus with the delayed updating system
and verifies the analytical stationary distribution w.
"""

# pyright: standard

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from typing import Final, TypeAlias, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table
from typingkit.numpy import TypedNDArray

# ── Typings ───────────────────────────────────────────────────────────────────

npDType = np.float64
N = TypeVar("N", bound=int, default=int)
Vector: TypeAlias = TypedNDArray[tuple[N], np.dtype[npDType]]
Matrix: TypeAlias = TypedNDArray[tuple[N, N], np.dtype[npDType]]

# ── Setup & Constants ─────────────────────────────────────────────────────────

console: Final[Console] = Console()

SEED: Final[int] = 2026
random.seed(SEED)
np.random.seed(SEED)

## ── Theoretical Solvers ───────────────────────────────────────────────────────


def compute_stationary_distribution(M: Matrix) -> Vector:
    """Compute normalized left eigenvector w^T of row-stochastic matrix M s.t.

    w^T M = w^T, w >= 0, sum(w) = 1.
    """
    eigenvalues, eigenvectors = np.linalg.eig(M.T)

    # Find eigenvalue closest to 1.0
    idx = int(np.argmin(np.abs(eigenvalues - 1.0)))
    w_raw = np.real(eigenvectors[:, idx])

    # Ensure non-negative entries and sum to 1
    if np.sum(w_raw) < 0:
        w_raw = -w_raw

    w: Vector = Vector(w_raw / np.sum(w_raw))
    return w


## ── Dynamics Simulators ──────────────────────────────────────────────────────


def simulate_nominal_consensus(A: Matrix, x0: Vector, steps: int) -> NDArray:
    """Simulate standard system: x(k+1) = A * x(k)."""
    n = len(x0)
    history = np.zeros((steps + 1, n), dtype=npDType)
    history[0] = x0.copy()

    x_k = x0.copy()
    for k in range(steps):
        x_k = Vector(A @ x_k)
        history[k + 1] = x_k.copy()

    return history


def simulate_delayed_consensus(A: Matrix, x0: Vector, steps: int) -> NDArray:
    """Simulate modified system from part (c):

    Node 1 updates only on even steps 2k based on x(2k-2).
    Nodes 2..n update normally at every step.
    """
    n = len(x0)
    history = np.zeros((steps + 1, n), dtype=npDType)
    history[0] = x0.copy()

    x_k = x0.copy()

    for k in range(steps):
        x_next = np.zeros_like(x_k)

        # Nodes 2..n update normally
        x_next[1:] = (A @ x_k)[1:]

        # Node 1 update rule
        if k % 2 == 0:
            # Odd time step transition (2k -> 2k+1): Node 1 holds state
            x_next[0] = x_k[0]
        else:
            # Even time step transition (2k+1 -> 2k+2): Node 1 updates using x(2k)
            x_prev_even = history[k - 1]
            x_next[0] = np.dot(A[0, :], x_prev_even)

        history[k + 1] = x_next
        x_k = x_next

    return history


## ── Visualization ────────────────────────────────────────────────────────────


def plot_consensus_comparison(
    hist_nominal: NDArray,
    hist_delayed: NDArray,
    val_nominal: float,
    val_delayed: float,
) -> None:
    """Plot trajectories for nominal vs delayed bug system."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    steps = hist_nominal.shape[0] - 1
    time = np.arange(steps + 1)
    n_nodes = hist_nominal.shape[1]

    colors = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]

    # 1. Nominal Trajectories
    for i in range(n_nodes):
        ax1.plot(
            time,
            hist_nominal[:, i],
            label=f"Node {i + 1}",
            color=colors[i % len(colors)],
            linewidth=2.0,
        )
    ax1.axhline(
        val_nominal,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Consensus ({val_nominal:.4f})",
    )
    ax1.set_title("(b) Standard Consensus System", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Time step $k$")
    ax1.set_ylabel("State $x_i(k)$")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="best")

    # 2. Delayed Trajectories (Bugged Node 1)
    for i in range(n_nodes):
        ax2.plot(
            time,
            hist_delayed[:, i],
            label=f"Node {i + 1}",
            color=colors[i % len(colors)],
            linewidth=2.0,
            drawstyle="steps-post" if i == 0 else "default",
        )
    ax2.axhline(
        val_delayed,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Consensus ({val_delayed:.4f})",
    )
    ax2.set_title("(c) Delayed Node 1 Consensus System", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Time step $k$")
    ax2.set_ylabel("State $x_i(k)$")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="best")

    fig.suptitle(
        "Question 4: Consensus Dynamics Verification", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.show()


## ── Main Execution ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    console.rule("Question 4 (d): Consensus Verification")

    A: Matrix = Matrix(
        [
            [0.4, 0.6, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.5],
            [0.0, 0.6, 0.4, 0.0],
            [0.0, 0.0, 0.8, 0.2],
        ],
        dtype=npDType,
    )

    # Construct 2-step Transition Matrix A_even * A_odd
    A_odd: Matrix = A.copy()
    A_odd[0, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=npDType)
    A_even: Matrix = A.copy()
    A_2step: Matrix = Matrix(A_even @ A_odd)

    # Arbitrary initial state
    x0: Vector = Vector([10.0, 2.0, -5.0, 7.0], dtype=npDType)

    # 2. Theoretical Analysis
    w_nominal = compute_stationary_distribution(A)
    w_delayed = compute_stationary_distribution(A_2step)

    target_nominal = float(w_nominal @ x0)
    target_delayed = float(w_delayed @ x0)

    # 3. Dynamic Simulations
    steps = 40
    hist_nominal = simulate_nominal_consensus(A, x0, steps)
    hist_delayed = simulate_delayed_consensus(A, x0, steps)

    sim_final_nominal = hist_nominal[-1, 0]
    sim_final_delayed = hist_delayed[-1, 0]

    # 4. Results
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property / System", style="dim")
    table.add_column("Nominal System (b)")
    table.add_column("Delayed System (c/d)")

    table.add_row(
        "Stationary Left Vector w^T",
        np.array2string(w_nominal, precision=4),
        np.array2string(w_delayed, precision=4),
    )
    table.add_row(
        "Theoretical Consensus w^T x_0",
        f"{target_nominal:.6f}",
        f"{target_delayed:.6f}",
    )
    table.add_row(
        "Simulated Value x(k=40)",
        f"{sim_final_nominal:.6f}",
        f"{sim_final_delayed:.6f}",
    )
    table.add_row(
        "Theoretical vs Sim Error",
        f"{abs(target_nominal - sim_final_nominal):.2e}",
        f"{abs(target_delayed - sim_final_delayed):.2e}",
    )

    console.print(table)

    plot_consensus_comparison(
        hist_nominal, hist_delayed, target_nominal, target_delayed
    )
