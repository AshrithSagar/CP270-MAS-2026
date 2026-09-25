"""
Question-4(c)
=======
"""

# pyright: standard

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Generic, Protocol, TypeAlias, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from typingkit.numpy import TypedNDArray

# ── Typings ───────────────────────────────────────────────────────────────────

N = TypeVar("N", bound=int, default=int)

npDType = np.float64
Scalar = float
Vector: TypeAlias = TypedNDArray[tuple[N], np.dtype[npDType]]
Matrix: TypeAlias = TypedNDArray[tuple[N, N], np.dtype[npDType]]

# ── Utils ─────────────────────────────────────────────────────────────────────

console: Final[Console] = Console()

SEED: Final[int] = 2026
random.seed(SEED)
np.random.seed(SEED)

## ── Core ─────────────────────────────────────────────────────────────────────


class ObjectiveFunction[State](Protocol):
    """Generic interface for local objective functions (Client-side only)."""

    def evaluate(self, state: State) -> Scalar: ...
    def gradient(self, state: State) -> State: ...


class UpdateStrategy[State](Protocol):
    """Pluggable local update policy for federated clients."""

    def compute_update(
        self, state: State, objective: ObjectiveFunction[State]
    ) -> State: ...


class SafeguardRule[State](Protocol):
    """Interface for verifying client update validity using server-observable state."""

    def is_valid(self, current_state: State, candidate_update: State) -> bool: ...


class AggregationStrategy[State](Protocol):
    """Interface for server aggregation algorithms."""

    def aggregate(
        self,
        current_state: State,
        client_updates: Sequence[State],
        safeguard: SafeguardRule[State] | None,
    ) -> State: ...


# ── Generic Client & Server Components ───────────────────────────────────────


@dataclass
class Client[State]:
    """Modular Client delegating update policy to an UpdateStrategy."""

    client_id: int
    objective: ObjectiveFunction[State]
    strategy: UpdateStrategy[State]

    def compute_update(self, y_k: State) -> State:
        return self.strategy.compute_update(y_k, self.objective)


@dataclass
class Server[State]:
    """Generic Server coordinating safeguard filtering and update aggregation."""

    aggregator: AggregationStrategy[State]
    safeguard: SafeguardRule[State] | None = None

    def process_updates(
        self,
        y_k: State,
        client_updates: Sequence[State],
    ) -> State:
        return self.aggregator.aggregate(
            current_state=y_k,
            client_updates=client_updates,
            safeguard=self.safeguard,
        )


@dataclass
class FederatedSimulator[State]:
    """Generic coordinator driving federated optimization loops."""

    server: Server[State]
    clients: Sequence[Client[State]]

    def run(
        self,
        initial_state: State,
        rounds: int,
        metric_fn: Callable[[State], Scalar],
    ) -> tuple[State, list[Scalar]]:
        state = initial_state
        history: list[Scalar] = []

        for _ in range(rounds):
            history.append(metric_fn(state))

            # Parallel client update phase
            updates = [client.compute_update(state) for client in self.clients]

            # Server aggregation phase
            state = self.server.process_updates(
                y_k=state,
                client_updates=updates,
            )

        return state, history


# ── Concrete Domain Implementations ───────────────────────────────────────────


@dataclass(frozen=True)
class QuadraticObjective(ObjectiveFunction[Vector[N]]):
    """Quadratic loss function f_i(x) = 0.5 * (x - a_i)^T H_i (x - a_i)."""

    hessian: Matrix[N]
    target: Vector[N]

    def evaluate(self, state: Vector[N]) -> Scalar:
        diff = Vector[N](state - self.target)
        return Scalar(0.5 * diff.T @ self.hessian @ diff)

    def gradient(self, state: Vector[N]) -> Vector[N]:
        return Vector[N](self.hessian @ (state - self.target))


@dataclass
class StandardGradientStrategy(UpdateStrategy[Vector[N]]):
    """Unbiased local gradient descent step with encapsulated step_size."""

    step_size: Scalar = 0.05

    def compute_update(
        self,
        state: Vector[N],
        objective: ObjectiveFunction[Vector[N]],
    ) -> Vector[N]:
        grad = objective.gradient(state)
        return Vector[N](state - self.step_size * grad)


@dataclass
class ScaledGradientStrategy(UpdateStrategy[Vector[N]]):
    """Strategy scaling steps based on a multiplier and threshold condition."""

    step_size: Scalar = 0.05
    scaling_multiplier: Scalar = 2.5
    threshold: Scalar = 1e-6

    def compute_update(
        self,
        state: Vector[N],
        objective: ObjectiveFunction[Vector[N]],
    ) -> Vector[N]:
        grad = objective.gradient(state)
        grad_norm = Scalar(np.linalg.norm(grad))
        alpha = self.scaling_multiplier if grad_norm > self.threshold else 1.0
        return Vector[N](state - self.step_size * alpha * grad)


@dataclass
class RelativeSafeguard[State: Vector[Any]](SafeguardRule[State]):
    """
    Validates updates against a dynamic threshold function threshold(y_k):
    Checks: ||x_i(k+1) - y(k)|| <= threshold(y(k))
    """

    threshold_fn: Callable[[State], Scalar]

    def is_valid(
        self,
        current_state: State,
        candidate_update: State,
    ) -> bool:
        allowed_threshold = self.threshold_fn(current_state)
        deviation = Scalar(np.linalg.norm(candidate_update - current_state))
        return deviation <= allowed_threshold


class MeanAggregator(AggregationStrategy[Vector[N]]):
    """Aggregates valid client updates via arithmetic mean."""

    def aggregate(
        self,
        current_state: Vector[N],
        client_updates: Sequence[Vector[N]],
        safeguard: SafeguardRule[Vector[N]] | None,
    ) -> Vector[N]:
        if safeguard is None:
            return Vector[N](np.mean(client_updates, axis=0))

        valid_updates = [
            candidate_update
            for candidate_update in client_updates
            if safeguard.is_valid(current_state, candidate_update)
        ]

        if not valid_updates:
            return current_state

        return Vector[N](np.mean(valid_updates, axis=0))


# ── Visualisation ─────────────────────────────────────────────────────────────


@dataclass
class ExperimentResult:
    """Holds simulation data for rendering."""

    label: str
    color: str
    history: list[Scalar]


class ExperimentVisualizer:
    """Encapsulates plotting configurations."""

    @staticmethod
    def render(
        results: Sequence[ExperimentResult],
        title: str = "FL Experiment",
        ylabel: str = r"$f_1(y)$",
    ) -> None:
        plt.figure(figsize=(9, 5))
        for result in results:
            plt.plot(
                result.history, label=result.label, color=result.color, linewidth=2
            )
        plt.title(title)
        plt.xlabel("Rounds")
        plt.ylabel(ylabel)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.show()


## ── Main ─────────────────────────────────────────────────────────────────────


def build_random_quadratic(dim: N) -> QuadraticObjective[N]:
    """Generates random positive definite quadratic objectives."""
    A = Matrix[N](np.random.randn(dim, dim))
    H_i = Matrix[N](A.T @ A + np.eye(dim))
    a_i = Vector[N](np.random.uniform(-5, 5, size=(dim,)))
    return QuadraticObjective[N](hessian=H_i, target=a_i)


def main(
    dim: N = 2,  # type: ignore[assignment]
    num_clients: int = 5,  # m
    step_size: Scalar = 0.05,  # eta
    rounds: int = 150,
    scaling_multiplier: Scalar = 2.5,  # alpha
) -> None:
    y_init = Vector[N](np.random.uniform(-10, 10, size=(dim,)))
    objectives = [build_random_quadratic(dim) for _ in range(num_clients)]
    f1_objective = objectives[0].evaluate

    # 1. Base Strategy Assembly
    sim_base = FederatedSimulator[Vector[N]](
        server=Server[Vector[N]](aggregator=MeanAggregator[N]()),
        clients=[
            Client[Vector[N]](
                client_id=i,
                objective=objectives[i],
                strategy=StandardGradientStrategy[N](step_size),
            )
            for i in range(num_clients)
        ],
    )
    _, f1_base = sim_base.run(
        initial_state=y_init, rounds=rounds, metric_fn=f1_objective
    )

    # 2. Strategic Strategy Assembly
    sim_strat = FederatedSimulator[Vector[N]](
        server=Server[Vector[N]](
            aggregator=MeanAggregator[N](),
            safeguard=RelativeSafeguard[Vector[N]](
                threshold_fn=lambda y: Scalar(0.1 * np.linalg.norm(y))
            ),
        ),
        clients=(
            [
                Client[Vector[N]](
                    client_id=0,
                    objective=objectives[0],
                    strategy=ScaledGradientStrategy[N](step_size, scaling_multiplier),
                )
            ]
            + [
                Client[Vector[N]](
                    client_id=i,
                    objective=objectives[i],
                    strategy=StandardGradientStrategy[N](step_size),
                )
                for i in range(1, num_clients)
            ]
        ),
    )
    _, f1_strat = sim_strat.run(
        initial_state=y_init, rounds=rounds, metric_fn=f1_objective
    )

    # 3. Render Results
    ExperimentVisualizer.render(
        results=[
            ExperimentResult(
                label="Base FedAvg (Honest)",
                color="crimson",
                history=f1_base,
            ),
            ExperimentResult(
                label=f"Strategic Client 1 (alpha={scaling_multiplier})",
                color="teal",
                history=f1_strat,
            ),
        ],
        title="Impact of Strategic Scaling on Client 1 Objective",
    )


if __name__ == "__main__":
    main()
