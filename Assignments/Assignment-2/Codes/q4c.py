"""
Question-4(c)
=======
"""

# pyright: standard

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Generic, Literal, Protocol, TypeAlias, TypeVar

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

    def aggregate(self, client_updates: Sequence[State]) -> State: ...


# ── Generic Client & Server Components ───────────────────────────────────────


@dataclass
class Client[State]:
    """Modular Client delegating update policy to an UpdateStrategy."""

    client_id: int
    objective: ObjectiveFunction[State]
    strategy: UpdateStrategy[State]

    def compute_update(self, state: State) -> State:
        return self.strategy.compute_update(state, self.objective)


@dataclass
class AggregationResult[State]:
    state: State
    accepted: list[bool]


@dataclass
class Server[State]:
    """Generic Server coordinating safeguard filtering and update aggregation."""

    aggregator: AggregationStrategy[State]
    safeguard: SafeguardRule[State] | None = None

    def process_updates(
        self, current_state: State, client_updates: Sequence[State]
    ) -> AggregationResult[State]:
        if self.safeguard is None:
            accepted = [True] * len(client_updates)
        else:
            accepted = [
                self.safeguard.is_valid(current_state, update)
                for update in client_updates
            ]

        valid_updates = [
            update
            for update, is_valid in zip(client_updates, accepted, strict=True)
            if is_valid
        ]
        if not valid_updates:
            return AggregationResult(state=current_state, accepted=accepted)

        return AggregationResult(
            state=self.aggregator.aggregate(valid_updates), accepted=accepted
        )


@dataclass
class FederatedSimulator[State]:
    """Generic coordinator driving federated optimization loops."""

    server: Server[State]
    clients: Sequence[Client[State]]

    def run(self, initial_state: State, rounds: int) -> list[State]:
        state: State = initial_state
        states: list[State] = [state]

        for _ in range(rounds):
            # Parallel client update phase
            updates = [client.compute_update(state) for client in self.clients]

            # Server aggregation phase
            aggregate = self.server.process_updates(state, updates)

            states.append(aggregate.state)
        return states


@dataclass
class Metric[State]:
    name: str
    function: Callable[[State], Scalar]

    def evaluate(
        self,
        states: Sequence[State],
    ) -> list[Scalar]:
        return [self.function(state) for state in states]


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

    def aggregate(self, client_updates: Sequence[Vector[N]]) -> Vector[N]:
        return Vector[N](np.mean(client_updates, axis=0))


# ── Visualisation ─────────────────────────────────────────────────────────────

PlotKind = Literal["line", "scatter", "bar"]


@dataclass
class ExperimentSeries:
    """
    A named series of experimental data.
    This class deliberately contains data only. Styling belongs to PlotSpec.
    """

    name: str
    x: Sequence[Scalar]
    y: Sequence[Scalar]

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError(
                f"Series '{self.name}' has mismatched x/y lengths: "
                f"{len(self.x)} != {len(self.y)}"
            )


@dataclass
class PlotSpec:
    """
    Describes one subplot.
    A PlotSpec does not contain experimental data.
    It describes how a collection of ExperimentSeries should be visualized.
    """

    title: str
    x_label: str
    y_label: str

    kind: PlotKind = "line"

    x_scale: str = "linear"
    y_scale: str = "linear"

    grid: bool = True
    legend: bool = True

    figsize: tuple[float, float] = (9.0, 5.0)


@dataclass
class ExperimentResult(Generic[N]):
    """
    Complete result of one experiment.
    The simulator can populate this with whatever measurements are useful.
    """

    name: str
    states: list[Vector[N]]
    metrics: dict[str, list[Scalar]] = field(default_factory=dict)
    accepted_updates: list[list[bool]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def metric(self, name: str) -> list[Scalar]:
        try:
            return self.metrics[name]
        except KeyError as exc:
            available = ", ".join(self.metrics)
            raise KeyError(f"Unknown metric '{name}'. Available: {available}") from exc


@dataclass
class ExperimentVisualizer:
    """General-purpose visualization utility for federated learning experiments."""

    series_colors: dict[str, str] = field(default_factory=dict)
    default_colors: tuple[str, ...] = (
        "crimson",
        "teal",
        "royalblue",
        "darkorange",
        "purple",
        "seagreen",
        "brown",
        "magenta",
    )

    def _color_for(self, name: str, index: int) -> str:
        if name in self.series_colors:
            return self.series_colors[name]
        return self.default_colors[index % len(self.default_colors)]

    def plot(self, series: Sequence[ExperimentSeries], spec: PlotSpec) -> None:
        if not series:
            raise ValueError("Cannot plot an empty collection of series.")

        fig, ax = plt.subplots(figsize=spec.figsize)

        for index, result in enumerate(series):
            color = self._color_for(result.name, index)

            if spec.kind == "line":
                ax.plot(
                    result.x,
                    result.y,
                    label=result.name,
                    color=color,
                    linewidth=2,
                )

            elif spec.kind == "scatter":
                ax.scatter(
                    result.x,
                    result.y,
                    label=result.name,
                    color=color,
                    s=35,
                )

            elif spec.kind == "bar":
                ax.bar(
                    result.x,
                    result.y,
                    label=result.name,
                    color=color,
                    alpha=0.8,
                )

            else:
                raise ValueError(f"Unsupported plot kind: {spec.kind}")

        ax.set_title(spec.title)
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(spec.y_label)

        ax.set_xscale(spec.x_scale)
        ax.set_yscale(spec.y_scale)

        if spec.grid:
            ax.grid(
                True,
                linestyle=":",
                alpha=0.6,
            )

        if spec.legend:
            ax.legend()

        fig.tight_layout()

    def compare_metric(
        self,
        experiments: Sequence[ExperimentResult[N]],
        metric: str,
        *,
        title: str | None = None,
        x_label: str = "Rounds",
        y_label: str | None = None,
    ) -> None:
        """Compare one metric across multiple experiments."""

        series = [
            ExperimentSeries(
                name=experiment.name,
                x=range(len(experiment.metric(metric))),
                y=experiment.metric(metric),
            )
            for experiment in experiments
        ]

        self.plot(
            series,
            PlotSpec(
                title=title or f"{metric} comparison",
                x_label=x_label,
                y_label=y_label or metric,
            ),
        )

    def compare_final_metric(
        self,
        experiments: Sequence[ExperimentResult[N]],
        metric: str,
        *,
        title: str | None = None,
        y_label: str | None = None,
    ) -> None:
        """Compare the final value of a metric across experiments."""

        # A bar chart is more appropriate for final-value comparisons.
        fig, ax = plt.subplots(figsize=(9, 5))

        names = [experiment.name for experiment in experiments]
        values = [experiment.metric(metric)[-1] for experiment in experiments]

        colors = [self._color_for(name, i) for i, name in enumerate(names)]

        ax.bar(
            names,
            values,
            color=colors,
            alpha=0.85,
        )

        ax.set_title(title or f"Final {metric}")
        ax.set_ylabel(y_label or metric)

        ax.grid(
            axis="y",
            linestyle=":",
            alpha=0.6,
        )

        ax.tick_params(axis="x", rotation=20)

        fig.tight_layout()

    def parameter_sweep(
        self,
        parameter_values: Sequence[Scalar],
        metric_values: Sequence[Scalar],
        *,
        parameter_name: str,
        metric_name: str,
        title: str | None = None,
    ) -> None:
        """Visualise the result of sweeping one experimental parameter."""

        if len(parameter_values) != len(metric_values):
            raise ValueError("Parameter and metric arrays must have the same length.")

        self.plot(
            [
                ExperimentSeries(
                    name=metric_name,
                    x=parameter_values,
                    y=metric_values,
                )
            ],
            PlotSpec(
                title=title or f"{metric_name} vs {parameter_name}",
                x_label=parameter_name,
                y_label=metric_name,
                kind="line",
            ),
        )

    def trajectory_2d(
        self,
        trajectories: Sequence[ExperimentResult[N]],
        *,
        target: Vector[N] | None = None,
        fixed_points: Sequence[tuple[str, Vector[N]]] = (),
        title: str = "Model trajectory",
        x_label: str = r"$y_1$",
        y_label: str = r"$y_2$",
    ) -> None:
        """
        Plot 2D model trajectories.

        Each ExperimentResult.states entry is assumed to be a 2D vector.
        """

        fig, ax = plt.subplots(figsize=(8, 7))

        for index, experiment in enumerate(trajectories):
            states = np.asarray(experiment.states)

            if states.ndim != 2 or states.shape[1] != 2:
                raise ValueError("trajectory_2d requires 2-dimensional states.")

            color = self._color_for(
                experiment.name,
                index,
            )

            ax.plot(
                states[:, 0],
                states[:, 1],
                label=experiment.name,
                color=color,
                linewidth=2,
            )

            # Mark initial point.
            ax.scatter(
                states[0, 0],
                states[0, 1],
                color=color,
                marker="o",
                s=60,
            )

            # Mark final point.
            ax.scatter(
                states[-1, 0],
                states[-1, 1],
                color=color,
                marker="X",
                s=90,
            )

        if target is not None:
            ax.scatter(
                target[0],
                target[1],
                color="black",
                marker="*",
                s=180,
                label=r"$a_1$",
                zorder=5,
            )

        for name, point in fixed_points:
            ax.scatter(
                point[0],
                point[1],
                marker="D",
                s=80,
                label=name,
                zorder=5,
            )

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        ax.grid(
            True,
            linestyle=":",
            alpha=0.6,
        )

        ax.legend()
        ax.set_aspect("equal", adjustable="datalim")

        fig.tight_layout()

    def dashboard(
        self,
        experiments: Sequence[ExperimentResult[N]],
        metrics: Sequence[str],
        *,
        titles: Sequence[str] | None = None,
        x_label: str = "Rounds",
    ) -> None:
        """Create a multi-panel comparison of several metrics."""

        if not metrics:
            raise ValueError("At least one metric is required.")

        if titles is not None and len(titles) != len(metrics):
            raise ValueError("titles and metrics must have the same length.")

        n = len(metrics)

        fig, axes = plt.subplots(
            n,
            1,
            figsize=(10, 4 * n),
            squeeze=False,
        )

        for row, metric in enumerate(metrics):
            ax = axes[row, 0]

            for index, experiment in enumerate(experiments):
                values = experiment.metric(metric)
                color = self._color_for(
                    experiment.name,
                    index,
                )

                ax.plot(
                    range(len(values)),
                    values,
                    label=experiment.name,
                    color=color,
                    linewidth=2,
                )

            ax.set_title(titles[row] if titles is not None else metric)
            ax.set_xlabel(x_label)
            ax.set_ylabel(metric)

            ax.grid(
                True,
                linestyle=":",
                alpha=0.6,
            )

            ax.legend()

        fig.tight_layout()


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
    base_states = sim_base.run(initial_state=y_init, rounds=rounds)
    base_result = ExperimentResult(
        name="Base FedAvg",
        states=base_states,
        metrics={
            "f1": [f1_objective(y) for y in base_states],
            "distance_to_a1": [
                Scalar(np.linalg.norm(y - objectives[0].target)) for y in base_states
            ],
        },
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
    strat_states = sim_strat.run(initial_state=y_init, rounds=rounds)
    strat_result = ExperimentResult(
        name="Strategic FedAvg",
        states=strat_states,
        metrics={
            "f1": [f1_objective(y) for y in strat_states],
            "distance_to_a1": [
                Scalar(np.linalg.norm(y - objectives[0].target)) for y in strat_states
            ],
        },
    )

    # 3. Render Results
    visualizer = ExperimentVisualizer()
    experiments = [base_result, strat_result]

    visualizer.compare_metric(
        experiments, "f1", title=r"Client 1 objective $f_1(y_k)$", y_label=r"$f_1(y_k)$"
    )
    visualizer.compare_metric(
        experiments,
        "distance_to_a1",
        title=r"Distance to client 1 minimizer",
        y_label=r"$\|y_k-a_1\|$",
    )
    visualizer.compare_final_metric(experiments, "f1", title="Final client 1 objective")
    visualizer.trajectory_2d(experiments, target=objectives[0].target)
    plt.show()


if __name__ == "__main__":
    main()
