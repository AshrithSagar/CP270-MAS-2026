"""
Question-4
=======
Focus is mainly on part-(c).
Part-(d) involving simulations for some standard federated learning data sets is not attempted.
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


## ── Generic Client & Server Components ───────────────────────────────────────

# ── Client ────────────────────────────────────────────────────────────────────


@dataclass
class Client[State]:
    """Modular Client delegating update policy to an UpdateStrategy."""

    client_id: int
    objective: ObjectiveFunction[State]
    strategy: UpdateStrategy[State]

    def compute_update(self, state: State) -> State:
        return self.strategy.compute_update(state, self.objective)


# ── Server ────────────────────────────────────────────────────────────────────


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


# ── Federated Simulations ─────────────────────────────────────────────────────


@dataclass
class FederatedRun[State]:
    states: list[State]
    client_updates: list[list[State]]
    accepted_updates: list[list[bool]]


@dataclass
class FederatedSimulator[State]:
    """Generic coordinator driving federated optimization loops."""

    server: Server[State]
    clients: Sequence[Client[State]]

    def run(self, initial_state: State, rounds: int) -> FederatedRun[State]:
        state: State = initial_state
        states: list[State] = [state]
        client_updates: list[list[State]] = []
        accepted_updates: list[list[bool]] = []

        for _ in range(rounds):
            updates = [client.compute_update(state) for client in self.clients]
            aggregation = self.server.process_updates(
                current_state=state, client_updates=updates
            )
            client_updates.append(list(updates))
            accepted_updates.append(aggregation.accepted)
            state = aggregation.state
            states.append(state)
        return FederatedRun(states, client_updates, accepted_updates)


@dataclass
class Metric[State]:
    name: str
    function: Callable[[State], Scalar]

    def evaluate(self, states: Sequence[State]) -> list[Scalar]:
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
    Complete record of one federated learning experiment.
    - states[k] is the server model y(k).
    - client_updates[k][i] is the update proposed by client i during round k.
    - accepted_updates[k][i] says whether client i's update was accepted by the server during round k.
    """

    name: str
    states: list[Vector[N]]
    client_updates: list[list[Vector[N]]] = field(default_factory=list)
    accepted_updates: list[list[bool]] = field(default_factory=list)
    metrics: dict[str, list[Scalar]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def metric(self, name: str) -> list[Scalar]:
        try:
            return self.metrics[name]
        except KeyError as exc:
            available = ", ".join(self.metrics)
            raise KeyError(f"Unknown metric '{name}'. Available: {available}") from exc

    @property
    def rounds(self) -> int:
        return len(self.states) - 1

    @property
    def final_state(self) -> Vector[N]:
        return self.states[-1]

    def acceptance_rate(self, client_id: int) -> Scalar:
        if not self.accepted_updates:
            return Scalar(1.0)
        accepted = [
            round_acceptance[client_id] for round_acceptance in self.accepted_updates
        ]
        return Scalar(np.mean(accepted))

    def rejection_rate(self, client_id: int) -> Scalar:
        return Scalar(1.0 - self.acceptance_rate(client_id))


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
        plt.show()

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
        plt.show()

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

    def alpha_sweep(
        self,
        experiments: Sequence[ExperimentResult[N]],
        metric: str,
        *,
        title: str | None = None,
        y_label: str | None = None,
    ) -> None:
        """Plot final metric against alpha stored in experiment metadata."""

        if not experiments:
            raise ValueError("At least one experiment is required.")

        alphas: list[Scalar] = []

        for experiment in experiments:
            try:
                alpha = Scalar(experiment.metadata["alpha"])
            except KeyError as exc:
                raise KeyError(
                    f"Experiment '{experiment.name}' has no 'alpha' metadata."
                ) from exc

            alphas.append(alpha)

        values = [Scalar(experiment.metric(metric)[-1]) for experiment in experiments]

        self.parameter_sweep(
            parameter_values=alphas,
            metric_values=values,
            parameter_name=r"$\alpha$",
            metric_name=y_label or metric,
            title=title or f"Final {metric} vs alpha",
        )

    def alpha_acceptance_sweep(
        self,
        experiments: Sequence[ExperimentResult[N]],
        client_id: int,
        *,
        title: str | None = None,
    ) -> None:
        """Plot overall acceptance rate against alpha."""

        if not experiments:
            raise ValueError("At least one experiment is required.")

        alphas: list[Scalar] = []
        rates: list[Scalar] = []

        for experiment in experiments:
            try:
                alpha = Scalar(experiment.metadata["alpha"])
            except KeyError as exc:
                raise KeyError(
                    f"Experiment '{experiment.name}' has no 'alpha' metadata."
                ) from exc

            alphas.append(alpha)
            rates.append(experiment.acceptance_rate(client_id))

        self.parameter_sweep(
            parameter_values=alphas,
            metric_values=rates,
            parameter_name=r"$\alpha$",
            metric_name="Acceptance rate",
            title=title or f"Client {client_id + 1} acceptance rate vs alpha",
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
        plt.show()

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
            figsize=(10, 2.5 * n),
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
        plt.show()

    def alpha_dashboard(
        self,
        experiments: Sequence[ExperimentResult[N]],
        metrics: Sequence[str],
        *,
        titles: Sequence[str] | None = None,
    ) -> None:
        """
        Plot final values of several metrics against alpha
        in a single dashboard.
        """

        if not experiments:
            raise ValueError("At least one experiment is required.")

        if not metrics:
            raise ValueError("At least one metric is required.")

        if titles is not None and len(titles) != len(metrics):
            raise ValueError("titles and metrics must have the same length.")

        alphas = [Scalar(experiment.metadata["alpha"]) for experiment in experiments]

        fig, axes = plt.subplots(
            len(metrics),
            1,
            figsize=(10, 2.5 * len(metrics)),
            squeeze=False,
        )

        for row, metric in enumerate(metrics):
            ax = axes[row, 0]

            values = [
                Scalar(experiment.metric(metric)[-1]) for experiment in experiments
            ]

            ax.plot(
                alphas,
                values,
                marker="o",
                linewidth=2,
                markersize=6,
                color="teal",
            )

            ax.set_title(
                titles[row] if titles is not None else f"Final {metric} vs alpha"
            )

            ax.set_xlabel(r"$\alpha$")
            ax.set_ylabel(metric)

            ax.grid(
                True,
                linestyle=":",
                alpha=0.6,
            )

        fig.tight_layout()
        plt.show()

    def acceptance_rate(
        self,
        experiments: Sequence[ExperimentResult[N]],
        client_id: int,
        *,
        title: str | None = None,
    ) -> None:
        """Plot the cumulative acceptance rate of a client."""

        series: list[ExperimentSeries] = []

        for experiment in experiments:
            if not experiment.accepted_updates:
                continue

            accepted = np.asarray(
                [
                    round_acceptance[client_id]
                    for round_acceptance in experiment.accepted_updates
                ],
                dtype=float,
            )

            cumulative_rate = np.cumsum(accepted) / np.arange(1, len(accepted) + 1)

            series.append(
                ExperimentSeries(
                    name=experiment.name,
                    x=list(map(Scalar, np.arange(1, len(accepted) + 1))),
                    y=list(map(Scalar, cumulative_rate)),
                )
            )

        self.plot(
            series,
            PlotSpec(
                title=title or f"Client {client_id + 1} acceptance rate",
                x_label="Rounds",
                y_label="Acceptance rate",
                y_scale="linear",
            ),
        )

    def update_norm(
        self,
        experiments: Sequence[ExperimentResult[N]],
        client_id: int,
        *,
        title: str | None = None,
    ) -> None:
        """Plot the norm of a client's proposed update."""

        series: list[ExperimentSeries] = []

        for experiment in experiments:
            if not experiment.client_updates:
                continue

            values = [
                Scalar(np.linalg.norm(update[client_id] - experiment.states[k]))
                for k, update in enumerate(experiment.client_updates)
            ]

            series.append(
                ExperimentSeries(
                    name=experiment.name,
                    x=range(len(values)),
                    y=values,
                )
            )

        self.plot(
            series,
            PlotSpec(
                title=title or f"Client {client_id + 1} update magnitude",
                x_label="Rounds",
                y_label=r"$\|x_i(k+1)-y(k)\|$",
            ),
        )

    def safeguard_margin(
        self,
        experiment: ExperimentResult[N],
        client_id: int,
        threshold_fn: Callable[[Vector[N]], Scalar],
        *,
        title: str = "Safeguard constraint",
    ) -> None:

        update_norms = [
            Scalar(np.linalg.norm(update[client_id] - experiment.states[k]))
            for k, update in enumerate(experiment.client_updates)
        ]

        thresholds = [
            threshold_fn(experiment.states[k])
            for k in range(len(experiment.client_updates))
        ]

        rounds = range(len(update_norms))

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            rounds,
            update_norms,
            label=r"$\|x_i(k+1)-y(k)\|$",
            linewidth=2,
        )

        ax.plot(
            rounds,
            thresholds,
            label=r"threshold$(y(k))$",
            linestyle="--",
            linewidth=2,
        )

        ax.fill_between(
            rounds,
            update_norms,
            thresholds,
            where=np.asarray(thresholds) >= np.asarray(update_norms),
            alpha=0.15,
            color="green",
            label="accepted region",
        )

        ax.set_title(title)
        ax.set_xlabel("Rounds")
        ax.set_ylabel("Magnitude")

        ax.grid(
            True,
            linestyle=":",
            alpha=0.6,
        )

        ax.legend()

        fig.tight_layout()
        plt.show()


## ── Main ─────────────────────────────────────────────────────────────────────


def build_random_quadratic(dim: N) -> QuadraticObjective[N]:
    """Generates random positive definite quadratic objectives."""
    A = Matrix[N](np.random.randn(dim, dim))
    H_i = Matrix[N](A.T @ A + np.eye(dim))
    a_i = Vector[N](np.random.uniform(-5, 5, size=(dim,)))
    return QuadraticObjective[N](hessian=H_i, target=a_i)


def build_experiment_result(
    name: str,
    run: FederatedRun[Vector[N]],
    metrics: Sequence[Metric[Vector[N]]],
    *,
    metadata: dict[str, Any] | None = None,
) -> ExperimentResult[N]:
    return ExperimentResult(
        name=name,
        states=run.states,
        client_updates=run.client_updates,
        accepted_updates=run.accepted_updates,
        metrics={metric.name: metric.evaluate(run.states) for metric in metrics},
        metadata=metadata or {},
    )


def run_strategic_experiment(
    *,
    alpha: Scalar,
    y_init: Vector[N],
    objectives: Sequence[QuadraticObjective[N]],
    num_clients: int,
    step_size: Scalar,
    rounds: int,
) -> FederatedRun[Vector[N]]:
    """Run the strategic FedAvg experiment for a specific alpha."""
    simulator = FederatedSimulator[Vector[N]](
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
                    strategy=ScaledGradientStrategy[N](
                        step_size, scaling_multiplier=alpha
                    ),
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
    return simulator.run(initial_state=y_init, rounds=rounds)


def build_strategic_alpha_experiment(
    *,
    alpha: Scalar,
    y_init: Vector[N],
    objectives: Sequence[QuadraticObjective[N]],
    metrics: Sequence[Metric[Vector[N]]],
    num_clients: int,
    step_size: Scalar,
    rounds: int,
) -> ExperimentResult[N]:
    """Run and package one strategic experiment for a given alpha."""
    run = run_strategic_experiment(
        alpha=alpha,
        y_init=y_init,
        objectives=objectives,
        num_clients=num_clients,
        step_size=step_size,
        rounds=rounds,
    )
    return build_experiment_result(
        name=f"alpha={alpha:g}",
        run=run,
        metrics=metrics,
        metadata={
            "strategy": "scaled_gradient",
            "alpha": alpha,
            "eta": step_size,
            "num_clients": num_clients,
            "rounds": rounds,
            "safeguard": "relative",
            "threshold_fraction": 0.1,
        },
    )


def main(
    dim: N = 2,  # type: ignore[assignment]
    num_clients: int = 5,  # m
    step_size: Scalar = 0.05,  # eta
    rounds: int = 150,
    scaling_multiplier: Scalar = 2.5,  # alpha
) -> None:
    y_init = Vector[N](np.random.uniform(-10, 10, size=(dim,)))
    objectives = [build_random_quadratic(dim) for _ in range(num_clients)]

    # ── 1. Base FedAvg ────────────────────────────────────────────────────────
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
    base_run = sim_base.run(initial_state=y_init, rounds=rounds)

    # ── 2. Strategic FedAvg ───────────────────────────────────────────────────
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
    strat_run = sim_strat.run(initial_state=y_init, rounds=rounds)

    # ── 3. Metrics ────────────────────────────────────────────────────────────

    metrics = [
        Metric[Vector[N]](
            name="f1",
            function=objectives[0].evaluate,
        ),
        Metric[Vector[N]](
            name="distance_to_a1",
            function=lambda y: Scalar(np.linalg.norm(y - objectives[0].target)),
        ),
        Metric[Vector[N]](
            name="squared_distance_to_a1",
            function=lambda y: Scalar(np.linalg.norm(y - objectives[0].target) ** 2),
        ),
        Metric[Vector[N]](
            name="gradient_norm_f1",
            function=lambda y: Scalar(np.linalg.norm(objectives[0].gradient(y))),
        ),
        Metric[Vector[N]](
            name="model_norm",
            function=lambda y: Scalar(np.linalg.norm(y)),
        ),
    ]

    # ── 4. Experiment Results ────────────────────────────────────────────────

    base_result = build_experiment_result(
        name="Base FedAvg",
        run=base_run,
        metrics=metrics,
        metadata={
            "strategy": "standard",
            "alpha": 1.0,
            "eta": step_size,
            "num_clients": num_clients,
        },
    )

    strat_result = build_experiment_result(
        name=f"Strategic FedAvg (alpha={scaling_multiplier:g})",
        run=strat_run,
        metrics=metrics,
        metadata={
            "strategy": "scaled_gradient",
            "alpha": scaling_multiplier,
            "eta": step_size,
            "num_clients": num_clients,
            "safeguard": "relative",
            "threshold_fraction": 0.1,
        },
    )
    experiments = [base_result, strat_result]

    # ── 5. Visualization ─────────────────────────────────────────────────────

    visualizer = ExperimentVisualizer(
        series_colors={
            "Base FedAvg": "crimson",
            f"Strategic FedAvg (alpha={scaling_multiplier:g})": "teal",
        }
    )

    # 5.1 Client 1 objective

    visualizer.compare_metric(
        experiments,
        "f1",
        title=r"Client 1 objective $f_1(y_k)$",
        y_label=r"$f_1(y_k)$",
    )

    # 5.2 Euclidean distance to client 1's minimizer

    visualizer.compare_metric(
        experiments,
        "distance_to_a1",
        title=r"Distance to client 1 minimizer",
        y_label=r"$\|y_k-a_1\|_2$",
    )

    # 5.3 Gradient norm

    visualizer.compare_metric(
        experiments,
        "gradient_norm_f1",
        title=r"Client 1 gradient norm",
        y_label=r"$\|\nabla f_1(y_k)\|_2$",
    )

    # 5.4 Final objective comparison

    visualizer.compare_final_metric(
        experiments,
        "f1",
        title=r"Final client 1 objective",
        y_label=r"$f_1(y_T)$",
    )

    # 5.5 Final distance comparison

    visualizer.compare_final_metric(
        experiments,
        "distance_to_a1",
        title=r"Final distance to $a_1$",
        y_label=r"$\|y_T-a_1\|_2$",
    )

    # 5.6 2-D trajectories

    visualizer.trajectory_2d(
        experiments,
        target=objectives[0].target,
        title=r"Server trajectory in parameter space",
    )

    # 5.7 Acceptance rate of strategic client

    visualizer.acceptance_rate(
        experiments,
        client_id=0,
        title="Client 1 cumulative update acceptance rate",
    )

    # 5.8 Proposed update magnitude

    visualizer.update_norm(
        experiments,
        client_id=0,
        title="Client 1 proposed update magnitude",
    )

    # 5.9 Safeguard boundary

    visualizer.safeguard_margin(
        strat_result,
        client_id=0,
        threshold_fn=lambda y: Scalar(0.1 * np.linalg.norm(y)),
        title="Client 1 safeguard",
    )

    # 5.10 Multi-metric dashboard

    visualizer.dashboard(
        experiments,
        metrics=[
            "f1",
            "distance_to_a1",
            "gradient_norm_f1",
        ],
        titles=[
            r"Client 1 objective $f_1(y_k)$",
            r"Distance to $a_1$",
            r"Gradient norm $\|\nabla f_1(y_k)\|$",
        ],
    )

    # ── 6. Alpha Parameter Sweep ─────────────────────────────────────────────

    alpha_values: list[Scalar] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    alpha_experiments = [
        build_strategic_alpha_experiment(
            alpha=alpha,
            y_init=y_init,
            objectives=objectives,
            metrics=metrics,
            num_clients=num_clients,
            step_size=step_size,
            rounds=rounds,
        )
        for alpha in alpha_values
    ]

    # ── 6.1 Final objective vs alpha ─────────────────────────────────────────

    visualizer.alpha_sweep(
        alpha_experiments,
        metric="f1",
        title=r"Final client 1 objective vs scaling factor $\alpha$",
        y_label=r"$f_1(y_T)$",
    )

    # ── 6.2 Final distance vs alpha ──────────────────────────────────────────

    visualizer.alpha_sweep(
        alpha_experiments,
        metric="distance_to_a1",
        title=r"Final distance to $a_1$ vs scaling factor $\alpha$",
        y_label=r"$\|y_T-a_1\|_2$",
    )

    # ── 6.3 Final gradient norm vs alpha ─────────────────────────────────────

    visualizer.alpha_sweep(
        alpha_experiments,
        metric="gradient_norm_f1",
        title=r"Final gradient norm vs scaling factor $\alpha$",
        y_label=r"$\|\nabla f_1(y_T)\|_2$",
    )

    # ── 6.4 Acceptance rate vs alpha ─────────────────────────────────────────

    visualizer.alpha_acceptance_sweep(
        alpha_experiments,
        client_id=0,
        title=r"Client 1 acceptance rate vs $\alpha$",
    )

    # ── 6.5 Trajectory comparison for all alpha values ───────────────────────

    visualizer.trajectory_2d(
        alpha_experiments,
        target=objectives[0].target,
        title=r"Server trajectories for different $\alpha$ values",
    )

    # ── 6.6 Alpha sweep dashboard ─────────────────────────────────────────────

    visualizer.alpha_dashboard(
        alpha_experiments,
        metrics=[
            "f1",
            "distance_to_a1",
            "gradient_norm_f1",
        ],
        titles=[
            r"Final $f_1(y_T)$",
            r"Final $\|y_T-a_1\|_2$",
            r"Final $\|\nabla f_1(y_T)\|_2$",
        ],
    )


if __name__ == "__main__":
    main()
