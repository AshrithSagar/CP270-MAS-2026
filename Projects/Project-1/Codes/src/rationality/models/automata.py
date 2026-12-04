"""Repeated games between finite automata with a cost on states (Rubinstein 1986; Abreu and Rubinstein 1988).

A strategy in the infinitely repeated game is a Moore machine: each state has an output action,
and the machine moves to a new state according to the opponent's last action. Two machines
generate a deterministic path that is eventually periodic, so limit-average payoffs are exact.

In the (Π, C, B) language: Π = machines with at most k states, C = ε · (number of states), B = truth.
With ε → 0 complexity only breaks ties (lexicographic preferences).

Restricting deviations to machines with at most k states loses nothing when the opponent has at
most k states: a best response to an n-state machine is an optimal stationary policy of an
n-state Markov decision problem, which a machine with n states implements. So the equilibria
found here are equilibria of the unrestricted machine game.
"""
# src/rationality/models/automata.py

from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np

from .games import BimatrixGame
from .simplex import Matrix


@dataclass(frozen=True)
class MooreMachine:
    """`outputs[s]`: action in state s. `transitions[s][b]`: next state after the opponent plays b."""

    outputs: tuple[int, ...]
    transitions: tuple[tuple[int, ...], ...]
    start: int = 0

    def __post_init__(self) -> None:
        if len(self.outputs) != len(self.transitions) or not self.outputs:
            raise ValueError("Need one output and one transition row per state.")
        n = len(self.outputs)
        if not 0 <= self.start < n or any(
            not 0 <= t < n for row in self.transitions for t in row
        ):
            raise ValueError("State index out of range.")

    @property
    def states(self) -> int:
        return len(self.outputs)

    @property
    def opponent_actions(self) -> int:
        return len(self.transitions[0])

    def reachable(self) -> list[int]:
        """States reachable from the start, in breadth-first order."""
        order, seen = [self.start], {self.start}
        for state in order:
            for nxt in self.transitions[state]:
                if nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
        return order

    def minimised(self) -> MooreMachine:
        """The unique minimal machine with the same behaviour (partition refinement), canonically numbered."""
        alive = self.reachable()
        block = {s: self.outputs[s] for s in alive}
        while True:
            signature = {
                s: (block[s], tuple(block[t] for t in self.transitions[s]))
                for s in alive
            }
            labels = {sig: i for i, sig in enumerate(sorted(set(signature.values())))}
            refined = {s: labels[signature[s]] for s in alive}
            if len(set(refined.values())) == len(set(block.values())):
                block = refined
                break
            block = refined
        representative = {block[s]: s for s in reversed(alive)}
        # Canonical numbering: breadth-first from the start block.
        order, seen = [block[self.start]], {block[self.start]}
        for b in order:
            for t in self.transitions[representative[b]]:
                if block[t] not in seen:
                    seen.add(block[t])
                    order.append(block[t])
        index = {b: i for i, b in enumerate(order)}
        return MooreMachine(
            outputs=tuple(self.outputs[representative[b]] for b in order),
            transitions=tuple(
                tuple(index[block[t]] for t in self.transitions[representative[b]])
                for b in order
            ),
        )

    @cached_property
    def complexity(self) -> int:
        """Number of states of the minimal equivalent machine."""
        return self.minimised().states

    def describe(self, names: tuple[str, ...] = ("C", "D")) -> str:
        parts = []
        for s, (out, row) in enumerate(
            zip(self.outputs, self.transitions, strict=True)
        ):
            moves = ",".join(f"{names[b]}→{t}" for b, t in enumerate(row))
            parts.append(f"{s}:{names[out]}[{moves}]")
        return " ".join(parts)


class MachineLibrary:
    """Named machines for a 2-action game; action 0 = C (cooperate), 1 = D (defect)."""

    @staticmethod
    def always(action: int) -> MooreMachine:
        return MooreMachine((action,), ((0, 0),))

    @staticmethod
    def grim_trigger() -> MooreMachine:
        """Cooperate until the opponent defects once, then defect forever."""
        return MooreMachine((0, 1), ((0, 1), (1, 1)))

    @staticmethod
    def tit_for_tat() -> MooreMachine:
        return MooreMachine((0, 1), ((0, 1), (0, 1)))


@dataclass(frozen=True)
class MachineSpace:
    """All behaviourally distinct machines with at most `max_states` states."""

    max_states: int
    own_actions: int = 2
    opponent_actions: int = 2

    @cached_property
    def machines(self) -> tuple[MooreMachine, ...]:
        unique: dict[MooreMachine, None] = {}
        for n in range(1, self.max_states + 1):
            for outputs in product(range(self.own_actions), repeat=n):
                for flat in product(range(n), repeat=n * self.opponent_actions):
                    rows = tuple(
                        tuple(
                            flat[
                                s * self.opponent_actions : (s + 1)
                                * self.opponent_actions
                            ]
                        )
                        for s in range(n)
                    )
                    unique.setdefault(MooreMachine(outputs, rows).minimised(), None)
        return tuple(sorted(unique, key=lambda m: (m.states, m.outputs, m.transitions)))


@dataclass(frozen=True)
class PlayPath:
    """Eventually periodic path of action pairs: `prefix` then `cycle` repeated forever."""

    prefix: tuple[tuple[int, int], ...]
    cycle: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class RepeatedGame:
    """Infinitely repeated play of `stage` between machines, with limit-average payoffs."""

    stage: BimatrixGame

    def path(self, row: MooreMachine, col: MooreMachine) -> PlayPath:
        state = (row.start, col.start)
        seen: dict[tuple[int, int], int] = {}
        actions: list[tuple[int, int]] = []
        while state not in seen:
            seen[state] = len(actions)
            a, b = row.outputs[state[0]], col.outputs[state[1]]
            actions.append((a, b))
            state = (row.transitions[state[0]][b], col.transitions[state[1]][a])
        entry = seen[state]
        return PlayPath(tuple(actions[:entry]), tuple(actions[entry:]))

    def payoffs(self, row: MooreMachine, col: MooreMachine) -> tuple[float, float]:
        cycle = self.path(row, col).cycle
        return (
            float(np.mean([self.stage.row[a, b] for a, b in cycle])),
            float(np.mean([self.stage.col[a, b] for a, b in cycle])),
        )


@dataclass(frozen=True)
class MachineEquilibrium:
    row: MooreMachine
    col: MooreMachine
    payoffs: tuple[float, float]
    path: PlayPath


@dataclass(frozen=True)
class MachinePayoffTable:
    """Limit-average payoffs of every pair of machines in `space`; computed once, shared by cost levels."""

    repeated: RepeatedGame
    space: MachineSpace

    @cached_property
    def matrices(self) -> tuple[Matrix, Matrix]:
        ms = self.space.machines
        row = np.empty((len(ms), len(ms)))
        col = np.empty_like(row)
        for i, a in enumerate(ms):
            for j, b in enumerate(ms):
                row[i, j], col[i, j] = self.repeated.payoffs(a, b)
        return row, col

    @cached_property
    def smallest_gap(self) -> float:
        """Smallest positive difference between two payoff values in the table."""
        values = np.unique(
            np.round(np.concatenate([m.ravel() for m in self.matrices]), 9)
        )
        return float(np.diff(values).min())


@dataclass(frozen=True)
class MachineGame:
    """Normal-form game whose strategies are machines; utility = limit average − ε · complexity."""

    table: MachinePayoffTable
    state_cost: float = 0.0
    tolerance: float = 1e-9

    @property
    def space(self) -> MachineSpace:
        return self.table.space

    @property
    def is_lexicographic(self) -> bool:
        """True if the state cost is too small to outweigh any payoff difference (it only breaks ties)."""
        return self.state_cost * self.space.max_states < self.table.smallest_gap

    @property
    def complexities(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return np.array([m.complexity for m in self.space.machines], dtype=float)

    def utilities(self) -> tuple[Matrix, Matrix]:
        row, col = self.table.matrices
        cost = self.state_cost * self.complexities
        return row - cost[:, None], col - cost[None, :]

    def pure_equilibria(self) -> list[MachineEquilibrium]:
        row_u, col_u = self.utilities()
        row_best = row_u >= row_u.max(axis=0, keepdims=True) - self.tolerance
        col_best = col_u >= col_u.max(axis=1, keepdims=True) - self.tolerance
        ms = self.space.machines
        raw_row, raw_col = self.table.matrices
        return [
            MachineEquilibrium(
                ms[i],
                ms[j],
                (float(raw_row[i, j]), float(raw_col[i, j])),
                self.table.repeated.path(ms[i], ms[j]),
            )
            for i, j in zip(*np.nonzero(row_best & col_best), strict=True)
        ]

    def is_equilibrium(self, row: MooreMachine, col: MooreMachine) -> bool:
        """Equilibrium test for machines as written (a redundant state is paid for)."""
        ms = self.space.machines
        i, j = ms.index(row.minimised()), ms.index(col.minimised())
        row_u, col_u = self.utilities()
        row_extra = self.state_cost * (row.states - row.complexity)
        col_extra = self.state_cost * (col.states - col.complexity)
        return bool(
            row_u[i, j] - row_extra >= row_u[:, j].max() - self.tolerance
            and col_u[i, j] - col_extra >= col_u[i, :].max() - self.tolerance
        )
