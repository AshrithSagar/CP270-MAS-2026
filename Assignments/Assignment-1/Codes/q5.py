"""
Question-5
=======
Write a program that accepts a binary adjacency matrix and:
(a) says whether the graph is strongly connected
(b) gives the set of globally reachable nodes
(c) says whether the graph is aperiodic
(d) constructs the condensation graph and its adjacency matrix

Do not use built-in functions that may compute this.
Test the code on at least three digraphs, each with at least 6 nodes.
Your code will also be tested on some randomly chosen digraphs.
"""

## ── Imports ──────────────────────────────────────────────────────────────────

import random
from math import gcd
from typing import Final, Literal, TypeAlias, TypeVar, cast

import numpy as np
from rich.console import Console
from typingkit.numpy import TypedNDArray

# ── Typings ───────────────────────────────────────────────────────────────────

npDType = np.int64
N = TypeVar("N", bound=int, default=int)
Vector: TypeAlias = TypedNDArray[tuple[N], np.dtype[npDType]]
Matrix: TypeAlias = TypedNDArray[tuple[N, N], np.dtype[npDType]]

# ── Utils ─────────────────────────────────────────────────────────────────────

console: Final[Console] = Console()

SEED: Final[int] = 2026
random.seed(SEED)
np.random.seed(SEED)


def visualise_graph(
    A: Matrix,
    *,
    node_fill_color: str = "#89CFF0",
    node_border_color: str = "#247BA0",
    node_text_color: str = "#000000",
    edge_color: str = "#D62828",
    background_color: str = "transparent",
    rankdir: Literal["LR", "RL", "TB", "BT"] = "LR",
    node_penwidth: float = 2.0,
    edge_penwidth: float = 2.2,
    arrow_size: float = 0.9,
    dpi: int = 180,
    font_size: int = 18,
    pad: float = 0.05,
    margin: float = 0.02,
    nodesep: float = 0.15,
    ranksep: float = 0.25,
) -> None:
    """Render a directed graph represented by an adjacency matrix."""

    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from textual_image.renderable import Image

    n: int = A.shape[0]

    # Build Graphviz DOT
    dot_lines: list[str] = [
        "digraph G {",
        (
            f"    graph ["
            f"layout=dot, "
            f"rankdir={rankdir}, "
            f'bgcolor="{background_color}", '
            f"pad={pad}, "
            f"margin={margin}, "
            f"nodesep={nodesep}, "
            f"ranksep={ranksep}, "
            f"ratio=compress"
            f"];"
        ),
        (
            f"    node ["
            f"shape=circle, "
            f'style="filled", '
            f'fillcolor="{node_fill_color}", '
            f'color="{node_border_color}", '
            f'fontcolor="{node_text_color}", '
            f"penwidth={node_penwidth}, "
            f'fontname="Helvetica", '
            f"fontsize={font_size}, "
            f"margin=0.03"
            f"];"
        ),
        (
            f"    edge ["
            f'color="{edge_color}", '
            f"penwidth={edge_penwidth}, "
            f"arrowsize={arrow_size}"
            f"];"
        ),
    ]
    for node in range(n):
        dot_lines.append(f'    {node} [label="{node}"];')
    for u in range(n):
        for v in range(n):
            if A[u, v] == 1:
                dot_lines.append(f"    {u} -> {v};")
    dot_lines.append("}")
    dot: str = "\n".join(dot_lines)

    # Find Graphviz
    dot_executable: str | None = shutil.which("dot")
    if dot_executable is None:
        raise RuntimeError("Graphviz is required but `dot` was not found on PATH.")

    # Render Graphviz -> PNG
    with tempfile.TemporaryDirectory() as tmp:
        image_path: Path = Path(tmp) / "graph.png"
        _ = subprocess.run(
            [dot_executable, "-Tpng", f"-Gdpi={dpi}", "-o", str(image_path)],
            input=dot,
            text=True,
            check=True,
        )
        console.print(Image(image_path))


## ── Part (a) ─────────────────────────────────────────────────────────────────


def reachable(A: Matrix, start: int) -> set[int]:
    n: int = A.shape[0]
    visited: set[int] = {start}
    stack: list[int] = [start]
    while stack:
        u: int = stack.pop()
        for v in range(n):
            if A[u, v] == 1 and v not in visited:
                visited.add(v)
                stack.append(v)
    return visited


def is_strongly_connected(A: Matrix) -> bool:
    n: int = A.shape[0]
    for start in range(n):
        if len(reachable(A, start)) != n:
            return False
    return True


## ── Part (b) ─────────────────────────────────────────────────────────────────


def globally_reachable_nodes(A: Matrix) -> set[int]:
    n: int = A.shape[0]
    nodes: set[int] = set(range(n))
    for i in range(n):
        nodes.intersection_update(reachable(A, i))
    return nodes


## ── Part (c) ─────────────────────────────────────────────────────────────────


def cycles(A: Matrix) -> set[tuple[int, ...]]:
    n: int = A.shape[0]
    found: set[tuple[int, ...]] = set()

    def canonicalise(path: list[int]) -> tuple[int, ...]:
        start_idx: int = path.index(min(path))
        canonical: list[int] = path[start_idx:] + path[0:start_idx]
        return tuple(canonical)

    def dfs(start: int, current: int, path: list[int]) -> None:
        for nxt in range(n):
            if A[current, nxt] != 1:
                continue
            if nxt == start:
                found.add(canonicalise(path))
            elif nxt in path:
                continue
            else:
                dfs(start, nxt, path + [nxt])

    for start in range(n):
        dfs(start, start, [start])
    return found


def is_aperiodic(A: Matrix) -> bool:
    n: int = A.shape[0]

    # 1. Identify all SCCs
    unassigned: set[int] = set(range(n))
    components: list[set[int]] = []
    while unassigned:
        u: int = next(iter(unassigned))
        reachable_from_u: set[int] = reachable(A, u)
        component: set[int] = {
            v for v in unassigned if v in reachable_from_u and u in reachable(A, v)
        }
        components.append(component)
        unassigned -= component

    # 2. Find sink components (components with no outgoing edges to other components)
    all_cycles: set[tuple[int, ...]] = cycles(A)
    for comp in components:
        # Check if component is a sink SCC
        is_sink: bool = True
        for u in comp:
            for v in range(n):
                if A[u, v] == 1 and v not in comp:
                    is_sink = False
                    break
            if not is_sink:
                break

        if is_sink:
            # Get lengths of cycles contained strictly within this component
            comp_cycles = [c for c in all_cycles if set(c).issubset(comp)]
            if not comp_cycles:
                return False  # A sink without cycles cannot be aperiodic/stochastic

            comp_period = gcd(*{len(c) for c in comp_cycles})
            if comp_period != 1:
                return False

    return True


## ── Part (d) ─────────────────────────────────────────────────────────────────


def condensation_graph(A: Matrix) -> Matrix:
    n: int = A.shape[0]

    # Find strongly connected components
    unassigned: set[int] = set(range(n))
    components: list[set[int]] = []
    while unassigned:
        u: int = next(iter(unassigned))
        reachable_from_u: set[int] = reachable(A, u)
        component: set[int] = {
            v for v in unassigned if v in reachable_from_u and u in reachable(A, v)
        }
        components.append(component)
        unassigned -= component
    components.sort(key=lambda comp: min(comp))

    # Map each original node -> component number
    component_of: dict[int, int] = {}
    for i, component in enumerate(components):
        for v in component:
            component_of[v] = i

    # Build condensation adjacency matrix
    m: int = len(components)
    C = np.zeros((m, m), dtype=npDType)
    for u in range(n):
        for v in range(n):
            if A[u, v] == 1:
                cu: int = component_of[u]
                cv: int = component_of[v]
                if cu != cv:
                    C[cu, cv] = 1
    return Matrix(C, dtype=npDType)


## ── Test ─────────────────────────────────────────────────────────────────────


def generate_random_binary_adjacency_matrix(
    n: int = 6, p: float = 0.3, allow_self_loops: bool = True
) -> Matrix:
    A = (np.random.rand(n, n) < p).astype(int)
    if not allow_self_loops:
        np.fill_diagonal(A, 0)
    return Matrix(A, dtype=npDType)


def get_explicit_binary_adjacency_matrices() -> list[Matrix]:
    # Test 1:
    # Strongly Connected & Aperiodic (Self-loop on node 0)
    A1 = Matrix(
        [
            [1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=npDType,
    )

    # Test 2:
    # Periodic Directed Cycle (Period = 6, not aperiodic)
    A2 = Matrix(
        [
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=npDType,
    )

    # Test 3:
    # Multiple SCCs with Condensation structure
    A3 = Matrix(
        [
            [0, 1, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0],
        ],
        dtype=npDType,
    )

    return [A1, A2, A3]


if __name__ == "__main__":
    type Choice = Literal["RANDOM", "EXPLICIT"]
    choice: Choice = cast(
        Choice, "EXPLICIT"
    )  # Please change here accordingly for the choice

    As: list[Matrix]
    match choice:
        case "EXPLICIT":
            As = get_explicit_binary_adjacency_matrices()
        case "RANDOM":
            As = [generate_random_binary_adjacency_matrix() for _ in range(10)]

    for i, A in enumerate(As, start=1):
        console.rule(f"Graph {i}")
        visualise_graph(A)
        console.print(f"Binary adjacency matrix:\n{A}")
        console.print(f"Strongly connected: {is_strongly_connected(A)}")
        console.print(
            f"Globally reachable nodes: {globally_reachable_nodes(A) or None}"
        )
        console.print(f"Aperiodic: {is_aperiodic(A)}")
        cgA = condensation_graph(A)
        console.print(f"Condensation adjacency matrix:\n{cgA}")
        visualise_graph(cgA)


## ─────────────────────────────────────────────────────────────────────────────
