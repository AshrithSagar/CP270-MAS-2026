from typing import Literal

from rich.console import Console

from mas.game.algorithms import (
    BayesianSolver,
    IteratedDominanceSolver,
    PureNashSolver,
    StrategicAnalyser,
    StrictDominance,
    SupportEnumerationSolver,
)
from mas.game.games import (
    BayesianGame,
    BimatrixGame,
    Distribution,
    MixedProfile,
    Profile,
    Role,
)

console = Console()

# Mixed Nash of a bimatrix game
game = BimatrixGame[Literal["H", "T"]](
    row_strategies=["H", "T"],
    col_strategies=["H", "T"],
    row_payoffs=[[1, -1], [-1, 1]],
    col_payoffs=[[-1, 1], [1, -1]],
)
console.print(game)

# The unique mixed equilibrium: 50/50
mixed = SupportEnumerationSolver[Role, Literal["H", "T"]]().run(game)
console.print(mixed)

# Full analysis
report = StrategicAnalyser[Role, Literal["H", "T"]](game).run()
console.print(report)

# Iterated strict dominance returns the reduced game
reduced = IteratedDominanceSolver[Role, Literal["H", "T"]](
    StrictDominance[Role, Literal["H", "T"]]()
).run(game)
console.print(reduced)


bayes = BayesianGame[Role, Literal["a", "b", "x"], Literal["L", "R"]](
    types={"row": ("a", "b"), "col": ("x",)},
    actions={"row": ("L", "R"), "col": ("L", "R")},
    prior=Distribution[Literal["a", "b", "x"]].independent(
        [
            Distribution[Literal["a", "b", "x"]]({"a": 0.5, "b": 0.5}),
            Distribution[Literal["a", "b", "x"]].pure("x"),
        ]
    ),
    payoff_fn=lambda player, types, actions: (
        float((actions["row"] == actions["col"]) == (types["row"] == "a"))
        if player == "row"
        else float(actions["row"] == actions["col"])
    ),  # The row player has a private type, the column player has none
)
console.print(bayes)

bne = BayesianSolver[
    Role,
    Literal["a", "b", "x"],
    Literal["L", "R"],
    tuple[Profile[Role, tuple[Literal["L", "R"], ...]], ...],
](PureNashSolver[Role, tuple[Literal["L", "R"], ...]]()).run(bayes)
console.print(bne)

mixed_bne = BayesianSolver[
    Role,
    Literal["a", "b", "x"],
    Literal["L", "R"],
    tuple[MixedProfile[Role, tuple[Literal["L", "R"], ...]], ...],
](SupportEnumerationSolver[Role, tuple[Literal["L", "R"], ...]]()).run(bayes)
console.print(mixed_bne)
