from rich.console import Console

from mas.game.algorithms import StrategicAnalyser
from mas.game.games import BimatrixGame

console = Console()

games = [
    BimatrixGame(
        name="Problem 1(a)",
        row_strategies=["T", "M", "B"],
        col_strategies=["L", "C", "R"],
        row_payoffs=[[4, 5, 6], [2, 8, 3], [3, 9, 2]],
        col_payoffs=[[3, 1, 2], [1, 4, 6], [0, 6, 8]],
    ),
    BimatrixGame(
        name="Problem 1(b)",
        row_strategies=["T", "M", "B"],
        col_strategies=["L", "R"],
        row_payoffs=[[1, 0], [1, 2], [0, 2]],
        col_payoffs=[[1, 0], [1, 1], [0, 1]],
    ),
    BimatrixGame(
        name="Problem 2",
        row_strategies=["A", "B", "C", "D"],
        col_strategies=["A", "B", "C", "D"],
        row_payoffs=[[5, 2, 1, 0], [0, 3, 2, 1], [7, 2, 1, 5], [9, 1, 0, 4]],
        col_payoffs=[[2, 6, 4, 4], [0, 2, 1, 1], [0, 2, 5, 1], [5, 3, 2, 8]],
    ),
    BimatrixGame(
        name="Problem 4",
        row_strategies=["A", "B"],
        col_strategies=["A", "B"],
        row_payoffs=[[20, 0], [0, 20]],
        col_payoffs=[[0, 10], [90, 0]],
    ),
]

for game in games:
    report = StrategicAnalyser(game).run()
    console.rule(game.name)
    console.print(game)
    console.print(report)
