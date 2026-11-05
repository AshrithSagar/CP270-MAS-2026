"""Mathematical models of bounded rationality."""
# src/rationality/__init__.py

from rationality.bounded import (
    CognitiveHierarchy,
    DepthDistribution,
    Poisson,
    TruncatedBelief,
    UniformLevelZero,
)
from rationality.core import ArgMax, Logit, Response
from rationality.equilibrium import LogitQRE, SymmetricQRE
from rationality.games import BimatrixGame, PopulationGame, TwoThirdsGame

__version__ = "0.1.0"

__all__ = [
    "ArgMax",
    "BimatrixGame",
    "CognitiveHierarchy",
    "DepthDistribution",
    "Logit",
    "LogitQRE",
    "Poisson",
    "PopulationGame",
    "Response",
    "SymmetricQRE",
    "TruncatedBelief",
    "TwoThirdsGame",
    "UniformLevelZero",
]
