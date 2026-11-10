"""Composable models of bounded rationality.

Layers (each depends only on those above it):
    simplex      vectors, profiles, softmax, entropy
    games        Game / SymmetricGame interfaces and concrete games
    responses    ResponseRule: best response, logit
    hierarchy    level-k and cognitive hierarchy (any response rule)
    qre          logit QRE: solver, path following, folds
    inattention  rational inattention (Blahut–Arimoto)
    learning     learning dynamics with QRE rest points
    estimation   maximum likelihood and model recovery
"""
# src/rationality/models/__init__.py

from .estimation import (
    CHChoiceModel,
    ChoiceData,
    ChoiceModel,
    Generator,
    MaximumLikelihoodEstimator,
    ModelRecoveryStudy,
    ParameterRange,
    QREChoiceModel,
    TabulatedChoiceModel,
)
from .games import (
    BeautyContest,
    BimatrixGame,
    Game,
    GameLibrary,
    MatrixPopulationGame,
    SymmetricGame,
)
from .hierarchy import CognitiveHierarchy, ExplicitLevels, LevelK, PoissonLevels
from .inattention import BlahutArimotoSolver, LogitBenchmark, RationalInattentionProblem
from .learning import BoltzmannQLearning, LearningDynamic, SmoothFictitiousPlay
from .qre import LogitQRESolver, QRECorrespondenceTracer, QREPathFollower
from .responses import BestResponse, LogitResponse, ResponseRule
from .simplex import ProfileOps, Simplex

__all__ = [
    "BeautyContest",
    "BestResponse",
    "BimatrixGame",
    "BlahutArimotoSolver",
    "BoltzmannQLearning",
    "CHChoiceModel",
    "ChoiceData",
    "ChoiceModel",
    "CognitiveHierarchy",
    "ExplicitLevels",
    "Game",
    "GameLibrary",
    "Generator",
    "LearningDynamic",
    "LevelK",
    "LogitBenchmark",
    "LogitQRESolver",
    "LogitResponse",
    "MatrixPopulationGame",
    "MaximumLikelihoodEstimator",
    "ModelRecoveryStudy",
    "ParameterRange",
    "PoissonLevels",
    "ProfileOps",
    "QRECorrespondenceTracer",
    "QREChoiceModel",
    "QREPathFollower",
    "RationalInattentionProblem",
    "ResponseRule",
    "Simplex",
    "SmoothFictitiousPlay",
    "SymmetricGame",
    "TabulatedChoiceModel",
]
