"""Composable models of bounded rationality.

Layers (each depends only on those above it):
    simplex      vectors, profiles, softmax, entropy
    games        Game / SymmetricGame interfaces and concrete games
    responses    ResponseRule: best response, logit
    hierarchy    level-k and cognitive hierarchy (any response rule)
    qre          logit QRE: solver, path following, folds
    inattention  rational inattention (Blahut–Arimoto)
    learning     fictitious play (classical, smooth) and Q-learning
    estimation   maximum likelihood and model recovery
    search       costly sequential search and satisficing
    automata     repeated games between finite automata with state costs
    misspecification  misspecified models and Berk–Nash equilibrium
    numerics     bisection, golden section, grid roots
    normal_form  n-agent normal-form games as payoff arrays
"""
# src/rationality/models/__init__.py

from .automata import (
    MachineEquilibrium,
    MachineGame,
    MachineLibrary,
    MachinePayoffTable,
    MachineSpace,
    MooreMachine,
    PlayPath,
    RepeatedGame,
)
from .depth_learning import (
    DepthLearning,
    EqualMemory,
    LastPeriod,
    LevelShareMemory,
    MemoryKernel,
    TruncatedLearners,
)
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
from .learning import (
    BoltzmannQLearning,
    FictitiousPlay,
    LearningDynamic,
    SmoothFictitiousPlay,
)
from .misspecification import (
    LeastSquaresLearner,
    LinearInParameterFamily,
    LinearModel,
    MisspecifiedDecisionProblem,
    OutcomeLaw,
    PowerReturns,
    ScaledPowerModel,
)
from .normal_form import NormalFormGame
from .numerics import Bisection, GoldenSection, GridRoots
from .qre import LogitQRESolver, QRECorrespondenceTracer, QREPathFollower
from .responses import BestResponse, LogitResponse, ResponseRule
from .search import (
    OfferDistribution,
    SatisficingRule,
    SearchProblem,
    SearchSimulator,
    StoppingRule,
    UniformOffers,
)
from .simplex import ProfileOps, Simplex

__all__ = [
    "BeautyContest",
    "BestResponse",
    "BimatrixGame",
    "Bisection",
    "BlahutArimotoSolver",
    "BoltzmannQLearning",
    "CHChoiceModel",
    "ChoiceData",
    "ChoiceModel",
    "CognitiveHierarchy",
    "DepthLearning",
    "EqualMemory",
    "ExplicitLevels",
    "FictitiousPlay",
    "Game",
    "GameLibrary",
    "Generator",
    "GoldenSection",
    "GridRoots",
    "LastPeriod",
    "LearningDynamic",
    "LeastSquaresLearner",
    "LevelK",
    "LevelShareMemory",
    "LinearInParameterFamily",
    "LinearModel",
    "LogitBenchmark",
    "LogitQRESolver",
    "LogitResponse",
    "MachineEquilibrium",
    "MachineGame",
    "MachineLibrary",
    "MachinePayoffTable",
    "MachineSpace",
    "MatrixPopulationGame",
    "MaximumLikelihoodEstimator",
    "MemoryKernel",
    "MisspecifiedDecisionProblem",
    "ModelRecoveryStudy",
    "MooreMachine",
    "NormalFormGame",
    "OfferDistribution",
    "OutcomeLaw",
    "ParameterRange",
    "PlayPath",
    "PoissonLevels",
    "PowerReturns",
    "ProfileOps",
    "QREChoiceModel",
    "QRECorrespondenceTracer",
    "QREPathFollower",
    "RationalInattentionProblem",
    "RepeatedGame",
    "ResponseRule",
    "SatisficingRule",
    "ScaledPowerModel",
    "SearchProblem",
    "SearchSimulator",
    "Simplex",
    "SmoothFictitiousPlay",
    "StoppingRule",
    "SymmetricGame",
    "TabulatedChoiceModel",
    "TruncatedLearners",
    "UniformOffers",
]
