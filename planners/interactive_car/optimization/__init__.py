"""Optimization problem contracts, SciPy L-BFGS-B backend, ALM, objectives, and gradient checks."""

from planners.interactive_car.optimization.base import (
    OptimizationProblem,
    OptimizationResult,
    OptimizerBackend,
)
from planners.interactive_car.optimization.diagnostics import (
    GradientCheckReport,
    check_directional_derivative,
    check_gradient_central_fd,
    check_multiscale_gradient,
)
from planners.interactive_car.optimization.lbfgs_backend import (
    AugmentedLagrangianConfig,
    AugmentedLagrangianSolver,
    LBFGSConfig,
    SciPyLBFGSBackend,
)
from planners.interactive_car.optimization.objective import (
    CostBreakdown,
    DynamicCircleObstacle,
    ObjectiveWeights,
    SingleScenarioObjective,
    StaticCircleObstacle,
    circles_from_static_obstacles,
    dynamic_circles_from_hypothesis,
)

__all__ = [
    "AugmentedLagrangianConfig",
    "AugmentedLagrangianSolver",
    "CostBreakdown",
    "DynamicCircleObstacle",
    "GradientCheckReport",
    "LBFGSConfig",
    "ObjectiveWeights",
    "OptimizationProblem",
    "OptimizationResult",
    "OptimizerBackend",
    "SciPyLBFGSBackend",
    "SingleScenarioObjective",
    "StaticCircleObstacle",
    "check_directional_derivative",
    "check_gradient_central_fd",
    "check_multiscale_gradient",
    "circles_from_static_obstacles",
    "dynamic_circles_from_hypothesis",
]
