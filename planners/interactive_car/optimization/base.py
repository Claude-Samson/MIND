"""Standardized OptimizationProblem / OptimizationResult / OptimizerBackend interfaces (§7.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np


ObjectiveAndGradFn = Callable[[np.ndarray], tuple[float, np.ndarray]]
ConstraintEvalFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class OptimizationProblem:
    """Backend-agnostic continuous optimization problem."""

    initial_variables: np.ndarray
    objective_and_gradient: ObjectiveAndGradFn
    bounds: Sequence[tuple[float | None, float | None]] | None = None
    constraint_evaluator: ConstraintEvalFn | None = None
    variable_scales: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Explicit diagnostic result returned by every ``OptimizerBackend.solve()`` call."""

    success: bool
    status: str
    variables: np.ndarray | None
    objective: float
    gradient_norm: float
    iterations: int
    function_evaluations: int
    elapsed_ms: float
    constraint_violation_max: float
    message: str
    variable_min: float | None = None
    variable_max: float | None = None
    warm_start_source: str = "initial_guess"
    fallback_reason: str | None = None


@runtime_checkable
class OptimizerBackend(Protocol):
    """Unified optimizer backend interface isolating L-BFGS / ALM from trajectory specifics."""

    def solve(
        self,
        problem: OptimizationProblem,
        warm_start: np.ndarray | None = None,
    ) -> OptimizationResult:
        """Solve ``problem`` starting from ``warm_start`` (or ``problem.initial_variables``)."""
        ...
