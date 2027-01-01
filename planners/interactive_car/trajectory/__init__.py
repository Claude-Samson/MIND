"""Trajectory parameterization and planners (lazy planner exports to keep MINCO -> optimization DAG acyclic)."""

from __future__ import annotations

__all__ = [
    "SingleScenarioMINCOPlanner",
    "SingleScenarioPlanReport",
    "SingleScenarioPlannerConfig",
]


def __getattr__(name: str):
    if name in __all__:
        from planners.interactive_car.trajectory import single_planner

        return getattr(single_planner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
