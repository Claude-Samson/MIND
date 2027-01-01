"""Trajectory parameterization and planners (lazy exports to keep MINCO -> optimization DAG acyclic)."""

from __future__ import annotations

__all__ = [
    "ScenarioBinding",
    "SingleScenarioMINCOPlanner",
    "SingleScenarioPlanReport",
    "SingleScenarioPlannerConfig",
    "TreeCostBreakdown",
    "TreeEdgeSpec",
    "TreeMINCO",
    "TreeMINCOPlanReport",
    "TreeMINCOPlanner",
    "TreeMINCOPlannerConfig",
    "TreeRiskConfig",
    "TreeTrajectoryObjective",
    "build_tree_minco_from_scenario_tree",
]

_SINGLE = {
    "SingleScenarioMINCOPlanner",
    "SingleScenarioPlanReport",
    "SingleScenarioPlannerConfig",
}
_TREE_MINCO = {"TreeEdgeSpec", "TreeMINCO"}
_TREE_PROB = {
    "ScenarioBinding",
    "TreeCostBreakdown",
    "TreeMINCOPlanReport",
    "TreeMINCOPlanner",
    "TreeMINCOPlannerConfig",
    "TreeRiskConfig",
    "TreeTrajectoryObjective",
    "build_tree_minco_from_scenario_tree",
}


def __getattr__(name: str):
    if name in _SINGLE:
        from planners.interactive_car.trajectory import single_planner

        return getattr(single_planner, name)
    if name in _TREE_MINCO:
        from planners.interactive_car.trajectory import tree_minco

        return getattr(tree_minco, name)
    if name in _TREE_PROB:
        from planners.interactive_car.trajectory import tree_problem

        return getattr(tree_problem, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
