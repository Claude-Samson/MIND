"""Decoupled AIME (Adaptive Interaction Modality Exploration) package."""

from planners.interactive_car.aime.branch_policy import (
    BranchDecision,
    BranchPolicy,
    BranchPolicyConfig,
    CovarianceGrowthBranchPolicy,
)
from planners.interactive_car.aime.explorer import (
    AIMEConfig,
    AIMEExplorer,
    ExplorationReport,
)
from planners.interactive_car.aime.interaction import (
    EgoStrategySensitivityEvaluator,
    EgoStrategySensitivityResult,
    InteractionAwareBranchPolicy,
    InteractionBranchConfig,
    InteractionDetectorConfig,
    InteractionEvent,
    InteractionEventType,
    InteractionTopologySummary,
    PassingOrder,
    analyze_interaction_topology,
    detect_interaction_events,
    interaction_topologies_compatible,
)
from planners.interactive_car.aime.probability import (
    ParentProbabilityAccounting,
    prepare_hypothesis_probabilities,
    verify_parent_probability_accounting,
)
from planners.interactive_car.aime.pruning import (
    PruningConfig,
    PruningResult,
    RetainedCandidate,
    point_to_polyline_distance,
    prune_and_merge_hypotheses,
)
from planners.interactive_car.aime.topology import (
    CONFLICT_ORDER_TAG_GROUPS,
    TopologyAnalysis,
    compute_relative_angle_topology,
    has_conflicting_order_tags,
    topologies_compatible,
)

__all__ = [
    "AIMEConfig",
    "AIMEExplorer",
    "BranchDecision",
    "BranchPolicy",
    "BranchPolicyConfig",
    "CONFLICT_ORDER_TAG_GROUPS",
    "CovarianceGrowthBranchPolicy",
    "EgoStrategySensitivityEvaluator",
    "EgoStrategySensitivityResult",
    "ExplorationReport",
    "InteractionAwareBranchPolicy",
    "InteractionBranchConfig",
    "InteractionDetectorConfig",
    "InteractionEvent",
    "InteractionEventType",
    "InteractionTopologySummary",
    "ParentProbabilityAccounting",
    "PassingOrder",
    "PruningConfig",
    "PruningResult",
    "RetainedCandidate",
    "TopologyAnalysis",
    "analyze_interaction_topology",
    "compute_relative_angle_topology",
    "detect_interaction_events",
    "has_conflicting_order_tags",
    "interaction_topologies_compatible",
    "point_to_polyline_distance",
    "prepare_hypothesis_probabilities",
    "prune_and_merge_hypotheses",
    "topologies_compatible",
    "verify_parent_probability_accounting",
]
