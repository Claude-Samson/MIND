"""AIME pruning, target-lane relevance scoring, and probability-preserving merging.

Addresses:
- LEG-03: Aggregates probability mass when merging topologically compatible modes
  (with an opt-in diagnostic flag ``preserve_merged_probability=False`` solely
  for quantifying legacy MIND parity diffs without losing auditability).
- LEG-04: Downgrades target-lane distance pruning from a hard filter to a
  configurable soft relevance signal by default, and NEVER hard-prunes
  safety-critical branches when ``protect_safety_critical=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from planners.interactive_car.aime.interaction import (
    InteractionDetectorConfig,
    InteractionTopologySummary,
    analyze_interaction_topology,
    interaction_topologies_compatible,
)

from planners.interactive_car.aime.probability import (
    ParentProbabilityAccounting,
    prepare_hypothesis_probabilities,
    verify_parent_probability_accounting,
)
from planners.interactive_car.aime.topology import (
    TopologyAnalysis,
    compute_relative_angle_topology,
    topologies_compatible,
)
from planners.interactive_car.types import (
    ContractValidationError,
    JointInteractionHypothesis,
    PredictionBatch,
)


def point_to_polyline_distance(point: np.ndarray, polyline: np.ndarray) -> float:
    """Exact minimum Euclidean distance from a 2D point to a 2D polyline."""
    pt = np.asarray(point, dtype=np.float64).reshape(2)
    poly = np.asarray(polyline, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[0] == 0 or poly.shape[1] != 2:
        return 0.0
    if poly.shape[0] == 1:
        return float(np.linalg.norm(pt - poly[0]))

    seg_start = poly[:-1]
    seg_end = poly[1:]
    seg_vec = seg_end - seg_start
    seg_len_sq = np.sum(seg_vec * seg_vec, axis=1)

    diff = pt[None, :] - seg_start
    # Safe projection factor t in [0, 1].
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg_len_sq > 1e-12, np.sum(diff * seg_vec, axis=1) / seg_len_sq, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_start + t[:, None] * seg_vec
    dists = np.linalg.norm(pt[None, :] - proj, axis=1)
    return float(np.min(dists))


@dataclass(frozen=True)
class PruningConfig:
    """Configurable pruning & merging rules for AIME."""

    min_mode_probability: float = 0.001
    min_joint_probability: float = 0.001
    target_lane_distance_threshold_m: float | None = 10.0
    target_lane_pruning_mode: str = "soft_signal"  # "soft_signal" | "hard_prune" | "disabled"
    protect_safety_critical: bool = True
    safety_critical_clearance_m: float = 3.5
    merge_angle_threshold_rad: float = math.pi / 6.0
    preserve_merged_probability: bool = True
    require_same_order_tags_for_merge: bool = True
    max_children_per_node: int | None = None
    max_pruned_probability_mass: float | None = None
    horizon_steps_for_topology: int | None = None
    use_interaction_topology: bool = False
    interaction_detector: InteractionDetectorConfig = field(
        default_factory=InteractionDetectorConfig
    )

    def __post_init__(self) -> None:
        if self.target_lane_pruning_mode not in ("soft_signal", "hard_prune", "disabled"):
            raise ContractValidationError(
                f"Invalid target_lane_pruning_mode '{self.target_lane_pruning_mode}'"
            )
        if self.min_mode_probability < 0.0 or self.min_joint_probability < 0.0:
            raise ContractValidationError("Probability thresholds must be >= 0")
        if self.merge_angle_threshold_rad < 0.0:
            raise ContractValidationError("merge_angle_threshold_rad must be >= 0")
        if self.max_children_per_node is not None and self.max_children_per_node < 1:
            raise ContractValidationError("max_children_per_node must be >= 1")


@dataclass
class RetainedCandidate:
    """One retained (possibly merged) interaction hypothesis after prune+merge."""

    hypothesis: JointInteractionHypothesis
    conditional_probability: float
    merged_from: list[str]
    merged_probability_mass: float
    topology: TopologyAnalysis
    safety_critical: bool
    target_lane_distance_m: float | None
    relevance_score: float
    interaction_summary: InteractionTopologySummary | None = None


@dataclass
class PruningResult:
    """Full auditable result of one AIME prune+merge pass."""

    retained: list[RetainedCandidate]
    pruned_mode_ids: list[str]
    pruned_reasons: dict[str, str]
    pruned_probability_mass: float
    residual_probability_mass: float
    dropped_merge_mass: float
    accounting: ParentProbabilityAccounting
    warnings: list[str] = field(default_factory=list)


def _is_safety_critical(
    hypothesis: JointInteractionHypothesis,
    topology: TopologyAnalysis,
    config: PruningConfig,
) -> bool:
    if "safety_critical" in hypothesis.interaction_tags:
        return True
    if (
        topology.overall_min_clearance_m is not None
        and topology.overall_min_clearance_m <= config.safety_critical_clearance_m
    ):
        return True
    return False


def _ego_terminal_target_lane_dist(
    hypothesis: JointInteractionHypothesis,
    ego_id: str,
    route_polyline: np.ndarray | None,
    horizon_steps: int | None,
) -> tuple[float | None, float]:
    if route_polyline is None or route_polyline.size == 0:
        return None, 0.0
    ego_traj = hypothesis.actor_trajectories[ego_id]
    idx = (min(horizon_steps, ego_traj.num_steps) - 1) if horizon_steps is not None else -1
    ego_end = ego_traj.positions[idx]
    dist = point_to_polyline_distance(ego_end, route_polyline)
    sigma_arr = ego_traj.max_sigma()
    sigma = float(sigma_arr[idx]) if sigma_arr is not None else 0.0
    return dist, sigma


def prune_and_merge_hypotheses(
    batch: PredictionBatch,
    *,
    ego_id: str = "AV",
    parent_joint_probability: float = 1.0,
    route_polyline: np.ndarray | None = None,
    config: PruningConfig | None = None,
) -> PruningResult:
    """Prune low-value modes, merge compatible topologies, and audit probability mass.

    Execution order (design doc §4.7):
    1. Validate raw probabilities and extract any input residual mass;
    2. Compute topology & mark safety-critical hypotheses;
    3. Sort descending by probability (safety-critical protected);
    4. Filter low-probability modes (and optional target-lane check, respecting
       ``protect_safety_critical``);
    5. Merge topologically compatible modes (summing probabilities unless
       ``preserve_merged_probability=False`` in legacy diagnostic mode);
    6. Enforce ``max_children_per_node`` budget prioritizing safety-critical
       candidates ahead of non-critical candidates;
    7. Verify exact parent probability accounting.
    """
    cfg = config or PruningConfig()
    probs_map, residual_mass, warnings = prepare_hypothesis_probabilities(batch)

    if batch.is_empty_prediction or len(batch.hypotheses) == 0:
        accounting = verify_parent_probability_accounting(
            [], pruned_mass=0.0, residual_mass=1.0
        )
        return PruningResult(
            retained=[],
            pruned_mode_ids=[],
            pruned_reasons={},
            pruned_probability_mass=0.0,
            residual_probability_mass=1.0,
            dropped_merge_mass=0.0,
            accounting=accounting,
            warnings=warnings,
        )

    # Sort hypotheses descending by conditional probability (stable deterministic tie-break on mode_id).
    ordered = sorted(
        batch.hypotheses,
        key=lambda h: (-probs_map[h.mode_id], h.mode_id),
    )

    pruned_ids: list[str] = []
    pruned_reasons: dict[str, str] = {}
    pruned_mass = 0.0
    candidates: list[RetainedCandidate] = []

    for hyp in ordered:
        cond_p = probs_map[hyp.mode_id]
        joint_p = parent_joint_probability * cond_p
        inter_summary: InteractionTopologySummary | None = None
        if cfg.use_interaction_topology:
            inter_summary = analyze_interaction_topology(
                hyp,
                ego_id=ego_id,
                horizon_steps=cfg.horizon_steps_for_topology,
                config=cfg.interaction_detector,
            )
            topo = inter_summary.base_topology
            safety_crit = _is_safety_critical(hyp, topo, cfg) or inter_summary.is_safety_critical
        else:
            topo = compute_relative_angle_topology(
                hyp,
                ego_id=ego_id,
                horizon_steps=cfg.horizon_steps_for_topology,
            )
            safety_crit = _is_safety_critical(hyp, topo, cfg)
        lane_dist, ego_sigma = _ego_terminal_target_lane_dist(
            hyp, ego_id, route_polyline, cfg.horizon_steps_for_topology
        )
        if lane_dist is not None and cfg.target_lane_distance_threshold_m is not None:
            relevance = math.exp(-max(0.0, lane_dist - ego_sigma) / max(cfg.target_lane_distance_threshold_m, 1e-3))
        else:
            relevance = 1.0

        # Step 4a: Low probability filter (safety-critical protected if configured).
        low_prob = (cond_p < cfg.min_mode_probability) or (joint_p < cfg.min_joint_probability)
        if low_prob and not (cfg.protect_safety_critical and safety_crit):
            pruned_ids.append(hyp.mode_id)
            pruned_reasons[hyp.mode_id] = "low_probability"
            pruned_mass += cond_p
            continue

        # Step 4b: Target-lane relevance check.
        if (
            cfg.target_lane_pruning_mode == "hard_prune"
            and lane_dist is not None
            and cfg.target_lane_distance_threshold_m is not None
            and (lane_dist - ego_sigma) > cfg.target_lane_distance_threshold_m
        ):
            if cfg.protect_safety_critical and safety_crit:
                warnings.append(f"protected_safety_critical_from_lane_prune:{hyp.mode_id}")
            else:
                pruned_ids.append(hyp.mode_id)
                pruned_reasons[hyp.mode_id] = "target_lane_distance"
                pruned_mass += cond_p
                continue

        candidates.append(
            RetainedCandidate(
                hypothesis=hyp,
                conditional_probability=cond_p,
                merged_from=[hyp.mode_id],
                merged_probability_mass=0.0,
                topology=topo,
                safety_critical=safety_crit,
                target_lane_distance_m=lane_dist,
                relevance_score=relevance,
                interaction_summary=inter_summary,
            )
        )

    # Step 5: Greedy topology-compatible merging (preserving probability mass in strict mode).
    merged_candidates: list[RetainedCandidate] = []
    dropped_merge_mass = 0.0
    remaining = list(candidates)
    while remaining:
        rep = remaining[0]
        next_remaining: list[RetainedCandidate] = []
        for other in remaining[1:]:
            if (
                cfg.use_interaction_topology
                and rep.interaction_summary is not None
                and other.interaction_summary is not None
            ):
                compat = interaction_topologies_compatible(
                    rep.interaction_summary,
                    other.interaction_summary,
                    angle_threshold_rad=cfg.merge_angle_threshold_rad,
                    tags1=rep.hypothesis.interaction_tags,
                    tags2=other.hypothesis.interaction_tags,
                )
            else:
                compat = topologies_compatible(
                    rep.topology,
                    other.topology,
                    angle_threshold_rad=cfg.merge_angle_threshold_rad,
                    require_same_order_tags=cfg.require_same_order_tags_for_merge,
                    tags1=rep.hypothesis.interaction_tags,
                    tags2=other.hypothesis.interaction_tags,
                )
            if compat:
                rep.merged_from.append(other.hypothesis.mode_id)
                rep.safety_critical = rep.safety_critical or other.safety_critical
                if cfg.preserve_merged_probability:
                    rep.conditional_probability += other.conditional_probability
                    rep.merged_probability_mass += other.conditional_probability
                else:
                    # Legacy diagnostic parity: keep rep's original prob and account dropped mass transparently.
                    dropped_merge_mass += other.conditional_probability
                    pruned_mass += other.conditional_probability
                    pruned_ids.append(other.hypothesis.mode_id)
                    pruned_reasons[other.hypothesis.mode_id] = "legacy_dropped_merge_mass"
            else:
                next_remaining.append(other)
        merged_candidates.append(rep)
        remaining = next_remaining

    # Step 6: Per-node branching factor budget (safety-critical prioritized over pure probability).
    if cfg.max_children_per_node is not None and len(merged_candidates) > cfg.max_children_per_node:
        ranked = sorted(
            merged_candidates,
            key=lambda c: (
                0 if (cfg.protect_safety_critical and c.safety_critical) else 1,
                -c.conditional_probability,
                c.hypothesis.mode_id,
            ),
        )
        kept = ranked[: cfg.max_children_per_node]
        dropped = ranked[cfg.max_children_per_node :]
        for d in dropped:
            pruned_ids.append(d.hypothesis.mode_id)
            pruned_reasons[d.hypothesis.mode_id] = "max_children_budget"
            pruned_mass += d.conditional_probability
        # Restore descending probability ordering among kept candidates.
        merged_candidates = sorted(
            kept, key=lambda c: (-c.conditional_probability, c.hypothesis.mode_id)
        )

    if (
        cfg.max_pruned_probability_mass is not None
        and pruned_mass > cfg.max_pruned_probability_mass
    ):
        warnings.append(
            f"pruned_mass_exceeded_threshold:{pruned_mass:.4f}>{cfg.max_pruned_probability_mass:.4f}"
        )

    total_merged_absorbed = sum(c.merged_probability_mass for c in merged_candidates)
    accounting = verify_parent_probability_accounting(
        [c.conditional_probability for c in merged_candidates],
        pruned_mass=pruned_mass,
        residual_mass=residual_mass,
        merged_absorbed_mass=total_merged_absorbed,
        dropped_merge_mass=dropped_merge_mass,
    )
    if not accounting.is_conserved:
        raise ContractValidationError(
            f"Internal probability accounting failure: total={accounting.total_accounted_mass:.6f}"
        )

    return PruningResult(
        retained=merged_candidates,
        pruned_mode_ids=pruned_ids,
        pruned_reasons=pruned_reasons,
        pruned_probability_mass=pruned_mass,
        residual_probability_mass=residual_mass,
        dropped_merge_mass=dropped_merge_mass,
        accounting=accounting,
        warnings=warnings,
    )
