"""Decoupled AIME Explorer producing audited ScenarioTrees from any PredictionProvider.

Supports two explicit operating configurations:
- ``AIMEConfig.strict(...)``: full correctness fixes (probability conservation
  across merges/pruning, soft target-lane relevance, protected safety-critical
  modes, unified terminal states, deterministic budget enforcement).
- ``AIMEConfig.legacy_parity(...)``: configures pruning/merging/branching to
  mirror legacy ``ScenarioTreeGenerator`` thresholds on identical
  ``PredictionBatch`` inputs so new-vs-legacy behavior differences are directly
  measurable and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from planners.interactive_car.aime.branch_policy import (
    BranchDecision,
    BranchPolicy,
    BranchPolicyConfig,
    CovarianceGrowthBranchPolicy,
)
from planners.interactive_car.aime.interaction import (
    EgoStrategySensitivityEvaluator,
    EgoStrategySensitivityResult,
    InteractionAwareBranchPolicy,
    InteractionBranchConfig,
    InteractionDetectorConfig,
)
from planners.interactive_car.aime.pruning import (
    PruningConfig,
    PruningResult,
    prune_and_merge_hypotheses,
)
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams
from planners.interactive_car.prediction.base import (
    PredictionProvider,
    validate_prediction_batch,
)
from planners.interactive_car.scenario.node import (
    ChildExpansionSpec,
    ScenarioNode,
    TerminalReason,
)
from planners.interactive_car.scenario.tree import (
    ProbabilityAuditReport,
    ScenarioTree,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    ConditionedActorHistory,
    ContractValidationError,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
    PredictionRequest,
)


@dataclass(frozen=True)
class AIMEConfig:
    """Top-level configuration for ``AIMEExplorer``."""

    mode: str = "strict"  # "strict" | "legacy_parity" | "interaction_aware"
    horizon_s: float = 5.0
    sample_period_s: float = 0.1
    max_depth: int = 3
    max_total_nodes: int = 64
    max_leaf_nodes: int = 16
    max_prediction_calls: int = 32
    time_budget_ms: float | None = None
    pruning: PruningConfig = field(default_factory=PruningConfig)
    branch_policy: BranchPolicyConfig = field(default_factory=BranchPolicyConfig)
    interaction_branch: InteractionBranchConfig | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("strict", "legacy_parity", "interaction_aware"):
            raise ContractValidationError(f"Unknown AIMEConfig.mode '{self.mode}'")
        if self.horizon_s <= 0.0 or self.sample_period_s <= 0.0:
            raise ContractValidationError("horizon_s and sample_period_s must be > 0")
        if self.max_depth < 1:
            raise ContractValidationError("max_depth must be >= 1")
        if self.max_total_nodes < 2:
            raise ContractValidationError("max_total_nodes must be >= 2")
        if self.max_leaf_nodes < 1:
            raise ContractValidationError("max_leaf_nodes must be >= 1")
        if self.max_prediction_calls < 1:
            raise ContractValidationError("max_prediction_calls must be >= 1")
        if self.time_budget_ms is not None and self.time_budget_ms <= 0.0:
            raise ContractValidationError("time_budget_ms must be > 0 when specified")

    @classmethod
    def strict(
        cls,
        *,
        horizon_s: float = 5.0,
        sample_period_s: float = 0.1,
        max_depth: int = 3,
        max_total_nodes: int = 64,
        max_leaf_nodes: int = 16,
        max_prediction_calls: int = 32,
        time_budget_ms: float | None = None,
        pruning: PruningConfig | None = None,
        branch_policy: BranchPolicyConfig | None = None,
    ) -> "AIMEConfig":
        """Default production configuration with all M2 correctness fixes enabled."""
        plan_steps = max(1, int(round(horizon_s / sample_period_s)))
        return cls(
            mode="strict",
            horizon_s=horizon_s,
            sample_period_s=sample_period_s,
            max_depth=max_depth,
            max_total_nodes=max_total_nodes,
            max_leaf_nodes=max_leaf_nodes,
            max_prediction_calls=max_prediction_calls,
            time_budget_ms=time_budget_ms,
            pruning=pruning
            or PruningConfig(
                min_mode_probability=0.001,
                min_joint_probability=0.001,
                target_lane_distance_threshold_m=10.0,
                target_lane_pruning_mode="soft_signal",
                protect_safety_critical=True,
                preserve_merged_probability=True,
                require_same_order_tags_for_merge=True,
                horizon_steps_for_topology=plan_steps,
            ),
            branch_policy=branch_policy
            or BranchPolicyConfig(
                covariance_growth_ratio=9.0,
                check_step_stride=2,
                root_compare_index_offset=1,
                horizon_steps=plan_steps,
                covariance_metric="principal_sigma",
            ),
        )

    @classmethod
    def legacy_parity(
        cls,
        *,
        horizon_s: float = 5.0,
        sample_period_s: float = 0.1,
        max_depth: int = 5,
        tar_dist_thres: float = 10.0,
        preserve_merged_probability: bool = False,
    ) -> "AIMEConfig":
        """Legacy MIND parity configuration for exact M0 fixture comparison."""
        plan_steps = max(1, int(round(horizon_s / sample_period_s)))
        return cls(
            mode="legacy_parity",
            horizon_s=horizon_s,
            sample_period_s=sample_period_s,
            max_depth=max_depth,
            max_total_nodes=256,
            max_leaf_nodes=64,
            max_prediction_calls=128,
            pruning=PruningConfig(
                min_mode_probability=0.001,
                min_joint_probability=0.001,
                target_lane_distance_threshold_m=tar_dist_thres,
                target_lane_pruning_mode="hard_prune",
                protect_safety_critical=False,
                preserve_merged_probability=preserve_merged_probability,
                require_same_order_tags_for_merge=False,
                horizon_steps_for_topology=None,  # legacy uses full pred_len (60) for topo
            ),
            branch_policy=BranchPolicyConfig(
                covariance_growth_ratio=9.0,
                check_step_stride=2,
                root_compare_index_offset=1,
                base_sigma_offset=1e-5,
                horizon_steps=plan_steps,
                covariance_metric="max_axis_sigma",
            ),
        )

    @classmethod
    def interaction_aware(
        cls,
        *,
        horizon_s: float = 5.0,
        sample_period_s: float = 0.1,
        max_depth: int = 3,
        max_total_nodes: int = 48,
        max_leaf_nodes: int = 16,
        max_prediction_calls: int = 24,
        time_budget_ms: float | None = None,
        detector: InteractionDetectorConfig | None = None,
        interaction_branch: InteractionBranchConfig | None = None,
        pruning: PruningConfig | None = None,
    ) -> "AIMEConfig":
        """M3 interaction-aware configuration (Topology -> Strategy Sensitivity -> Adaptive Branching)."""
        plan_steps = max(1, int(round(horizon_s / sample_period_s)))
        det_cfg = detector or InteractionDetectorConfig()
        ib_cfg = interaction_branch or InteractionBranchConfig(
            detector=det_cfg,
            auxiliary_cov_policy=BranchPolicyConfig(
                covariance_growth_ratio=9.0,
                check_step_stride=2,
                root_compare_index_offset=1,
                horizon_steps=plan_steps,
            ),
        )
        return cls(
            mode="interaction_aware",
            horizon_s=horizon_s,
            sample_period_s=sample_period_s,
            max_depth=max_depth,
            max_total_nodes=max_total_nodes,
            max_leaf_nodes=max_leaf_nodes,
            max_prediction_calls=max_prediction_calls,
            time_budget_ms=time_budget_ms,
            pruning=pruning
            or PruningConfig(
                min_mode_probability=0.001,
                min_joint_probability=0.001,
                target_lane_distance_threshold_m=10.0,
                target_lane_pruning_mode="soft_signal",
                protect_safety_critical=True,
                preserve_merged_probability=True,
                require_same_order_tags_for_merge=True,
                horizon_steps_for_topology=plan_steps,
                use_interaction_topology=True,
                interaction_detector=det_cfg,
            ),
            branch_policy=ib_cfg.auxiliary_cov_policy,
            interaction_branch=ib_cfg,
        )


@dataclass
class ExplorationReport:
    """Complete auditable output of one ``AIMEExplorer.explore()`` invocation."""

    status: PlannerStatus
    tree: ScenarioTree
    prediction_calls: int
    total_nodes: int
    terminal_leaf_count: int
    max_depth_reached: int
    branch_decisions: dict[str, BranchDecision]
    pruning_reports: dict[str, PruningResult]
    probability_audit: ProbabilityAuditReport
    termination_reasons_count: dict[str, int]
    elapsed_ms: float
    warnings: list[str] = field(default_factory=list)
    strategy_sensitivity: dict[str, EgoStrategySensitivityResult] = field(default_factory=dict)


def _slice_hypothesis(
    hyp: JointInteractionHypothesis,
    num_steps: int,
) -> JointInteractionHypothesis:
    """Return a copy of ``hyp`` truncated to ``num_steps`` prediction steps."""
    k = max(1, min(int(num_steps), hyp.num_steps))
    sliced_trajs: dict[str, ActorPredictedTrajectory] = {}
    for aid, traj in hyp.actor_trajectories.items():
        sliced_trajs[aid] = ActorPredictedTrajectory(
            actor_id=traj.actor_id,
            timestamps=traj.timestamps[:k].copy(),
            positions=traj.positions[:k].copy(),
            headings=traj.headings[:k].copy() if traj.headings is not None else None,
            velocities=traj.velocities[:k].copy() if traj.velocities is not None else None,
            covariance=traj.covariance[:k].copy() if traj.covariance is not None else None,
            covariance_semantics=traj.covariance_semantics,
            occupancy=traj.occupancy,
            shape_length=traj.shape_length,
            shape_width=traj.shape_width,
        )
    return JointInteractionHypothesis(
        mode_id=hyp.mode_id,
        conditional_probability=hyp.conditional_probability,
        actor_trajectories=sliced_trajs,
        interaction_tags=set(hyp.interaction_tags),
        topology_hint=hyp.topology_hint,
        confidence_semantics=hyp.confidence_semantics,
        source_id=hyp.source_id,
    )


def _build_conditioned_history(
    tree: ScenarioTree,
    node: ScenarioNode,
) -> dict[str, ConditionedActorHistory]:
    """Assemble concatenated conditioned actor trajectories along root -> ``node``."""
    path = tree.get_path_to_root(node.node_id)
    actor_chunks: dict[str, list[ActorPredictedTrajectory]] = {}
    for step_node in path[1:]:  # skip root (which has no segment hypothesis)
        if step_node.hypothesis is None:
            continue
        for aid, traj in step_node.hypothesis.actor_trajectories.items():
            actor_chunks.setdefault(aid, []).append(traj)

    history: dict[str, ConditionedActorHistory] = {}
    for aid, chunks in actor_chunks.items():
        ts = np.concatenate([c.timestamps for c in chunks], axis=0)
        pos = np.concatenate([c.positions for c in chunks], axis=0)
        vels = (
            np.concatenate([c.velocities for c in chunks], axis=0)
            if all(c.velocities is not None for c in chunks)
            else None
        )
        hdgs = (
            np.concatenate([c.headings for c in chunks], axis=0)
            if all(c.headings is not None for c in chunks)
            else None
        )
        history[aid] = ConditionedActorHistory(
            actor_id=aid,
            timestamps=ts,
            positions=pos,
            velocities=vels,
            headings=hdgs,
        )
    return history


class AIMEExplorer:
    """Adaptive Interaction Modality Exploration decoupled from neural networks."""

    def __init__(
        self,
        config: AIMEConfig | None = None,
        *,
        branch_policy: BranchPolicy | None = None,
        vehicle_params: PassengerCarParams | None = None,
    ) -> None:
        self.config = config or AIMEConfig.strict()
        if branch_policy is not None:
            self.branch_policy: BranchPolicy = branch_policy
        elif self.config.mode == "interaction_aware":
            self.branch_policy = InteractionAwareBranchPolicy(self.config.interaction_branch)
        else:
            self.branch_policy = CovarianceGrowthBranchPolicy(self.config.branch_policy)
        self.sensitivity_evaluator: EgoStrategySensitivityEvaluator | None = (
            EgoStrategySensitivityEvaluator(vehicle_params=vehicle_params)
            if self.config.mode == "interaction_aware"
            else None
        )

    def explore(
        self,
        observation: ObservationFrame,
        provider: PredictionProvider,
        *,
        request_prefix: str = "aime",
    ) -> ExplorationReport:
        """Build an audited ``ScenarioTree`` from ``observation`` via ``provider``."""
        t0 = time.perf_counter()
        cfg = self.config
        total_plan_steps = max(1, int(round(cfg.horizon_s / cfg.sample_period_s)))

        tree = ScenarioTree(
            root_id="root",
            root_timestamp=observation.timestamp,
            coordinate_frame=observation.coordinate_frame,
            metadata={
                "aime_mode": cfg.mode,
                "horizon_s": cfg.horizon_s,
                "sample_period_s": cfg.sample_period_s,
                "source_id": observation.source_id,
            },
        )
        branch_decisions: dict[str, BranchDecision] = {}
        pruning_reports: dict[str, PruningResult] = {}
        strategy_sensitivity: dict[str, EgoStrategySensitivityResult] = {}
        warnings: list[str] = []
        prediction_calls = 0

        # Track elapsed steps & cumulative sigma offsets per node_id.
        elapsed_steps_by_node: dict[str, int] = {"root": 0}
        sigma_offsets_by_node: dict[str, dict[str, float]] = {"root": {}}

        def _elapsed_ms() -> float:
            return (time.perf_counter() - t0) * 1000.0

        def _terminate_remaining_active(reason: TerminalReason, warning_msg: str | None = None) -> None:
            if warning_msg:
                warnings.append(warning_msg)
            for active_node in list(tree.get_active_leaves()):
                tree.mark_terminal(active_node.node_id, reason)

        def _budget_remaining_children(parent_node: ScenarioNode) -> int | None:
            node_room = cfg.max_total_nodes - tree.size()
            # Expanding one leaf into k children adds (k - 1) leaves.
            current_leaves = len(tree.get_leaf_nodes())
            leaf_room = cfg.max_leaf_nodes - current_leaves + 1
            room = min(node_room, leaf_room)
            if cfg.pruning.max_children_per_node is not None:
                room = min(room, cfg.pruning.max_children_per_node)
            return room

        while True:
            active_leaves = tree.get_active_leaves()
            if not active_leaves:
                break

            for parent_node in active_leaves:
                # 1. Check time & call budgets before issuing a prediction request.
                if cfg.time_budget_ms is not None and _elapsed_ms() >= cfg.time_budget_ms:
                    _terminate_remaining_active(
                        TerminalReason.NODE_BUDGET, "time_budget_exceeded"
                    )
                    break

                if prediction_calls >= cfg.max_prediction_calls:
                    _terminate_remaining_active(
                        TerminalReason.NODE_BUDGET, "max_prediction_calls_reached"
                    )
                    break

                # Check depth budget (defensive; children are also capped upon creation).
                if parent_node.depth >= cfg.max_depth:
                    tree.mark_terminal(parent_node.node_id, TerminalReason.MAX_DEPTH)
                    continue

                parent_elapsed = elapsed_steps_by_node[parent_node.node_id]
                remaining_steps = total_plan_steps - parent_elapsed
                if remaining_steps <= 0:
                    tree.mark_terminal(parent_node.node_id, TerminalReason.HORIZON_REACHED)
                    continue

                # Check node/leaf budget room before expanding.
                max_children_room = _budget_remaining_children(parent_node)
                if max_children_room is not None and max_children_room < 1:
                    tree.mark_terminal(parent_node.node_id, TerminalReason.NODE_BUDGET)
                    warnings.append(f"budget_exhausted_at:{parent_node.node_id}")
                    continue

                # 2. Construct PredictionRequest (root vs conditioned).
                is_root = parent_node.is_root
                cond_history: dict[str, ConditionedActorHistory] | None = None
                branch_ctx_id: str | None = None
                if not is_root:
                    if not provider.supports_conditioned_prediction:
                        tree.mark_terminal(parent_node.node_id, TerminalReason.ONE_SHOT_PROVIDER)
                        continue
                    cond_history = _build_conditioned_history(tree, parent_node)
                    branch_ctx_id = parent_node.branch_context_id or parent_node.node_id

                req_horizon_s = float(remaining_steps) * cfg.sample_period_s
                prediction_calls += 1
                req = PredictionRequest(
                    observation=observation,
                    branch_context_id=branch_ctx_id,
                    conditioned_history=cond_history,
                    horizon_s=req_horizon_s,
                    sample_period_s=cfg.sample_period_s,
                    coordinate_frame=observation.coordinate_frame,
                    request_id=f"{request_prefix}_call_{prediction_calls:03d}",
                )

                # 3. Call provider and validate contract.
                batch = provider.predict(req)
                validate_prediction_batch(batch, req)

                if batch.is_empty_prediction or len(batch.hypotheses) == 0:
                    tree.mark_terminal(parent_node.node_id, TerminalReason.EMPTY_PREDICTION)
                    warnings.append(f"empty_prediction_at:{parent_node.node_id}")
                    continue

                # 4. Prune & merge with effective per-node budget cap.
                eff_pruning_cfg = PruningConfig(
                    min_mode_probability=cfg.pruning.min_mode_probability,
                    min_joint_probability=cfg.pruning.min_joint_probability,
                    target_lane_distance_threshold_m=cfg.pruning.target_lane_distance_threshold_m,
                    target_lane_pruning_mode=cfg.pruning.target_lane_pruning_mode,
                    protect_safety_critical=cfg.pruning.protect_safety_critical,
                    safety_critical_clearance_m=cfg.pruning.safety_critical_clearance_m,
                    merge_angle_threshold_rad=cfg.pruning.merge_angle_threshold_rad,
                    preserve_merged_probability=cfg.pruning.preserve_merged_probability,
                    require_same_order_tags_for_merge=cfg.pruning.require_same_order_tags_for_merge,
                    max_children_per_node=max_children_room,
                    max_pruned_probability_mass=cfg.pruning.max_pruned_probability_mass,
                    horizon_steps_for_topology=cfg.pruning.horizon_steps_for_topology,
                    use_interaction_topology=cfg.pruning.use_interaction_topology,
                    interaction_detector=cfg.pruning.interaction_detector,
                )
                prune_res = prune_and_merge_hypotheses(
                    batch,
                    ego_id=observation.ego.actor_id,
                    parent_joint_probability=parent_node.joint_probability,
                    route_polyline=observation.route_polyline,
                    config=eff_pruning_cfg,
                )
                pruning_reports[parent_node.node_id] = prune_res
                warnings.extend(prune_res.warnings)

                if not prune_res.retained:
                    tree.expand_node(
                        parent_node.node_id,
                        [],
                        pruned_mass=prune_res.pruned_probability_mass,
                        residual_mass=prune_res.residual_probability_mass,
                        empty_reason=TerminalReason.NO_VALID_CHILDREN,
                    )
                    warnings.append(f"all_hypotheses_pruned_at:{parent_node.node_id}")
                    continue

                # 5. Decide branch times for each retained child and expand ScenarioTree.
                parent_sensitivity: EgoStrategySensitivityResult | None = None
                if self.sensitivity_evaluator is not None and parent_node.is_root:
                    parent_sensitivity = self.sensitivity_evaluator.evaluate(
                        observation,
                        [c.hypothesis for c in prune_res.retained],
                        eval_horizon_s=cfg.horizon_s,
                    )
                    strategy_sensitivity[parent_node.node_id] = parent_sensitivity

                child_specs: list[ChildExpansionSpec] = []
                child_decisions: dict[str, BranchDecision] = {}
                child_seg_steps: dict[str, int] = {}
                child_sigma_offsets: dict[str, dict[str, float]] = {}

                parent_sig_offsets = sigma_offsets_by_node[parent_node.node_id]
                for idx, cand in enumerate(prune_res.retained):
                    child_id = f"d{parent_node.depth + 1}_{parent_node.node_id}_{idx}"
                    if isinstance(self.branch_policy, InteractionAwareBranchPolicy):
                        decision = self.branch_policy.decide(
                            cand.hypothesis,
                            depth=parent_node.depth + 1,
                            remaining_steps=remaining_steps,
                            topology=cand.topology,
                            safety_critical=cand.safety_critical,
                            cumulative_sigma_offsets=parent_sig_offsets or None,
                            sensitivity=parent_sensitivity,
                            interaction_summary=cand.interaction_summary,
                            ego_id=observation.ego.actor_id,
                        )
                    else:
                        decision = self.branch_policy.decide(
                            cand.hypothesis,
                            depth=parent_node.depth + 1,
                            remaining_steps=remaining_steps,
                            topology=cand.topology,
                            safety_critical=cand.safety_critical,
                            cumulative_sigma_offsets=parent_sig_offsets or None,
                        )
                    child_decisions[child_id] = decision

                    # If provider is one-shot, keep the full remaining horizon segment
                    # (do not truncate for a follow-up conditioned call that cannot happen).
                    if batch.supports_conditioned_prediction and decision.should_branch:
                        seg_steps = min(decision.branch_step_index, remaining_steps, cand.hypothesis.num_steps)
                    else:
                        seg_steps = min(remaining_steps, cand.hypothesis.num_steps)

                    sliced_hyp = _slice_hypothesis(cand.hypothesis, seg_steps)
                    seg_start = float(parent_node.timestamp)
                    seg_end = float(sliced_hyp.end_time)
                    child_seg_steps[child_id] = seg_steps

                    # Record cumulative sigma offset at end of segment for next conditioned call.
                    next_offsets: dict[str, float] = {}
                    for aid, traj in sliced_hyp.actor_trajectories.items():
                        sig = traj.max_sigma()
                        prev_off = parent_sig_offsets.get(aid, cfg.branch_policy.base_sigma_offset)
                        if sig is not None and sig.size > 0:
                            next_offsets[aid] = prev_off + float(sig[-1])
                        else:
                            next_offsets[aid] = prev_off
                    child_sigma_offsets[child_id] = next_offsets

                    child_specs.append(
                        ChildExpansionSpec(
                            node_id=child_id,
                            hypothesis_id=cand.hypothesis.mode_id,
                            conditional_probability=cand.conditional_probability,
                            branch_time_s=float(seg_end - observation.timestamp),
                            timestamp=seg_end,
                            segment_start_s=seg_start,
                            segment_end_s=seg_end,
                            topology_signature=(
                                cand.interaction_summary.signature
                                if cand.interaction_summary is not None
                                else cand.topology.signature
                            ),
                            branch_context_id=child_id,
                            safety_critical=cand.safety_critical,
                            merged_from=list(cand.merged_from),
                            merged_probability_mass=cand.merged_probability_mass,
                            hypothesis=sliced_hyp,
                        )
                    )

                created_children = tree.expand_node(
                    parent_node.node_id,
                    child_specs,
                    pruned_mass=prune_res.pruned_probability_mass,
                    residual_mass=prune_res.residual_probability_mass,
                )

                # 6. Classify each newly created child as ACTIVE (continue branching) or TERMINAL.
                for child in created_children:
                    decision = child_decisions[child.node_id]
                    branch_decisions[child.node_id] = decision
                    seg_steps = child_seg_steps[child.node_id]
                    child_elapsed = parent_elapsed + seg_steps
                    elapsed_steps_by_node[child.node_id] = child_elapsed
                    sigma_offsets_by_node[child.node_id] = child_sigma_offsets[child.node_id]

                    if not batch.supports_conditioned_prediction:
                        tree.mark_terminal(child.node_id, TerminalReason.ONE_SHOT_PROVIDER)
                    elif not decision.should_branch:
                        tree.mark_terminal(child.node_id, TerminalReason.HORIZON_REACHED)
                    elif child_elapsed >= total_plan_steps:
                        tree.mark_terminal(child.node_id, TerminalReason.HORIZON_REACHED)
                    elif child.depth >= cfg.max_depth:
                        tree.mark_terminal(child.node_id, TerminalReason.MAX_DEPTH)
                    # Otherwise keep ACTIVE for the next conditioned expansion round.

        # Guarantee zero active leaves remain.
        if tree.get_active_leaves():  # pragma: no cover - defensive safety net
            _terminate_remaining_active(TerminalReason.NODE_BUDGET, "forced_terminal_cleanup")

        audit = tree.audit_probability_conservation()
        terminal_leaves = tree.get_terminal_leaves(include_empty=False)
        all_leaves = tree.get_leaf_nodes()

        reason_counts: dict[str, int] = {}
        for leaf in all_leaves:
            key = leaf.terminal_reason.value if leaf.terminal_reason is not None else "none"
            reason_counts[key] = reason_counts.get(key, 0) + 1

        if len(terminal_leaves) > 0:
            status = PlannerStatus.SUCCESS
        elif tree.root.terminal_reason == TerminalReason.EMPTY_PREDICTION:
            status = PlannerStatus.NO_PREDICTION
        else:
            status = PlannerStatus.NO_FEASIBLE_SCENARIO

        return ExplorationReport(
            status=status,
            tree=tree,
            prediction_calls=prediction_calls,
            total_nodes=tree.size(),
            terminal_leaf_count=len(terminal_leaves),
            max_depth_reached=tree.max_depth,
            branch_decisions=branch_decisions,
            pruning_reports=pruning_reports,
            probability_audit=audit,
            termination_reasons_count=reason_counts,
            elapsed_ms=_elapsed_ms(),
            warnings=warnings,
            strategy_sensitivity=strategy_sensitivity,
        )
