"""Tree-MINCO multi-scenario contingency problem, smooth CVaR objective, and planner (§8).

Joint objective:
    J_tree(z, eta) = J_expected(z) + lambda_risk * CVaR_alpha(R(z); eta) + J_residual(z)

Guarantees:
- Shared-prefix variables exist strictly ONCE in ``z`` (no penalty-enforced copies);
- Exact C^2 physical state continuity across every branch point;
- Non-duplicate edge probability accounting (independently auditable);
- Smooth Rockafellar-Uryasev CVaR on per-scenario safety risk losses ``R_s``;
- Explicit conservative handling of pruned/unmodeled residual probability mass;
- Independent ``SafetyVerifier`` check on EVERY retained scenario (never skipped).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Sequence

import numpy as np

from planners.interactive_car.optimization.base import (
    OptimizationProblem,
    OptimizationResult,
)
from planners.interactive_car.optimization.lbfgs_backend import (
    LBFGSConfig,
    SciPyLBFGSBackend,
)
from planners.interactive_car.optimization.objective import (
    DynamicCircleObstacle,
    ObjectiveWeights,
    StaticCircleObstacle,
    _polyline_projection_and_signed_lat,
    _smooth_hinge_and_grad,
    circles_from_static_obstacles,
    dynamic_circles_from_hypothesis,
)
from planners.interactive_car.safety.verifier import (
    DrivableCorridor,
    EgoTrajectory,
    SafetyReport,
    SafetyVerifier,
    StaticObstacle,
    VerifierConfig,
)
from planners.interactive_car.scenario.node import ScenarioNode
from planners.interactive_car.scenario.tree import ScenarioTree
from planners.interactive_car.trajectory.minco.path_time_minco import (
    PathTimeBoundary,
    PathTimeEvaluation,
    PathTimeSensitivity,
)
from planners.interactive_car.trajectory.single_planner import _sample_route_points
from planners.interactive_car.trajectory.tree_minco import (
    TreeEdgeSpec,
    TreeMINCO,
    TreeTrajectoryEvaluation,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    ContractValidationError,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
)
from planners.interactive_car.vehicle.bicycle_model import (
    ExtendedKinematicBicycle,
    wrap_angle,
)
from planners.interactive_car.vehicle.geometry import PassengerCarGeometry
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


def _smooth_pos(u: np.ndarray | float, beta: float) -> np.ndarray | float:
    """Overflow-safe smooth approximation ``(1/beta) * log(1 + exp(beta * u))`` of ``max(u, 0)``."""
    arr = np.asarray(u, dtype=np.float64)
    abs_x = np.abs(beta * arr)
    out = np.maximum(arr, 0.0) + np.log1p(np.exp(-np.minimum(abs_x, 700.0))) / beta
    return float(out) if np.ndim(u) == 0 else out


def _smooth_pos_deriv(u: np.ndarray | float, beta: float) -> np.ndarray | float:
    """Exact derivative ``sigmoid(beta * u)`` of ``_smooth_pos(u, beta)``."""
    arr = np.asarray(u, dtype=np.float64)
    x = np.clip(beta * arr, -60.0, 60.0)
    out = np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    return float(out) if np.ndim(u) == 0 else out


def _solve_smooth_cvar(
    risks: np.ndarray,
    probs: np.ndarray,
    alpha: float,
    beta: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Exact inner minimization of smooth Rockafellar-Uryasev CVaR via safeguarded Newton.

    Minimizes ``L(eta) = eta + (1 / (1 - alpha)) * sum_k probs[k] * phi_beta(risks[k] - eta)``.
    By the Envelope Theorem (``dL/d(eta) == 0`` at ``eta*``), the exact derivatives are:
      - ``d(CVaR)/d(risks[k]) = (probs[k] / (1 - alpha)) * sigmoid(beta * (risks[k] - eta*))``
      - ``d(CVaR)/d(probs[k]) = (1 / (1 - alpha)) * phi_beta(risks[k] - eta*)``

    Returns ``(cvar_val, eta_star, d_cvar_d_risks, d_cvar_d_probs)``.
    """
    r = np.asarray(risks, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    target = 1.0 - float(alpha)
    inv_tail = 1.0 / target
    p_sum = float(np.sum(p))
    if r.size == 0 or p_sum <= 1e-12:
        return 0.0, 0.0, np.zeros_like(r), np.zeros_like(p)

    # Bracket unique root of g(eta) = sum(p * sigmoid(beta * (r - eta))) - target == 0.
    # For small residual numerical case where p_sum <= target, cap target slightly below p_sum.
    eff_target = min(target, 0.999999 * p_sum)
    margin = 40.0 / max(beta, 1e-6)
    lo = float(np.min(r)) - margin
    hi = float(np.max(r)) + margin
    eta = float(np.dot(p, r) / p_sum)

    for _ in range(85):
        sig = _smooth_pos_deriv(r - eta, beta)
        g = float(np.dot(p, sig)) - eff_target
        if abs(g) < 1e-13:
            break
        if g > 0.0:
            lo = eta
        else:
            hi = eta
        # g'(eta) = -beta * sum(p * sig * (1 - sig)) <= 0
        dg = -beta * float(np.dot(p, sig * (1.0 - sig)))
        if dg < -1e-15:
            cand = eta - g / dg
            if lo < cand < hi:
                eta = cand
            else:
                eta = 0.5 * (lo + hi)
        else:
            eta = 0.5 * (lo + hi)
        if hi - lo < 1e-13 * max(1.0, abs(eta)):
            break

    diff = r - eta
    phi = _smooth_pos(diff, beta)
    sig = _smooth_pos_deriv(diff, beta)
    cvar_val = float(eta + inv_tail * float(np.dot(p, phi)))
    d_risks = inv_tail * p * sig
    d_probs = inv_tail * phi
    return cvar_val, float(eta), d_risks, d_probs


@dataclass(frozen=True)
class TreeRiskConfig:
    """Risk-sensitive CVaR and residual-mass parameters for Tree-MINCO (§8.4)."""

    cvar_alpha: float = 0.8
    lambda_risk: float = 1.0
    cvar_smooth_beta: float = 8.0
    scenario_feasibility_barrier_weight: float = 0.6
    residual_speed_risk_weight: float = 0.25
    default_shared_prefix_s: float = 1.2
    min_edge_duration_s: float = 0.4

    def __post_init__(self) -> None:
        if not (0.0 < self.cvar_alpha < 1.0):
            raise ContractValidationError(f"cvar_alpha must be in (0, 1), got {self.cvar_alpha}")
        if self.lambda_risk < 0.0 or self.cvar_smooth_beta <= 0.0:
            raise ContractValidationError("lambda_risk must be >= 0 and cvar_smooth_beta > 0")
        if self.residual_speed_risk_weight < 0.0:
            raise ContractValidationError("residual_speed_risk_weight must be >= 0")


@dataclass(frozen=True)
class TreeMINCOPlannerConfig:
    """Top-level configuration for ``TreeMINCOPlanner``."""

    horizon_s: float = 4.0
    num_path_pieces_per_edge: int = 2
    num_time_pieces_per_edge: int = 2
    samples_per_second: float = 8.0
    min_samples_per_edge: int = 7
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    risk: TreeRiskConfig = field(default_factory=TreeRiskConfig)
    lbfgs: LBFGSConfig = field(
        default_factory=lambda: LBFGSConfig(
            max_iterations=100, max_evaluations=200, ftol=1e-6, gtol=1e-4, timeout_ms=5000.0
        )
    )
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    obstacle_clearance_m: float = 0.85
    dynamic_obstacle_clearance_m: float = 4.2
    lane_clearance_m: float = 0.55
    ego_num_circles: int = 3
    sigma_inflation: float = 0.0
    max_rollout_pos_error_m: float = 0.8
    alm_max_outer_iterations: int = 2
    alm_initial_rho: float = 600.0
    alm_rho_scale: float = 3.0
    alm_max_rho: float = 50000.0
    alm_polish_max_iterations: int = 60
    use_cpp_accelerator: bool = True


@dataclass(frozen=True)
class ScenarioBinding:
    """Connects one terminal scenario leaf to its root->leaf edge path & full hypothesis."""

    scenario_id: str
    leaf_edge_id: str
    edge_path: tuple[str, ...]
    joint_probability: float
    safety_critical: bool
    topology_signature: str
    full_hypothesis: JointInteractionHypothesis


@dataclass(frozen=True)
class TreeCostBreakdown:
    """Transparent per-term, per-edge, and per-scenario cost & risk accounting."""

    total: float
    expected_cost: float
    cvar_risk: float
    residual_risk: float
    cvar_eta: float
    retained_probability_mass: float
    residual_probability_mass: float
    edge_probabilities: dict[str, float]
    edge_base_costs: dict[str, float]
    scenario_total_costs: dict[str, float]
    scenario_risk_losses: dict[str, float]
    scenario_probabilities: dict[str, float]


@dataclass
class TreeMINCOPlanReport:
    """Complete auditable output of one ``TreeMINCOPlanner.plan()`` cycle."""

    status: PlannerStatus
    shared_prefix_trajectory: EgoTrajectory | None
    scenario_trajectories: dict[str, EgoTrajectory]
    shared_prefix_rollout_error_m: float
    branch_continuity_max_errors: dict[str, float]
    cost_breakdown: TreeCostBreakdown | None
    optimization_result: OptimizationResult | None
    scenario_safety_reports: dict[str, SafetyReport]
    optimized_scenario_ids: tuple[str, ...]
    verified_scenario_ids: tuple[str, ...]
    tree_minco: TreeMINCO | None
    decision_variables: np.ndarray | None
    edge_topology_signatures: dict[str, str]
    elapsed_ms: float
    fallback_reason: str | None = None


def _concat_node_hypotheses(path_nodes: list[ScenarioNode], leaf_id: str) -> JointInteractionHypothesis:
    """Stitch segment hypotheses along a ``ScenarioTree`` root -> leaf path into one full hypothesis."""
    actor_chunks: dict[str, list[ActorPredictedTrajectory]] = {}
    tags: set[str] = set()
    for node in path_nodes[1:]:
        if node.hypothesis is None:
            continue
        tags.update(node.hypothesis.interaction_tags)
        for aid, traj in node.hypothesis.actor_trajectories.items():
            actor_chunks.setdefault(aid, []).append(traj)

    merged: dict[str, ActorPredictedTrajectory] = {}
    for aid, parts in actor_chunks.items():
        ts = np.concatenate([p.timestamps for p in parts], axis=0)
        pos = np.concatenate([p.positions for p in parts], axis=0)
        vel = (
            np.concatenate([p.velocities for p in parts], axis=0)
            if all(p.velocities is not None for p in parts)
            else None
        )
        hdg = (
            np.concatenate([p.headings for p in parts], axis=0)
            if all(p.headings is not None for p in parts)
            else None
        )
        cov = (
            np.concatenate([p.covariance for p in parts], axis=0)
            if all(p.covariance is not None for p in parts)
            else None
        )
        merged[aid] = ActorPredictedTrajectory(
            actor_id=aid,
            timestamps=ts,
            positions=pos,
            headings=hdg,
            velocities=vel,
            covariance=cov,
            covariance_semantics=parts[0].covariance_semantics,
            shape_length=parts[0].shape_length,
            shape_width=parts[0].shape_width,
        )
    return JointInteractionHypothesis(
        mode_id=leaf_id,
        conditional_probability=float(path_nodes[-1].joint_probability),
        actor_trajectories=merged,
        interaction_tags=tags,
        source_id="scenario_tree",
    )


def build_tree_minco_from_scenario_tree(
    observation: ObservationFrame,
    scenario_tree: ScenarioTree,
    vehicle_params: PassengerCarParams,
    target_speed_mps: float,
    config: TreeMINCOPlannerConfig,
) -> tuple[TreeMINCO, list[ScenarioBinding], float] | None:
    """Map an audited ``ScenarioTree`` into a ``TreeMINCO`` optimization graph + scenario bindings.

    Returns ``(tree_minco, scenario_bindings, residual_probability_mass)``, or
    ``None`` when the ``ScenarioTree`` contains zero valid terminal leaves.
    """
    leaves = scenario_tree.get_terminal_leaves(include_empty=False)
    if not leaves:
        return None

    audit = scenario_tree.audit_probability_conservation()
    if not audit.is_conserved:
        raise ContractValidationError(
            "ScenarioTree failed probability conservation audit before Tree-MINCO: "
            + "; ".join(audit.errors)
        )

    t0 = float(observation.timestamp)
    t_horizon_end = t0 + config.horizon_s
    max_acc_guess = 0.50 * vehicle_params.max_acceleration_mps2
    max_dec_guess = 0.50 * vehicle_params.max_deceleration_mps2
    min_dur = config.risk.min_edge_duration_s

    def _samples_for_dur(dur: float) -> int:
        return max(config.min_samples_per_edge, int(round(dur * config.samples_per_second)) + 1)

    def _reachable_scale(start_spd: float, dur: float) -> tuple[float, float]:
        if target_speed_mps >= start_spd:
            v_end = min(target_speed_mps, start_spd + max_acc_guess * dur)
        else:
            v_end = max(target_speed_mps, start_spd - max_dec_guess * dur, 0.0)
        seg_dist = max(0.5 * (start_spd + v_end) * dur, 0.8)
        return seg_dist, v_end

    # Identify active sub-tree rooted at scenario_tree.root containing only paths to valid leaves.
    valid_paths: dict[str, list[ScenarioNode]] = {
        leaf.node_id: scenario_tree.get_path_to_root(leaf.node_id) for leaf in leaves
    }
    active_node_ids: set[str] = set()
    for pnodes in valid_paths.values():
        for n in pnodes:
            active_node_ids.add(n.node_id)

    root_children = [cid for cid in scenario_tree.root.children_ids if cid in active_node_ids]
    edge_specs: list[TreeEdgeSpec] = []
    node_to_edge_id: dict[str, str] = {}

    if len(root_children) == 1:
        # Case A / C: ScenarioTree already starts with a single shared root child edge.
        first_node = scenario_tree.get_node(root_children[0])
        # Recursively map active nodes starting from first_node.
        def _add_subtree(
            node: ScenarioNode, parent_eid: str | None, cur_t_start: float, cur_spd: float
        ) -> None:
            active_kids = [cid for cid in node.children_ids if cid in active_node_ids]
            raw_end = float(node.segment_end_s)
            if not active_kids:
                t_end = max(cur_t_start + min_dur, min(raw_end, t_horizon_end))
                if raw_end < t_horizon_end - 1e-3:
                    t_end = min(t_horizon_end, max(cur_t_start + min_dur, raw_end))
            else:
                t_end = max(cur_t_start + min_dur, min(raw_end, t_horizon_end - min_dur))

            eid = f"edge_{node.node_id}"
            dur = t_end - cur_t_start
            seg_scale, v_end = _reachable_scale(cur_spd, dur)
            topo = ""
            if node.parent_id is not None and (node.parent_id, node.node_id) in scenario_tree.edges:
                topo = scenario_tree.edges[(node.parent_id, node.node_id)].topology_signature
            edge_specs.append(
                TreeEdgeSpec(
                    edge_id=eid,
                    parent_edge_id=parent_eid,
                    t_start_s=cur_t_start,
                    t_end_s=t_end,
                    path_scale_m=seg_scale,
                    num_path_pieces=config.num_path_pieces_per_edge,
                    num_time_pieces=config.num_time_pieces_per_edge,
                    num_eval_samples=_samples_for_dur(dur),
                    scenario_node_id=node.node_id,
                    topology_signature=topo,
                )
            )
            node_to_edge_id[node.node_id] = eid
            for cid in active_kids:
                _add_subtree(scenario_tree.get_node(cid), eid, t_end, v_end)

        _add_subtree(first_node, None, t0, float(observation.ego.speed))
    else:
        # Case B: Multiple depth-1 children from root -> insert a single shared commitment prefix!
        min_child_end = min(float(scenario_tree.get_node(cid).segment_end_s) for cid in root_children)
        max_allowed_prefix = max(min_dur, min(min_child_end, t_horizon_end) - min_dur)
        t_branch = min(t0 + config.risk.default_shared_prefix_s, t0 + max_allowed_prefix)
        if t_branch <= t0 + 0.5 * min_dur:
            t_branch = t0 + min(0.5 * config.horizon_s, min_dur)
        prefix_dur = t_branch - t0
        prefix_scale, v_branch = _reachable_scale(float(observation.ego.speed), prefix_dur)
        prefix_id = "edge_shared_prefix"
        edge_specs.append(
            TreeEdgeSpec(
                edge_id=prefix_id,
                parent_edge_id=None,
                t_start_s=t0,
                t_end_s=t_branch,
                path_scale_m=prefix_scale,
                num_path_pieces=config.num_path_pieces_per_edge,
                num_time_pieces=config.num_time_pieces_per_edge,
                num_eval_samples=_samples_for_dur(prefix_dur),
                scenario_node_id=None,
                topology_signature="shared_prefix",
            )
        )

        def _add_branch(
            node: ScenarioNode, parent_eid: str, cur_t_start: float, cur_spd: float
        ) -> None:
            active_kids = [cid for cid in node.children_ids if cid in active_node_ids]
            raw_end = float(node.segment_end_s)
            if not active_kids:
                t_end = max(cur_t_start + min_dur, min(raw_end, t_horizon_end))
            else:
                t_end = max(cur_t_start + min_dur, min(raw_end, t_horizon_end - min_dur))
            eid = f"edge_{node.node_id}"
            dur = t_end - cur_t_start
            seg_scale, v_end = _reachable_scale(cur_spd, dur)
            topo = ""
            if node.parent_id is not None and (node.parent_id, node.node_id) in scenario_tree.edges:
                topo = scenario_tree.edges[(node.parent_id, node.node_id)].topology_signature
            edge_specs.append(
                TreeEdgeSpec(
                    edge_id=eid,
                    parent_edge_id=parent_eid,
                    t_start_s=cur_t_start,
                    t_end_s=t_end,
                    path_scale_m=seg_scale,
                    num_path_pieces=config.num_path_pieces_per_edge,
                    num_time_pieces=config.num_time_pieces_per_edge,
                    num_eval_samples=_samples_for_dur(dur),
                    scenario_node_id=node.node_id,
                    topology_signature=topo,
                )
            )
            node_to_edge_id[node.node_id] = eid
            for cid in active_kids:
                _add_branch(scenario_tree.get_node(cid), eid, t_end, v_end)

        for cid in root_children:
            _add_branch(scenario_tree.get_node(cid), prefix_id, t_branch, v_branch)

    root_scale = edge_specs[0].path_scale_m
    ego = observation.ego
    root_boundary = PathTimeBoundary(
        t0=t0,
        x0=ego.x,
        y0=ego.y,
        v0=ego.speed,
        heading0=ego.heading,
        accel0=ego.acceleration,
        steering0=ego.steering_angle,
        path_scale_m=root_scale,
    )
    tree_minco = TreeMINCO(root_boundary, edge_specs, vehicle_params)

    bindings: list[ScenarioBinding] = []
    for leaf in leaves:
        leaf_eid = node_to_edge_id[leaf.node_id]
        epath = tuple(tree_minco.get_edge_path_to_root(leaf_eid))
        pnodes = valid_paths[leaf.node_id]
        full_hyp = _concat_node_hypotheses(pnodes, leaf.node_id)
        topo_sig = "->".join(
            tree_minco.edge_specs[e].topology_signature
            for e in epath
            if tree_minco.edge_specs[e].topology_signature
        )
        bindings.append(
            ScenarioBinding(
                scenario_id=leaf.node_id,
                leaf_edge_id=leaf_eid,
                edge_path=epath,
                joint_probability=float(leaf.joint_probability),
                safety_critical=any(n.safety_critical for n in pnodes),
                topology_signature=topo_sig,
                full_hypothesis=full_hyp,
            )
        )

    retained_mass = sum(b.joint_probability for b in bindings)
    residual_mass = max(0.0, 1.0 - retained_mass)
    return tree_minco, bindings, residual_mass


class TreeTrajectoryObjective:
    """Differentiable Tree-MINCO objective: Expected Cost + Smooth CVaR(Risk) + Residual Risk.

    Decision vector is ``Z = [z_tree, eta_cvar]`` (dim = ``tree_minco.num_variables + 1``).
    Every edge's base tracking/comfort/lane/kinematic cost is evaluated ONCE and
    weighted by its exact edge occurrence probability ``P(e) = sum_{s ni e} p_s``.
    Scenario-specific dynamic obstacle risks are evaluated per ``(edge, scenario)``
    pair and aggregated into per-scenario risk losses ``R_s`` fed into smooth CVaR.
    """

    def __init__(
        self,
        tree_minco: TreeMINCO,
        bindings: Sequence[ScenarioBinding],
        vehicle_params: PassengerCarParams,
        *,
        route_polyline: np.ndarray,
        target_speed_mps: float,
        ego_id: str = "AV",
        weights: ObjectiveWeights | None = None,
        risk_config: TreeRiskConfig | None = None,
        static_circles: Sequence[StaticCircleObstacle] = (),
        corridor: DrivableCorridor | None = None,
        obstacle_clearance_m: float = 0.85,
        dynamic_obstacle_clearance_m: float = 1.8,
        lane_clearance_m: float = 0.55,
        ego_num_circles: int = 3,
        sigma_inflation: float = 0.0,
        residual_probability_mass: float = 0.0,
    ) -> None:
        self.tree_minco = tree_minco
        self.bindings = list(bindings)
        self.params = vehicle_params
        self.route_polyline = np.asarray(route_polyline, dtype=np.float64)
        self.target_speed_mps = float(target_speed_mps)
        self.ego_id = ego_id
        self.weights = weights or ObjectiveWeights()
        self.risk_cfg = risk_config or TreeRiskConfig()
        self.static_circles = list(static_circles)
        self.corridor = corridor
        self.obstacle_clearance_m = float(obstacle_clearance_m)
        self.dynamic_obstacle_clearance_m = float(dynamic_obstacle_clearance_m)
        self.residual_mass = max(0.0, float(residual_probability_mass))

        geom = PassengerCarGeometry(vehicle_params)
        ref_circles = geom.covering_circles(0.0, 0.0, 0.0, num_circles=max(1, int(ego_num_circles)))
        self.ego_circle_offsets = np.array([c.x for c in ref_circles], dtype=np.float64)
        self.ego_circle_radius = float(ref_circles[0].radius)
        self.lane_clearance_m = float(lane_clearance_m)

        # Precompute quadrature weights per edge and scenario dynamic circles per (edge, scenario_idx).
        self.edge_quad_w: dict[str, np.ndarray] = {}
        for eid in tree_minco.edge_order:
            t = tree_minco.layouts[eid].rel_times
            dt = np.diff(t)
            qw = np.zeros_like(t)
            qw[0] = 0.5 * dt[0]
            qw[-1] = 0.5 * dt[-1]
            qw[1:-1] = 0.5 * (dt[:-1] + dt[1:])
            self.edge_quad_w[eid] = qw

        # Precompute vectorized dynamic obstacle tensors per (edge, scenario_idx):
        # centers [M, N, 2], radii [M, N], valid [M, N] for single-broadcast evaluation.
        self.edge_scen_dyn_packed: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        for s_idx, b in enumerate(self.bindings):
            for eid in b.edge_path:
                spec = tree_minco.edge_specs[eid]
                ts_edge = spec.t_start_s + tree_minco.layouts[eid].rel_times
                circles = dynamic_circles_from_hypothesis(
                    b.full_hypothesis,
                    ts_edge,
                    ego_id=self.ego_id,
                    sigma_inflation=sigma_inflation,
                    max_relevant_distance_m=28.0,
                )
                if circles:
                    c_arr = np.stack([c.centers for c in circles], axis=0)      # [M, N, 2]
                    r_arr = np.stack([c.radii for c in circles], axis=0)        # [M, N]
                    v_arr = np.stack([c.valid_mask for c in circles], axis=0)   # [M, N]
                    self.edge_scen_dyn_packed[(eid, s_idx)] = (c_arr, r_arr, v_arr)
                else:
                    self.edge_scen_dyn_packed[(eid, s_idx)] = None

        # Precompute which scenario indices pass through each edge.
        self.edge_to_scenarios: dict[str, list[int]] = {eid: [] for eid in tree_minco.edge_order}
        for s_idx, b in enumerate(self.bindings):
            for eid in b.edge_path:
                self.edge_to_scenarios[eid].append(s_idx)

        self.default_probs = np.array([b.joint_probability for b in self.bindings], dtype=np.float64)

        # Optional outer-loop Augmented Lagrangian state (inactive when alm_rho == 0.0).
        # 13 columns per knot: 0..10 knotwise kinematics + 11..12 discrete longitudinal FD jerk.
        self.alm_rho: float = 0.0
        self.alm_obs_scale: float = 1.0
        self.alm_kin_lambda: dict[str, np.ndarray] = {
            eid: np.zeros((tree_minco.layouts[eid].rel_times.shape[0], 13), dtype=np.float64)
            for eid in tree_minco.edge_order
        }

    def reset_alm_state(self) -> None:
        self.alm_rho = 0.0
        self.alm_obs_scale = 1.0
        for lam in self.alm_kin_lambda.values():
            lam.fill(0.0)

    def _kinematic_constraint_matrix(self, ev: PathTimeEvaluation) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(g[N, 13], j_norm[N])`` of smooth kinematic + discrete-FD-jerk inequalities ``g <= 0``."""
        p = self.params
        N = ev.rel_times.shape[0]
        g = np.empty((N, 13), dtype=np.float64)
        a_min_b = 0.95 * p.min_acceleration_mps2
        a_max_b = 0.95 * p.max_acceleration_mps2
        d_b = 0.95 * p.max_steering_rad
        ay_b = 0.95 * p.max_lateral_acceleration_mps2
        sr_b = 0.80 * p.max_steering_rate_radps
        j_b = 0.72 * p.max_jerk_mps3
        j_fd_b = 0.88 * p.max_jerk_mps3
        j_norm = np.sqrt(np.sum(ev.jerk_vec**2, axis=-1) + 1e-8)

        g[:, 0] = -ev.speed
        g[:, 1] = ev.speed - p.max_speed_mps
        g[:, 2] = a_min_b - ev.accel_lon
        g[:, 3] = ev.accel_lon - a_max_b
        g[:, 4] = -ev.steering - d_b
        g[:, 5] = ev.steering - d_b
        g[:, 6] = -ev.accel_lat - ay_b
        g[:, 7] = ev.accel_lat - ay_b
        g[:, 8] = -ev.steering_rate - sr_b
        g[:, 9] = ev.steering_rate - sr_b
        g[:, 10] = j_norm - j_b
        if N >= 2:
            dt = np.maximum(np.diff(ev.rel_times), 1e-6)
            fd_j = np.diff(ev.accel_lon) / dt
            g[:-1, 11] = fd_j - j_fd_b
            g[:-1, 12] = -fd_j - j_fd_b
        g[-1, 11] = -1.0
        g[-1, 12] = -1.0
        return g, j_norm

    def _eval_edge_alm_kinematic(
        self,
        eid: str,
        ev: PathTimeEvaluation,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact Augmented Lagrangian kinematic + discrete-FD-jerk penalty & analytical gradients."""
        N = ev.rel_times.shape[0]
        zero_1d = np.zeros(N, dtype=np.float64)
        zero_2d = np.zeros((N, 2), dtype=np.float64)
        if self.alm_rho <= 0.0:
            return 0.0, {
                "v": zero_1d, "a": zero_1d, "delta": zero_1d,
                "ay": zero_1d, "sr": zero_1d, "jvec": zero_2d,
            }

        rho = self.alm_rho
        lam = self.alm_kin_lambda[eid]
        qw = self.edge_quad_w[eid]
        g, j_norm = self._kinematic_constraint_matrix(ev)

        shifted = g + lam / rho
        pos = np.maximum(0.0, shifted)
        if not np.any(pos > 0.0):
            return 0.0, {
                "v": zero_1d, "a": zero_1d, "delta": zero_1d,
                "ay": zero_1d, "sr": zero_1d, "jvec": zero_2d,
            }

        cost = float(0.5 * rho * np.sum(qw[:, None] * (pos[:, :11] * pos[:, :11])))
        # dL/dg = qw * rho * max(0, g + lam / rho) for knotwise cols 0..10
        dg = (rho * qw)[:, None] * pos[:, :11]
        g_v = -dg[:, 0] + dg[:, 1]
        g_a = -dg[:, 2] + dg[:, 3]
        g_delta = -dg[:, 4] + dg[:, 5]
        g_ay = -dg[:, 6] + dg[:, 7]
        g_sr = -dg[:, 8] + dg[:, 9]
        g_jvec = (dg[:, 10] / j_norm)[:, None] * ev.jerk_vec

        # Discrete longitudinal FD jerk cols 11..12 weighted by interval dt_k.
        if N >= 2:
            dt = np.maximum(np.diff(ev.rel_times), 1e-6)
            p11 = pos[:-1, 11]
            p12 = pos[:-1, 12]
            if np.any(p11 > 0.0) or np.any(p12 > 0.0):
                cost += float(0.5 * rho * np.sum(dt * (p11 * p11 + p12 * p12)))
                da_pair = rho * (p11 - p12)
                g_a[1:] += da_pair
                g_a[:-1] -= da_pair

        return cost, {
            "v": g_v, "a": g_a, "delta": g_delta,
            "ay": g_ay, "sr": g_sr, "jvec": g_jvec,
        }

    def update_alm_multipliers(
        self,
        tree_eval: TreeTrajectoryEvaluation,
        *,
        initial_rho: float,
        rho_scale: float,
        max_rho: float,
        has_obstacle_failure: bool = False,
    ) -> float:
        """Perform exact dual ascent on active kinematic violations and return max violation."""
        rho_eff = initial_rho if self.alm_rho <= 0.0 else self.alm_rho
        max_viol = 0.0
        for eid in self.tree_minco.edge_order:
            ev = tree_eval.edge_evals[eid].eval_data
            g, _ = self._kinematic_constraint_matrix(ev)
            edge_max = float(np.max(np.maximum(0.0, g)))
            if edge_max > max_viol:
                max_viol = edge_max
            lam = self.alm_kin_lambda[eid]
            self.alm_kin_lambda[eid] = np.clip(lam + rho_eff * g, 0.0, 1e6)

        if self.alm_rho <= 0.0:
            self.alm_rho = float(initial_rho)
        else:
            self.alm_rho = min(float(max_rho), float(self.alm_rho * rho_scale))
        if has_obstacle_failure:
            self.alm_obs_scale = min(4.0, self.alm_obs_scale * 2.0)
        return max_viol

    @property
    def num_variables(self) -> int:
        return self.tree_minco.num_variables

    def variable_scales(self) -> np.ndarray:
        return self.tree_minco.variable_scales()

    def _eval_edge_shared_terms(
        self,
        eid: str,
        ev: PathTimeEvaluation,
        *,
        is_leaf: bool,
    ) -> tuple[float, float, dict[str, np.ndarray | float], dict[str, np.ndarray | float]]:
        """Evaluate non-risk and risk base costs & gradients for ONE edge (evaluated once!).

        Returns ``(non_risk_cost, base_risk_cost, non_risk_grads, base_risk_grads)``.
        """
        w = self.weights
        p = self.params
        qw = self.edge_quad_w[eid]
        N = ev.rel_times.shape[0]
        sigma = ev.sigma
        sigma3 = sigma**3
        t_hat = ev.p_s / sigma[:, None]

        # Non-risk channel gradients (ref, progress, smoothness, comfort, terminal, monotonicity)
        nr_pos = np.zeros((N, 2), dtype=np.float64)
        nr_ps = np.zeros((N, 2), dtype=np.float64)
        nr_sdot = np.zeros(N, dtype=np.float64)
        nr_v = np.zeros(N, dtype=np.float64)
        nr_a = np.zeros(N, dtype=np.float64)
        nr_ay = np.zeros(N, dtype=np.float64)
        nr_jvec = np.zeros((N, 2), dtype=np.float64)
        nr_sr = np.zeros(N, dtype=np.float64)

        # Risk channel gradients (static obstacles, lane boundaries, kinematic bounds)
        rk_pos = np.zeros((N, 2), dtype=np.float64)
        rk_ps = np.zeros((N, 2), dtype=np.float64)
        rk_v = np.zeros(N, dtype=np.float64)
        rk_a = np.zeros(N, dtype=np.float64)
        rk_ay = np.zeros(N, dtype=np.float64)
        rk_jvec = np.zeros((N, 2), dtype=np.float64)
        rk_delta = np.zeros(N, dtype=np.float64)
        rk_sr = np.zeros(N, dtype=np.float64)

        # --- Non-risk terms ---
        c_ref = 0.0
        if w.ref > 0.0 and self.route_polyline.shape[0] >= 2:
            proj, _, _, _ = _polyline_projection_and_signed_lat(ev.positions, self.route_polyline)
            diff = ev.positions - proj
            c_ref = float(w.ref * np.sum(qw * np.sum(diff * diff, axis=-1)))
            nr_pos += (2.0 * w.ref * qw)[:, None] * diff

        v_err = ev.speed - self.target_speed_mps
        c_prog = float(w.progress * np.sum(qw * (v_err**2)))
        nr_v += 2.0 * w.progress * qw * v_err

        spec_scale = self.tree_minco.edge_specs[eid].path_scale_m
        geom_inv_scale = 1.0 / max(spec_scale**2, 1.0)
        c_geom = float(w.geom_smooth * geom_inv_scale * ev.geom_jerk_energy)
        c_tsm = float(w.time_smooth * ev.time_jerk_energy)

        c_acc = float(w.comfort_accel * np.sum(qw * (ev.accel_lon**2)))
        nr_a += 2.0 * w.comfort_accel * qw * ev.accel_lon
        c_lat = float(w.comfort_lat_accel * np.sum(qw * (ev.accel_lat**2)))
        nr_ay += 2.0 * w.comfort_lat_accel * qw * ev.accel_lat
        c_jk = float(w.comfort_jerk * np.sum(qw * np.sum(ev.jerk_vec**2, axis=-1)))
        nr_jvec += (2.0 * w.comfort_jerk * qw)[:, None] * ev.jerk_vec
        c_sr = float(w.comfort_steer_rate * np.sum(qw * (ev.steering_rate**2)))
        nr_sr += 2.0 * w.comfort_steer_rate * qw * ev.steering_rate

        c_term = 0.0
        if is_leaf and w.terminal > 0.0 and self.route_polyline.shape[0] >= 2:
            proj_e, tan_e, _, _ = _polyline_projection_and_signed_lat(
                ev.positions[-1:], self.route_polyline
            )
            dp_e = ev.positions[-1] - proj_e[0]
            c_term += float(w.terminal * np.dot(dp_e, dp_e))
            nr_pos[-1] += 2.0 * w.terminal * dp_e
            t_hat_e = ev.p_s[-1] / ev.sigma[-1]
            c_term += float(w.terminal * (1.0 - float(np.dot(t_hat_e, tan_e[0]))))
            sig_e = float(ev.sigma[-1])
            r_dot_ps = float(np.dot(tan_e[0], ev.p_s[-1]))
            nr_ps[-1] += -w.terminal * (tan_e[0] / sig_e - (r_dot_ps / (sig_e**3)) * ev.p_s[-1])

        p_mono, dp_mono = _smooth_hinge_and_grad(-ev.s_dot)
        min_tan = 0.25 * spec_scale
        p_tan, dp_tan = _smooth_hinge_and_grad(min_tan - ev.sigma)
        c_mono = float(w.monotonicity * np.sum(qw * (p_mono + p_tan)))
        nr_sdot += -w.monotonicity * qw * dp_mono
        if np.any(dp_tan > 0.0):
            nr_ps += (-w.monotonicity * qw * dp_tan / ev.sigma)[:, None] * ev.p_s

        non_risk_cost = c_ref + c_prog + c_geom + c_tsm + c_acc + c_lat + c_jk + c_sr + c_term + c_mono

        # --- Base risk terms (static obstacles, lane boundary, kinematic bounds) ---
        r_static = 0.0
        if w.obstacle > 0.0 and self.static_circles:
            for d_off in self.ego_circle_offsets:
                c_ego = ev.positions + d_off * t_hat
                g_ce = np.zeros((N, 2), dtype=np.float64)
                for sc in self.static_circles:
                    obs_c = np.array([sc.x, sc.y], dtype=np.float64)
                    diff = c_ego - obs_c[None, :]
                    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-10)
                    safe_r = self.ego_circle_radius + sc.radius + self.obstacle_clearance_m
                    pen, dpen = _smooth_hinge_and_grad(safe_r - dist)
                    if np.any(pen > 0.0):
                        r_static += float(w.obstacle * np.sum(qw * pen))
                        g_ce += (-(w.obstacle * qw * dpen) / dist)[:, None] * diff
                if np.any(g_ce != 0.0):
                    rk_pos += g_ce
                    g_dot_ps = np.sum(g_ce * ev.p_s, axis=-1)
                    rk_ps += d_off * (g_ce / sigma[:, None] - (g_dot_ps / sigma3)[:, None] * ev.p_s)

        r_lane = 0.0
        if w.lane > 0.0 and self.corridor is not None:
            half_w = 0.5 * p.width_m + self.lane_clearance_m
            max_left = self.corridor.half_width_left_m - half_w
            max_right = self.corridor.half_width_right_m - half_w
            for d_off in self.ego_circle_offsets:
                pts_chk = ev.positions + d_off * t_hat
                _, _, nrm, signed_lat = _polyline_projection_and_signed_lat(
                    pts_chk, self.corridor.centerline
                )
                p_l, dp_l = _smooth_hinge_and_grad(signed_lat - max_left)
                p_r, dp_r = _smooth_hinge_and_grad(-signed_lat - max_right)
                if np.any(p_l > 0.0) or np.any(p_r > 0.0):
                    r_lane += float(w.lane * np.sum(qw * (p_l + p_r)))
                    g_pt = (w.lane * qw * (dp_l - dp_r))[:, None] * nrm
                    rk_pos += g_pt
                    g_dot_ps = np.sum(g_pt * ev.p_s, axis=-1)
                    rk_ps += d_off * (g_pt / sigma[:, None] - (g_dot_ps / sigma3)[:, None] * ev.p_s)

        r_kin = 0.0
        if w.kinematic_bounds > 0.0:
            p_vl, dp_vl = _smooth_hinge_and_grad(-ev.speed)
            p_vu, dp_vu = _smooth_hinge_and_grad(ev.speed - p.max_speed_mps)
            r_kin += float(w.kinematic_bounds * np.sum(qw * (p_vl + p_vu)))
            rk_v += w.kinematic_bounds * qw * (-dp_vl + dp_vu)

            a_min_b = 0.90 * p.min_acceleration_mps2
            a_max_b = 0.90 * p.max_acceleration_mps2
            p_al, dp_al = _smooth_hinge_and_grad(a_min_b - ev.accel_lon)
            p_au, dp_au = _smooth_hinge_and_grad(ev.accel_lon - a_max_b)
            r_kin += float(w.kinematic_bounds * np.sum(qw * (p_al + p_au)))
            rk_a += w.kinematic_bounds * qw * (-dp_al + dp_au)

            d_b = 0.92 * p.max_steering_rad
            p_dl, dp_dl = _smooth_hinge_and_grad(-ev.steering - d_b)
            p_du, dp_du = _smooth_hinge_and_grad(ev.steering - d_b)
            r_kin += float(w.kinematic_bounds * np.sum(qw * (p_dl + p_du)))
            rk_delta += w.kinematic_bounds * qw * (-dp_dl + dp_du)

            ay_b = 0.92 * p.max_lateral_acceleration_mps2
            p_yl, dp_yl = _smooth_hinge_and_grad(-ev.accel_lat - ay_b)
            p_yu, dp_yu = _smooth_hinge_and_grad(ev.accel_lat - ay_b)
            r_kin += float(w.kinematic_bounds * np.sum(qw * (p_yl + p_yu)))
            rk_ay += w.kinematic_bounds * qw * (-dp_yl + dp_yu)

            sr_b = 0.78 * p.max_steering_rate_radps
            p_sl, dp_sl = _smooth_hinge_and_grad(-ev.steering_rate - sr_b)
            p_su, dp_su = _smooth_hinge_and_grad(ev.steering_rate - sr_b)
            r_kin += float(w.kinematic_bounds * np.sum(qw * (p_sl + p_su)))
            rk_sr += w.kinematic_bounds * qw * (-dp_sl + dp_su)

            j_norm = np.sqrt(np.sum(ev.jerk_vec**2, axis=-1) + 1e-8)
            j_b = 0.75 * p.max_jerk_mps3
            p_jk, dp_jk = _smooth_hinge_and_grad(j_norm - j_b)
            if np.any(p_jk > 0.0):
                r_kin += float(w.kinematic_bounds * np.sum(qw * p_jk))
                rk_jvec += (w.kinematic_bounds * qw * dp_jk / j_norm)[:, None] * ev.jerk_vec

        base_risk_cost = r_static + r_lane + r_kin

        nr_grads = {
            "pos": nr_pos,
            "ps": nr_ps,
            "sdot": nr_sdot,
            "v": nr_v,
            "a": nr_a,
            "ay": nr_ay,
            "jvec": nr_jvec,
            "sr": nr_sr,
            "geom": w.geom_smooth * geom_inv_scale,
            "tsm": w.time_smooth,
        }
        rk_grads = {
            "pos": rk_pos,
            "ps": rk_ps,
            "v": rk_v,
            "a": rk_a,
            "ay": rk_ay,
            "jvec": rk_jvec,
            "delta": rk_delta,
            "sr": rk_sr,
        }
        return non_risk_cost, base_risk_cost, nr_grads, rk_grads

    def _eval_edge_dynamic_risk_packed(
        self,
        eid: str,
        ev: PathTimeEvaluation,
        packed: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Vectorized multi-circle dynamic obstacle risk cost & ``(g_pos, g_ps)``."""
        w_obs = self.weights.obstacle * self.alm_obs_scale
        N = ev.rel_times.shape[0]
        g_pos = np.zeros((N, 2), dtype=np.float64)
        g_ps = np.zeros((N, 2), dtype=np.float64)
        if w_obs <= 0.0 or packed is None:
            return 0.0, g_pos, g_ps

        obs_c, obs_r, obs_v = packed  # [M, N, 2], [M, N], [M, N]
        qw = self.edge_quad_w[eid]    # [N]
        sigma = ev.sigma
        sigma3 = sigma**3
        t_hat = ev.p_s / sigma[:, None]

        # Ego circles: [C, N, 2]
        c_ego = ev.positions[None, :, :] + self.ego_circle_offsets[:, None, None] * t_hat[None, :, :]
        # Broadcast diff: [C, M, N, 2]
        diff = c_ego[:, None, :, :] - obs_c[None, :, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-10)  # [C, M, N]
        safe_r = self.ego_circle_radius + obs_r[None, :, :] + self.dynamic_obstacle_clearance_m
        viol = np.where(obs_v[None, :, :], safe_r - dist, 0.0)
        pen, dpen = _smooth_hinge_and_grad(viol)
        if not np.any(pen > 0.0):
            return 0.0, g_pos, g_ps

        cost = float(w_obs * np.sum(pen * qw[None, None, :]))
        # scale: [C, M, N]
        scale = -(w_obs * dpen * qw[None, None, :]) / dist
        g_ce = np.sum(scale[:, :, :, None] * diff, axis=1)  # [C, N, 2]

        g_pos = np.sum(g_ce, axis=0)  # [N, 2]
        # Pull back tangent lever arm across all ego circles simultaneously.
        weighted_g = np.sum(self.ego_circle_offsets[:, None, None] * g_ce, axis=0)  # [N, 2]
        wg_dot_ps = np.sum(weighted_g * ev.p_s, axis=-1)
        g_ps = weighted_g / sigma[:, None] - (wg_dot_ps / sigma3)[:, None] * ev.p_s
        return cost, g_pos, g_ps

    def evaluate_with_probabilities(
        self,
        Z: np.ndarray,
        scenario_probs: np.ndarray | None = None,
        *,
        residual_mass_override: float | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, TreeCostBreakdown, TreeTrajectoryEvaluation]:
        """Evaluate total tree objective, exact ``dJ/dZ``, AND exact ``dJ/d(scenario_probs)``."""
        z_tree = np.asarray(Z, dtype=np.float64).reshape(self.num_variables)

        probs = (
            np.asarray(scenario_probs, dtype=np.float64).reshape(len(self.bindings))
            if scenario_probs is not None
            else self.default_probs
        )
        res_mass = (
            float(residual_mass_override)
            if residual_mass_override is not None
            else self.residual_mass
        )

        tree_eval = self.tree_minco.evaluate(z_tree)
        rc = self.risk_cfg
        S = len(self.bindings)
        leaf_set = set(self.tree_minco.leaf_edge_ids)

        # 1) Evaluate shared base costs ONCE per edge.
        edge_nr_cost: dict[str, float] = {}
        edge_rk_cost: dict[str, float] = {}
        edge_nr_grads: dict[str, dict] = {}
        edge_rk_grads: dict[str, dict] = {}
        edge_probs: dict[str, float] = {}

        for eid in self.tree_minco.edge_order:
            ev = tree_eval.edge_evals[eid].eval_data
            nr_c, rk_c, nr_g, rk_g = self._eval_edge_shared_terms(
                eid, ev, is_leaf=(eid in leaf_set)
            )
            edge_nr_cost[eid] = nr_c
            edge_rk_cost[eid] = rk_c
            edge_nr_grads[eid] = nr_g
            edge_rk_grads[eid] = rk_g
            edge_probs[eid] = float(sum(probs[s_idx] for s_idx in self.edge_to_scenarios[eid]))

        # 2) Evaluate scenario-specific dynamic obstacle risks per (edge, scenario).
        scen_dyn_risk: dict[tuple[str, int], float] = {}
        scen_dyn_grads: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        scenario_total_costs = np.zeros(S, dtype=np.float64)
        scenario_risk_losses = np.zeros(S, dtype=np.float64)

        for s_idx, b in enumerate(self.bindings):
            s_tot = 0.0
            s_risk = 0.0
            for eid in b.edge_path:
                ev = tree_eval.edge_evals[eid].eval_data
                d_cost, d_gpos, d_gps = self._eval_edge_dynamic_risk_packed(
                    eid, ev, self.edge_scen_dyn_packed[(eid, s_idx)]
                )
                scen_dyn_risk[(eid, s_idx)] = d_cost
                scen_dyn_grads[(eid, s_idx)] = (d_gpos, d_gps)
                s_tot += edge_nr_cost[eid] + edge_rk_cost[eid] + d_cost
                s_risk += edge_rk_cost[eid] + d_cost
            scenario_total_costs[s_idx] = s_tot
            scenario_risk_losses[s_idx] = s_risk

        # 3) Expected cost via non-duplicate edge probability accounting + dynamic risk sum.
        expected_cost = sum(
            edge_probs[eid] * (edge_nr_cost[eid] + edge_rk_cost[eid])
            for eid in self.tree_minco.edge_order
        ) + sum(
            float(probs[s_idx]) * scen_dyn_risk[(eid, s_idx)]
            for s_idx, b in enumerate(self.bindings)
            for eid in b.edge_path
        )

        # 4) Explicit conservative residual probability mass risk on root shared prefix.
        root_eid = self.tree_minco.root_edge_id
        root_ev = tree_eval.edge_evals[root_eid].eval_data
        root_qw = self.edge_quad_w[root_eid]
        # Conservative speed-squared risk on shared prefix when unmodeled residual mass > 0.
        r_res_unit = float(rc.residual_speed_risk_weight * np.sum(root_qw * (root_ev.speed**2)))
        g_r_res_unit_v = 2.0 * rc.residual_speed_risk_weight * root_qw * root_ev.speed
        residual_risk_direct = res_mass * r_res_unit

        # 5) Exact inner-minimized smooth CVaR_alpha(R) via Envelope Theorem (zero eta lag!).
        lam_r = rc.lambda_risk
        if res_mass > 0.0:
            cvar_risks = np.append(scenario_risk_losses, r_res_unit)
            cvar_probs = np.append(probs, res_mass)
        else:
            cvar_risks = scenario_risk_losses
            cvar_probs = probs

        cvar_val, eta_cvar, d_cvar_dR_all, d_cvar_dP_all = _solve_smooth_cvar(
            cvar_risks, cvar_probs, rc.cvar_alpha, rc.cvar_smooth_beta
        )
        dJ_dR_s = lam_r * d_cvar_dR_all[:S]
        dJ_dR_res = res_mass + (lam_r * float(d_cvar_dR_all[S]) if res_mass > 0.0 else 0.0)

        # Exact derivative w.r.t. scenario probabilities p_s (§7.6 item #7 & Envelope Theorem):
        grad_probs = scenario_total_costs + lam_r * d_cvar_dP_all[:S]

        # Unweighted per-scenario feasibility barrier (§8.6: low-probability critical branches still
        # enforce obstacle clearance, lane boundaries, and kinematic bounds).
        w_feas = rc.scenario_feasibility_barrier_weight
        feas_barrier = w_feas * float(np.sum(scenario_risk_losses))

        # Optional outer-loop Augmented Lagrangian kinematic polishing cost (unweighted across edges).
        alm_total = 0.0
        edge_alm_grads: dict[str, dict[str, np.ndarray]] = {}
        if self.alm_rho > 0.0:
            for eid in self.tree_minco.edge_order:
                a_cost, a_grads = self._eval_edge_alm_kinematic(
                    eid, tree_eval.edge_evals[eid].eval_data
                )
                alm_total += a_cost
                edge_alm_grads[eid] = a_grads

        total = float(
            expected_cost + lam_r * cvar_val + residual_risk_direct + feas_barrier + alm_total
        )

        # 6) Assemble per-edge PathTimeSensitivity combining expected + CVaR + feasibility + ALM + residual weights!
        edge_sens: dict[str, PathTimeSensitivity] = {}
        for eid in self.tree_minco.edge_order:
            N = tree_eval.edge_evals[eid].eval_data.rel_times.shape[0]
            p_e = edge_probs[eid]
            scens_on_e = self.edge_to_scenarios[eid]
            cvar_risk_w_e = float(sum(dJ_dR_s[s_idx] for s_idx in scens_on_e))
            feas_w_e = w_feas * float(len(scens_on_e))
            total_rk_w = p_e + cvar_risk_w_e + feas_w_e

            nr = edge_nr_grads[eid]
            rk = edge_rk_grads[eid]

            g_pos = p_e * nr["pos"] + total_rk_w * rk["pos"]
            g_ps = p_e * nr["ps"] + total_rk_w * rk["ps"]
            g_sdot = p_e * nr["sdot"]
            g_v = p_e * nr["v"] + total_rk_w * rk["v"]
            g_a = p_e * nr["a"] + total_rk_w * rk["a"]
            g_ay = p_e * nr["ay"] + total_rk_w * rk["ay"]
            g_jvec = p_e * nr["jvec"] + total_rk_w * rk["jvec"]
            g_delta = total_rk_w * rk["delta"]
            g_sr = p_e * nr["sr"] + total_rk_w * rk["sr"]

            if self.alm_rho > 0.0:
                ag = edge_alm_grads[eid]
                g_v = g_v + ag["v"]
                g_a = g_a + ag["a"]
                g_delta = g_delta + ag["delta"]
                g_ay = g_ay + ag["ay"]
                g_sr = g_sr + ag["sr"]
                g_jvec = g_jvec + ag["jvec"]

            # Add scenario-specific dynamic obstacle gradients weighted by (p_s + dJ_dR_s[s] + w_feas).
            for s_idx in scens_on_e:
                w_dyn = float(probs[s_idx]) + float(dJ_dR_s[s_idx]) + w_feas
                d_gpos, d_gps = scen_dyn_grads[(eid, s_idx)]
                g_pos = g_pos + w_dyn * d_gpos
                g_ps = g_ps + w_dyn * d_gps

            if eid == root_eid and dJ_dR_res > 0.0:
                g_v = g_v + dJ_dR_res * g_r_res_unit_v

            edge_sens[eid] = PathTimeSensitivity(
                grad_positions=g_pos,
                grad_p_s=g_ps,
                grad_s_dot=g_sdot,
                grad_speed=g_v,
                grad_steering=g_delta,
                grad_accel_lon=g_a,
                grad_accel_lat=g_ay,
                grad_jerk_vec=g_jvec,
                grad_steering_rate=g_sr,
                grad_geom_jerk_energy=p_e * float(nr["geom"]),
                grad_time_jerk_energy=p_e * float(nr["tsm"]),
            )

        grad_Z = self.tree_minco.pullback(tree_eval, edge_sens)

        breakdown = TreeCostBreakdown(
            total=total,
            expected_cost=float(expected_cost),
            cvar_risk=float(cvar_val),
            residual_risk=float(residual_risk_direct),
            cvar_eta=eta_cvar,
            retained_probability_mass=float(np.sum(probs)),
            residual_probability_mass=float(res_mass),
            edge_probabilities=dict(edge_probs),
            edge_base_costs={eid: edge_nr_cost[eid] + edge_rk_cost[eid] for eid in self.tree_minco.edge_order},
            scenario_total_costs={
                b.scenario_id: float(scenario_total_costs[i]) for i, b in enumerate(self.bindings)
            },
            scenario_risk_losses={
                b.scenario_id: float(scenario_risk_losses[i]) for i, b in enumerate(self.bindings)
            },
            scenario_probabilities={
                b.scenario_id: float(probs[i]) for i, b in enumerate(self.bindings)
            },
        )
        return total, grad_Z, grad_probs, breakdown, tree_eval

    def __call__(self, Z: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad_Z, _, _, _ = self.evaluate_with_probabilities(Z)
        return val, grad_Z


def _sample_blended_route_points(
    start_pos: np.ndarray,
    start_heading: float,
    route_polyline: np.ndarray,
    seg_dist_m: float,
    num_pieces: int,
    *,
    merge_length_m: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample smooth curvature-bounded waypoints blending from ``start_pos`` onto ``route_polyline``.

    Prevents violent S-swerves when ego starts laterally offset from the target lane
    over a short shared-prefix edge (e.g., 1.5-4.0 m).
    """
    dist = max(float(seg_dist_m), 0.6)
    ux0, uy0 = math.cos(start_heading), math.sin(start_heading)
    u0 = np.array([ux0, uy0], dtype=np.float64)
    if route_polyline.ndim != 2 or route_polyline.shape[0] < 2:
        fracs = np.linspace(0.0, 1.0, num_pieces + 1)[1:]
        pts = start_pos[None, :] + (fracs * dist)[:, None] * u0[None, :]
        return pts[:-1], pts[-1], dist * u0

    poly = np.asarray(route_polyline, dtype=np.float64)
    seg_v = np.diff(poly, axis=0)
    seg_len = np.linalg.norm(seg_v, axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))
    total_poly_s = float(cum_s[-1])

    seg_len_sq = np.maximum(seg_len**2, 1e-12)
    diff = start_pos[None, :] - poly[:-1]
    t = np.clip(np.sum(diff * seg_v, axis=1) / seg_len_sq, 0.0, 1.0)
    proj = poly[:-1] + t[:, None] * seg_v
    best_i = int(np.argmin(np.linalg.norm(start_pos[None, :] - proj, axis=1)))
    s0 = float(cum_s[best_i] + t[best_i] * seg_len[best_i])
    lat_offset_vec = start_pos - proj[best_i]
    lat_mag = float(np.linalg.norm(lat_offset_vec))
    L_merge = max(float(merge_length_m), 6.0 * lat_mag)

    def _interp_at_s(s_query: float) -> tuple[np.ndarray, np.ndarray]:
        if s_query <= total_poly_s:
            idx = int(np.searchsorted(cum_s[1:], s_query, side="right"))
            idx = min(max(idx, 0), poly.shape[0] - 2)
            L_i = max(float(seg_len[idx]), 1e-9)
            alpha = (s_query - float(cum_s[idx])) / L_i
            return poly[idx] + alpha * seg_v[idx], seg_v[idx] / L_i
        L_last = max(float(seg_len[-1]), 1e-9)
        tan = seg_v[-1] / L_last
        return poly[-1] + (s_query - total_poly_s) * tan, tan

    pts_list: list[np.ndarray] = []
    tan_end = u0.copy()
    for k in range(1, num_pieces + 1):
        ds = (k / num_pieces) * dist
        pt_r, tan_r = _interp_at_s(s0 + ds)
        w = math.exp(-ds / L_merge)
        pt = pt_r + w * lat_offset_vec
        pts_list.append(pt)
        if k == num_pieces:
            # Blend tangent consistently with exponential lateral decay & initial heading.
            raw_tan = tan_r - (w / L_merge) * lat_offset_vec
            raw_norm = float(np.linalg.norm(raw_tan))
            if raw_norm > 1e-6:
                raw_tan = raw_tan / raw_norm
            # Also blend heading smoothly over first ~6m if initial heading differs from route tangent.
            wh = math.exp(-ds / 6.0)
            blended = (1.0 - wh) * raw_tan + wh * u0
            bn = float(np.linalg.norm(blended))
            tan_end = (blended / bn) if bn > 1e-6 else u0

    pts_arr = np.vstack(pts_list)
    return pts_arr[:-1], pts_arr[-1], dist * tan_end


class TreeMINCOPlanner:
    """Risk-sensitive Tree-MINCO contingency planner with per-scenario independent SafetyVerifier."""

    def __init__(
        self,
        vehicle_params: PassengerCarParams,
        config: TreeMINCOPlannerConfig | None = None,
    ) -> None:
        self.params = vehicle_params
        self.config = config or TreeMINCOPlannerConfig()
        self.bicycle = ExtendedKinematicBicycle(vehicle_params)
        self.verifier = SafetyVerifier(vehicle_params, self.config.verifier)

    def build_initial_guess(
        self,
        tree_minco: TreeMINCO,
        observation: ObservationFrame,
        target_speed_mps: float,
    ) -> np.ndarray:
        """Build physically reachable route-aligned initial guess across all tree edges."""
        Z = np.zeros(tree_minco.num_variables, dtype=np.float64)
        ego = observation.ego
        end_pos_by_edge: dict[str, np.ndarray] = {}
        end_hdg_by_edge: dict[str, float] = {}
        end_spd_by_edge: dict[str, float] = {}
        max_acc_guess = 0.50 * self.params.max_acceleration_mps2
        max_dec_guess = 0.50 * self.params.max_deceleration_mps2

        for eid in tree_minco.edge_order:
            spec = tree_minco.edge_specs[eid]
            lay = tree_minco.layouts[eid]
            if spec.parent_edge_id is None:
                start_pos = ego.position
                start_hdg = ego.heading
                start_spd = ego.speed
            else:
                start_pos = end_pos_by_edge[spec.parent_edge_id]
                start_hdg = end_hdg_by_edge[spec.parent_edge_id]
                start_spd = end_spd_by_edge[spec.parent_edge_id]

            dur = spec.duration_s
            # Reachable speed at end of this edge respecting acceleration/deceleration bounds.
            if target_speed_mps >= start_spd:
                v_end_guess = min(target_speed_mps, start_spd + max_acc_guess * dur)
            else:
                v_end_guess = max(target_speed_mps, start_spd - max_dec_guess * dur, 0.0)
            seg_dist = max(0.5 * (start_spd + v_end_guess) * dur, 0.8)

            q, p_end, ps_end = _sample_blended_route_points(
                start_pos, start_hdg, observation.route_polyline, seg_dist, spec.num_path_pieces
            )
            ps_norm = max(float(np.linalg.norm(ps_end)), 1.0)
            s_dot_end = max(0.05, v_end_guess / ps_norm)
            # Carry smooth acceleration across internal branch nodes to avoid zero-accel dips & mid-edge spikes.
            s_ddot_end = (
                float((v_end_guess - start_spd) / max(dur, 1e-3)) / ps_norm
                if (lay.is_internal and abs(target_speed_mps - v_end_guess) > 0.5)
                else 0.0
            )
            blk = tree_minco.pack_edge_block(
                eid, q, p_end, ps_end, s_dot_end=s_dot_end, kappa_end=0.0, s_ddot_end=s_ddot_end
            )
            Z[tree_minco.edge_slice(eid)] = blk
            end_pos_by_edge[eid] = p_end
            end_hdg_by_edge[eid] = math.atan2(float(ps_end[1]), float(ps_end[0]))
            end_spd_by_edge[eid] = v_end_guess

        return Z

    def map_warm_start_from_previous(
        self,
        tree_minco: TreeMINCO,
        default_guess: np.ndarray,
        previous_report: TreeMINCOPlanReport | None,
    ) -> np.ndarray | None:
        """Transfer matching shared-prefix / topology-matched edge blocks from a previous tree solve."""
        if (
            previous_report is None
            or previous_report.tree_minco is None
            or previous_report.decision_variables is None
        ):
            return None
        prev_tm = previous_report.tree_minco
        prev_Z = previous_report.decision_variables
        prev_sig_to_eid = {
            sig: eid for eid, sig in previous_report.edge_topology_signatures.items() if sig
        }
        warm = default_guess.copy()
        matched_any = False
        for eid in tree_minco.edge_order:
            lay = tree_minco.layouts[eid]
            sig = tree_minco.edge_specs[eid].topology_signature
            cand_prev_eid = eid if eid in prev_tm.layouts else prev_sig_to_eid.get(sig)
            if cand_prev_eid is not None and prev_tm.layouts[cand_prev_eid].num_vars == lay.num_vars:
                warm[tree_minco.edge_slice(eid)] = prev_Z[prev_tm.edge_slice(cand_prev_eid)]
                matched_any = True
        return warm if matched_any else None

    @staticmethod
    def _measure_branch_continuity(
        tree_minco: TreeMINCO,
        tree_eval: TreeTrajectoryEvaluation,
    ) -> dict[str, float]:
        """Compute maximum physical state jump across all parent->child branch points."""
        max_pos = 0.0
        max_v = 0.0
        max_hdg = 0.0
        max_acc = 0.0
        max_delta = 0.0
        for eid in tree_minco.edge_order:
            parent_id = tree_minco.edge_specs[eid].parent_edge_id
            if parent_id is None:
                continue
            p_st = tree_eval.edge_evals[parent_id].eval_data.to_states_6d()[-1]
            c_st = tree_eval.edge_evals[eid].eval_data.to_states_6d()[0]
            max_pos = max(max_pos, float(np.linalg.norm(p_st[:2] - c_st[:2])))
            max_v = max(max_v, abs(float(p_st[2] - c_st[2])))
            max_hdg = max(max_hdg, abs(float(wrap_angle(float(p_st[3] - c_st[3])))))
            max_acc = max(max_acc, abs(float(p_st[4] - c_st[4])))
            max_delta = max(max_delta, abs(float(p_st[5] - c_st[5])))
        return {
            "position_m": max_pos,
            "speed_mps": max_v,
            "heading_rad": max_hdg,
            "accel_mps2": max_acc,
            "steering_rad": max_delta,
        }

    def plan(
        self,
        observation: ObservationFrame,
        scenario_tree: ScenarioTree,
        *,
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
        target_speed_mps: float | None = None,
        previous_report: TreeMINCOPlanReport | None = None,
    ) -> TreeMINCOPlanReport:
        """Solve multi-scenario Tree-MINCO and independently verify every retained scenario."""
        t0 = time.perf_counter()
        cfg = self.config
        v_target = (
            float(target_speed_mps)
            if target_speed_mps is not None
            else (
                float(observation.target_speed_mps)
                if observation.target_speed_mps is not None
                else max(observation.ego.speed, 4.0)
            )
        )

        built = build_tree_minco_from_scenario_tree(
            observation, scenario_tree, self.params, v_target, cfg
        )
        if built is None:
            return TreeMINCOPlanReport(
                status=PlannerStatus.NO_FEASIBLE_SCENARIO,
                shared_prefix_trajectory=None,
                scenario_trajectories={},
                shared_prefix_rollout_error_m=float("inf"),
                branch_continuity_max_errors={},
                cost_breakdown=None,
                optimization_result=None,
                scenario_safety_reports={},
                optimized_scenario_ids=(),
                verified_scenario_ids=(),
                tree_minco=None,
                decision_variables=None,
                edge_topology_signatures={},
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_reason="NO_FEASIBLE_SCENARIO",
            )

        tree_minco, bindings, residual_mass = built
        static_circles = circles_from_static_obstacles(static_obstacles)

        # Crop long route polylines to a local window around ego for fast projection inside L-BFGS.
        local_route = observation.route_polyline
        if local_route.ndim == 2 and local_route.shape[0] > 30:
            d_route = np.linalg.norm(local_route - observation.ego.position[None, :], axis=1)
            i_near = int(np.argmin(d_route))
            lo = max(0, i_near - 10)
            hi = min(local_route.shape[0], i_near + 35)
            local_route = local_route[lo:hi]
        local_corridor = corridor
        if corridor is not None and corridor.centerline.shape[0] > 30:
            d_cl = np.linalg.norm(corridor.centerline - observation.ego.position[None, :], axis=1)
            i_near = int(np.argmin(d_cl))
            lo = max(0, i_near - 10)
            hi = min(corridor.centerline.shape[0], i_near + 35)
            local_corridor = DrivableCorridor(
                centerline=corridor.centerline[lo:hi],
                half_width_left_m=corridor.half_width_left_m,
                half_width_right_m=corridor.half_width_right_m,
            )

        obj = TreeTrajectoryObjective(
            tree_minco,
            bindings,
            self.params,
            route_polyline=local_route,
            target_speed_mps=v_target,
            ego_id=observation.ego.actor_id,
            weights=cfg.weights,
            risk_config=cfg.risk,
            static_circles=static_circles,
            corridor=local_corridor,
            obstacle_clearance_m=cfg.obstacle_clearance_m,
            dynamic_obstacle_clearance_m=cfg.dynamic_obstacle_clearance_m,
            lane_clearance_m=cfg.lane_clearance_m,
            ego_num_circles=cfg.ego_num_circles,
            sigma_inflation=cfg.sigma_inflation,
            residual_probability_mass=residual_mass,
        )

        default_Z = self.build_initial_guess(tree_minco, observation, v_target)
        warm_Z = self.map_warm_start_from_previous(tree_minco, default_Z, previous_report)

        cpp_bridge = None
        if cfg.use_cpp_accelerator:
            from planners.interactive_car.trajectory.tree_minco_cpp import (
                CppTreeObjectiveBridge,
                cpp_accelerator_available,
            )
            if cpp_accelerator_available():
                cpp_bridge = CppTreeObjectiveBridge(obj)

        var_scales = obj.variable_scales()
        problem = OptimizationProblem(
            initial_variables=default_Z,
            objective_and_gradient=obj,
            variable_scales=var_scales,
            metadata={"num_scenarios": len(bindings), "num_edges": len(tree_minco.edge_order)},
        )
        if cpp_bridge is not None:
            x_start = warm_Z if warm_Z is not None else default_Z
            w_src = "warm_start" if warm_Z is not None else "initial_guess"
            opt_res = cpp_bridge.solve_lbfgs(x_start, var_scales, cfg.lbfgs, warm_start_source=w_src)
        else:
            opt_res = SciPyLBFGSBackend(cfg.lbfgs).solve(problem, warm_start=warm_Z)

        scen_ids = tuple(b.scenario_id for b in bindings)
        edge_sigs = {eid: tree_minco.edge_specs[eid].topology_signature for eid in tree_minco.edge_order}

        if opt_res.status == "OPTIMIZATION_TIMEOUT":
            return TreeMINCOPlanReport(
                status=PlannerStatus.OPTIMIZATION_TIMEOUT,
                shared_prefix_trajectory=None,
                scenario_trajectories={},
                shared_prefix_rollout_error_m=float("inf"),
                branch_continuity_max_errors={},
                cost_breakdown=None,
                optimization_result=opt_res,
                scenario_safety_reports={},
                optimized_scenario_ids=scen_ids,
                verified_scenario_ids=(),
                tree_minco=tree_minco,
                decision_variables=opt_res.variables,
                edge_topology_signatures=edge_sigs,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_reason="OPTIMIZATION_TIMEOUT",
            )

        if opt_res.variables is None or opt_res.status in (
            "INVALID_GRADIENT_OR_OBJECTIVE",
            "INVALID_INITIAL_GUESS",
            "OPTIMIZATION_FAILED",
        ):
            return TreeMINCOPlanReport(
                status=PlannerStatus.OPTIMIZATION_FAILED,
                shared_prefix_trajectory=None,
                scenario_trajectories={},
                shared_prefix_rollout_error_m=float("inf"),
                branch_continuity_max_errors={},
                cost_breakdown=None,
                optimization_result=opt_res,
                scenario_safety_reports={},
                optimized_scenario_ids=scen_ids,
                verified_scenario_ids=(),
                tree_minco=tree_minco,
                decision_variables=None,
                edge_topology_signatures=edge_sigs,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_reason=opt_res.status,
            )

        def _evaluate_and_verify(z_vec: np.ndarray):
            # Forward-only TreeMINCO evaluation (avoids redundant Python backward gradient pass).
            t_ev = tree_minco.evaluate(z_vec)
            cont_errs = self._measure_branch_continuity(tree_minco, t_ev)
            r_ev = t_ev.edge_evals[tree_minco.root_edge_id].eval_data
            sp_traj = r_ev.to_ego_trajectory(coordinate_frame=observation.coordinate_frame)

            dt_p = float(r_ev.rel_times[1] - r_ev.rel_times[0])
            roll_p = self.bicycle.rollout(
                sp_traj.states[0],
                sp_traj.controls,
                dt_p,
                substeps=4,
                clamp_reverse_speed=True,
            )
            p_err = float(
                np.max(np.linalg.norm(roll_p[:, :2] - sp_traj.states[:, :2], axis=-1))
            )

            s_trajs: dict[str, EgoTrajectory] = {}
            s_reps: dict[str, SafetyReport] = {}
            failed: list[str] = []
            has_obs_fail = False
            viol_score = 0.0
            for b in bindings:
                traj_s = tree_minco.assemble_scenario_trajectory(
                    t_ev, b.leaf_edge_id, coordinate_frame=observation.coordinate_frame
                )
                s_trajs[b.scenario_id] = traj_s
                s_rep = self.verifier.verify(
                    traj_s,
                    hypotheses=[b.full_hypothesis],
                    ego_id=observation.ego.actor_id,
                    static_obstacles=static_obstacles,
                    corridor=corridor,
                )
                s_reps[b.scenario_id] = s_rep
                if not s_rep.accepted:
                    failed.append(f"{b.scenario_id}({';'.join(s_rep.failure_reasons[:2])})")
                    viol_score += (
                        s_rep.max_speed_violation
                        + s_rep.max_acceleration_violation
                        + s_rep.max_steering_violation
                        + s_rep.max_steering_rate_violation
                        + 0.25 * s_rep.max_jerk_violation
                        + s_rep.max_lateral_acceleration_violation
                        + max(0.0, cfg.verifier.min_obstacle_clearance_m - s_rep.min_obstacle_clearance_m) * 4.0
                    )
                    if s_rep.min_obstacle_clearance_m < cfg.verifier.min_obstacle_clearance_m:
                        has_obs_fail = True
            return None, t_ev, cont_errs, sp_traj, p_err, s_trajs, s_reps, failed, has_obs_fail, viol_score

        cur_Z = opt_res.variables.copy()
        (
            breakdown,
            tree_eval,
            continuity_errs,
            shared_prefix_traj,
            prefix_rollout_err,
            scenario_trajs,
            safety_reports,
            failed_scenarios,
            has_obs_fail,
            best_viol_score,
        ) = _evaluate_and_verify(cur_Z)
        best_opt_res = opt_res

        # Multi-start escape (C++ only, ~4ms/start): when Start #0 fails SafetyVerifier,
        # try hold-speed and cautious-yield initial profiles before ALM polishing.
        if (failed_scenarios or prefix_rollout_err > cfg.max_rollout_pos_error_m) and cpp_bridge is not None:
            v0 = float(observation.ego.speed)
            alt_speeds = [
                max(0.2, min(v0, v_target)),
                max(0.1, min(0.5 * v0, 0.4 * v_target)),
            ]
            alt_lbfgs = LBFGSConfig(
                max_iterations=min(cfg.lbfgs.max_iterations, 150),
                max_evaluations=min(cfg.lbfgs.max_evaluations, 300),
                max_cor=cfg.lbfgs.max_cor,
                ftol=cfg.lbfgs.ftol,
                gtol=cfg.lbfgs.gtol,
                timeout_ms=min(float(cfg.lbfgs.timeout_ms), 120.0) if cfg.lbfgs.timeout_ms else 120.0,
            )
            for v_alt in alt_speeds:
                if abs(v_alt - v_target) < 0.35:
                    continue
                z_alt = self.build_initial_guess(tree_minco, observation, v_alt)
                alt_res = cpp_bridge.solve_lbfgs(
                    z_alt, var_scales, alt_lbfgs, warm_start_source=f"multi_start_v{v_alt:.1f}"
                )
                if alt_res.variables is None or not np.isfinite(alt_res.variables).all():
                    continue
                alt_pack = _evaluate_and_verify(alt_res.variables)
                a_failed = alt_pack[7]
                a_perr = alt_pack[4]
                a_vscore = alt_pack[9]
                a_accepted = (not a_failed) and (a_perr <= cfg.max_rollout_pos_error_m)
                if a_accepted or a_vscore < best_viol_score:
                    cur_Z = alt_res.variables.copy()
                    best_opt_res = alt_res
                    (
                        breakdown,
                        tree_eval,
                        continuity_errs,
                        shared_prefix_traj,
                        prefix_rollout_err,
                        scenario_trajs,
                        safety_reports,
                        failed_scenarios,
                        has_obs_fail,
                        best_viol_score,
                    ) = alt_pack
                if a_accepted:
                    break

        # Outer-loop Augmented Lagrangian (ALM) polishing ONLY when Round 0 is rejected by SafetyVerifier.
        if (failed_scenarios or prefix_rollout_err > cfg.max_rollout_pos_error_m) and cfg.alm_max_outer_iterations > 0:
            total_budget_ms = (
                cfg.lbfgs.timeout_ms * 1.5 if cfg.lbfgs.timeout_ms is not None else None
            )
            for _outer in range(cfg.alm_max_outer_iterations):
                elapsed_so_far = (time.perf_counter() - t0) * 1000.0
                if total_budget_ms is not None and elapsed_so_far >= total_budget_ms - 80.0:
                    break
                obj.update_alm_multipliers(
                    tree_eval,
                    initial_rho=cfg.alm_initial_rho,
                    rho_scale=cfg.alm_rho_scale,
                    max_rho=cfg.alm_max_rho,
                    has_obstacle_failure=has_obs_fail,
                )
                rem_ms = (
                    max(80.0, total_budget_ms - (time.perf_counter() - t0) * 1000.0)
                    if total_budget_ms is not None
                    else None
                )
                polish_lbfgs = LBFGSConfig(
                    max_iterations=cfg.alm_polish_max_iterations,
                    max_evaluations=max(cfg.alm_polish_max_iterations * 3, 200),
                    max_cor=cfg.lbfgs.max_cor,
                    ftol=min(cfg.lbfgs.ftol, 1e-9),
                    gtol=cfg.lbfgs.gtol,
                    timeout_ms=rem_ms,
                )
                if cpp_bridge is not None:
                    p_res = cpp_bridge.solve_lbfgs(
                        cur_Z, var_scales, polish_lbfgs, warm_start_source="alm_polish"
                    )
                else:
                    p_res = SciPyLBFGSBackend(polish_lbfgs).solve(problem, warm_start=cur_Z)
                if p_res.variables is None or not np.isfinite(p_res.variables).all():
                    break
                cand_Z = p_res.variables.copy()
                cand_pack = _evaluate_and_verify(cand_Z)
                c_failed = cand_pack[7]
                c_perr = cand_pack[4]
                c_vscore = cand_pack[9]
                cand_accepted = (not c_failed) and (c_perr <= cfg.max_rollout_pos_error_m)
                if cand_accepted or c_vscore < best_viol_score:
                    cur_Z = cand_Z
                    best_opt_res = p_res
                    (
                        breakdown,
                        tree_eval,
                        continuity_errs,
                        shared_prefix_traj,
                        prefix_rollout_err,
                        scenario_trajs,
                        safety_reports,
                        failed_scenarios,
                        has_obs_fail,
                        best_viol_score,
                    ) = cand_pack
                else:
                    # Still advance dual ascent from candidate evaluation for next round.
                    tree_eval = cand_pack[1]
                    has_obs_fail = cand_pack[8]
                if cand_accepted:
                    break

        # Compute full auditable TreeCostBreakdown ONCE on the final selected decision vector.
        _, _, _, breakdown, _ = obj.evaluate_with_probabilities(cur_Z)

        if failed_scenarios:
            status = PlannerStatus.SAFETY_REJECTED
            fb = "scenario_safety_failed: " + " | ".join(failed_scenarios[:3])
        elif prefix_rollout_err > cfg.max_rollout_pos_error_m:
            status = PlannerStatus.SAFETY_REJECTED
            fb = f"shared_prefix_rollout_mismatch:{prefix_rollout_err:.3f}m"
        else:
            status = PlannerStatus.SUCCESS
            fb = None

        return TreeMINCOPlanReport(
            status=status,
            shared_prefix_trajectory=shared_prefix_traj if status == PlannerStatus.SUCCESS else None,
            scenario_trajectories=scenario_trajs,
            shared_prefix_rollout_error_m=prefix_rollout_err,
            branch_continuity_max_errors=continuity_errs,
            cost_breakdown=breakdown,
            optimization_result=best_opt_res,
            scenario_safety_reports=safety_reports,
            optimized_scenario_ids=scen_ids,
            verified_scenario_ids=scen_ids,
            tree_minco=tree_minco,
            decision_variables=cur_Z.copy(),
            edge_topology_signatures=edge_sigs,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            fallback_reason=fb,
        )
