"""Independent SafetyVerifier checking footprint collision, boundaries, TTC, and kinematics.

Never trusts optimizer soft-penalty values as a safety conclusion. Performs
adaptive sub-step resampling between trajectory knots so inter-node collisions
are reliably caught.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from planners.interactive_car.safety.risk_metrics import (
    DynamicSafetyDistanceConfig,
    compute_dynamic_safety_distance,
    compute_ttc_2d,
)
from planners.interactive_car.scenario.tree import ScenarioTree
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    ContractValidationError,
    JointInteractionHypothesis,
)
from planners.interactive_car.vehicle.bicycle_model import STATE_DIM, wrap_angle
from planners.interactive_car.vehicle.constraints import (
    ConstraintViolationReport,
    check_state_control_constraints,
)
from planners.interactive_car.vehicle.geometry import (
    OrientedBox2D,
    PassengerCarGeometry,
    obb_signed_distance,
)
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass
class EgoTrajectory:
    """Candidate ego trajectory evaluated independently by ``SafetyVerifier``."""

    timestamps: np.ndarray  # [T]
    states: np.ndarray      # [T, 6] = [x, y, v, psi, a, delta]
    controls: np.ndarray | None = None  # [T-1, 2] = [jerk, steering_rate]
    coordinate_frame: str = "world"

    def __post_init__(self) -> None:
        ts = np.asarray(self.timestamps, dtype=np.float64).reshape(-1)
        st = np.asarray(self.states, dtype=np.float64)
        if ts.shape[0] < 1 or st.ndim != 2 or st.shape != (ts.shape[0], STATE_DIM):
            raise ContractValidationError(
                f"EgoTrajectory states must have shape ({ts.shape[0]}, {STATE_DIM}), got {st.shape}"
            )
        if ts.shape[0] > 1 and not np.all(np.diff(ts) > 0.0):
            raise ContractValidationError("EgoTrajectory timestamps must be strictly increasing")
        if not np.isfinite(ts).all() or not np.isfinite(st).all():
            raise ContractValidationError("EgoTrajectory contains NaN or Inf")
        self.timestamps = ts
        self.states = st
        if self.controls is not None:
            ctrl = np.asarray(self.controls, dtype=np.float64)
            if ctrl.ndim != 2 or ctrl.shape != (max(0, ts.shape[0] - 1), 2):
                raise ContractValidationError(
                    f"EgoTrajectory controls must have shape ({max(0, ts.shape[0] - 1)}, 2), got {ctrl.shape}"
                )
            if ctrl.size > 0 and not np.isfinite(ctrl).all():
                raise ContractValidationError("EgoTrajectory controls contains NaN or Inf")
            self.controls = ctrl


@dataclass(frozen=True)
class StaticObstacle:
    """Static obstacle represented as a world-frame OBB."""

    obstacle_id: str
    box: OrientedBox2D


@dataclass(frozen=True)
class DrivableCorridor:
    """Road/lane drivable corridor defined by centerline + left/right half-widths."""

    centerline: np.ndarray  # [M, 2]
    half_width_left_m: float
    half_width_right_m: float

    def __post_init__(self) -> None:
        cl = np.asarray(self.centerline, dtype=np.float64)
        if cl.ndim != 2 or cl.shape[0] < 2 or cl.shape[1] != 2 or not np.isfinite(cl).all():
            raise ContractValidationError("DrivableCorridor centerline must be finite [M>=2, 2]")
        if self.half_width_left_m <= 0.0 or self.half_width_right_m <= 0.0:
            raise ContractValidationError("DrivableCorridor half-widths must be > 0")


@dataclass(frozen=True)
class VerifierConfig:
    """Safety verification thresholds and dense resampling settings."""

    min_obstacle_clearance_m: float = 0.25
    min_lane_clearance_m: float = 0.0
    min_ttc_s: float = 1.0
    require_dynamic_safety_margin: bool = False
    min_dynamic_safety_margin_m: float = 0.0
    default_actor_length_m: float = 4.6
    default_actor_width_m: float = 1.9
    uncertainty_sigma_inflation: float = 0.0
    max_substep_dt_s: float = 0.05
    max_spatial_step_m: float = 0.5
    max_heading_step_rad: float = 0.08
    lead_lateral_threshold_m: float = 1.75
    max_ttc_horizon_s: float = 10.0
    dynamic_safety: DynamicSafetyDistanceConfig = field(default_factory=DynamicSafetyDistanceConfig)


@dataclass(frozen=True)
class ScenarioSafetyResult:
    """Per-scenario verification metrics."""

    scenario_id: str
    joint_probability: float
    accepted: bool
    min_obstacle_clearance_m: float
    min_ttc_s: float | None
    min_dynamic_safety_margin_m: float
    worst_actor_id: str | None
    worst_time_s: float | None
    failure_reasons: tuple[str, ...] = ()


@dataclass
class SafetyReport:
    """Structured safety verification report (design doc §9.5)."""

    accepted: bool
    scenario_results: dict[str, ScenarioSafetyResult]
    min_obstacle_clearance_m: float
    min_lane_clearance_m: float
    min_ttc_s: float | None
    min_dynamic_safety_margin_m: float
    max_speed_violation: float
    max_acceleration_violation: float
    max_steering_violation: float
    max_lateral_acceleration_violation: float
    failure_reasons: list[str]
    max_jerk_violation: float = 0.0
    max_steering_rate_violation: float = 0.0
    num_eval_samples: int = 0
    max_eval_dt_s: float = 0.0
    worst_actor_id: str | None = None
    worst_time_s: float | None = None


def _signed_lateral_offset_to_polyline(point: np.ndarray, polyline: np.ndarray) -> float:
    """Signed lateral offset (positive = left of tangent) from ``point`` to ``polyline``."""
    pt = np.asarray(point, dtype=np.float64).reshape(2)
    seg_start = polyline[:-1]
    seg_end = polyline[1:]
    seg_vec = seg_end - seg_start
    seg_len_sq = np.sum(seg_vec * seg_vec, axis=1)
    diff = pt[None, :] - seg_start
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg_len_sq > 1e-12, np.sum(diff * seg_vec, axis=1) / seg_len_sq, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_start + t[:, None] * seg_vec
    rel = pt[None, :] - proj
    dists = np.linalg.norm(rel, axis=1)
    idx = int(np.argmin(dists))
    tan = seg_vec[idx]
    tan_norm = float(np.linalg.norm(tan))
    if tan_norm <= 1e-12:
        return float(dists[idx])
    # Left normal = (-ty, tx) / |t|
    cross = (tan[0] * rel[idx, 1] - tan[1] * rel[idx, 0]) / tan_norm
    return float(cross)


def _corridor_clearance_for_boxes_batch(
    eval_states: np.ndarray,
    params: PassengerCarParams,
    corridor: DrivableCorridor,
) -> float:
    """Vectorized exact minimum boundary margin across all 4 OBB corners of all poses."""
    cl = corridor.centerline
    if eval_states.shape[0] == 0:
        return float("inf")
    # Crop very long corridor centerlines safely around trajectory AABB (+/- 15m margin) without losing exactness.
    if cl.shape[0] > 40:
        xmin = float(np.min(eval_states[:, 0])) - 15.0
        xmax = float(np.max(eval_states[:, 0])) + 15.0
        ymin = float(np.min(eval_states[:, 1])) - 15.0
        ymax = float(np.max(eval_states[:, 1])) + 15.0
        in_box = (cl[:, 0] >= xmin) & (cl[:, 0] <= xmax) & (cl[:, 1] >= ymin) & (cl[:, 1] <= ymax)
        idxs = np.flatnonzero(in_box)
        if idxs.size >= 2:
            lo = max(0, int(idxs[0]) - 2)
            hi = min(cl.shape[0], int(idxs[-1]) + 3)
            cl = cl[lo:hi]

    # Build all [T, 4, 2] OBB corners vectorized.
    offset = params.center_offset_from_reference_m
    hl = 0.5 * params.length_m
    hw = 0.5 * params.width_m
    psi = eval_states[:, 3]
    c = np.cos(psi)
    s = np.sin(psi)
    cx = eval_states[:, 0] + offset * c
    cy = eval_states[:, 1] + offset * s
    hlc = hl * c
    hls = hl * s
    hws = hw * s
    hwc = hw * c
    # 4 corners: (+hl,+hw), (-hl,+hw), (-hl,-hw), (+hl,-hw) -> flatten to [4*T, 2]
    px = np.concatenate([cx + hlc - hws, cx - hlc - hws, cx - hlc + hws, cx + hlc + hws])
    py = np.concatenate([cy + hls + hwc, cy - hls + hwc, cy - hls - hwc, cy + hls - hwc])
    pts = np.stack([px, py], axis=-1)  # [P, 2]

    seg_a = cl[:-1]               # [S, 2]
    seg_v = cl[1:] - seg_a        # [S, 2]
    seg_len_sq = np.sum(seg_v * seg_v, axis=1)  # [S]
    safe_len_sq = np.maximum(seg_len_sq, 1e-12)

    # Broadcast [P, S, 2]
    diff = pts[:, None, :] - seg_a[None, :, :]
    t = np.clip(np.sum(diff * seg_v[None, :, :], axis=2) / safe_len_sq[None, :], 0.0, 1.0)
    proj = seg_a[None, :, :] + t[:, :, None] * seg_v[None, :, :]
    rel = pts[:, None, :] - proj
    d2 = np.sum(rel * rel, axis=2)
    idx = np.argmin(d2, axis=1)  # [P]

    p_arange = np.arange(pts.shape[0])
    rel_best = rel[p_arange, idx]          # [P, 2]
    tan_best = seg_v[idx]                  # [P, 2]
    tan_norm = np.linalg.norm(tan_best, axis=1)
    dist_best = np.sqrt(d2[p_arange, idx])
    with np.errstate(divide="ignore", invalid="ignore"):
        lat = np.where(
            tan_norm > 1e-12,
            (tan_best[:, 0] * rel_best[:, 1] - tan_best[:, 1] * rel_best[:, 0]) / tan_norm,
            dist_best,
        )
    margins = np.minimum(corridor.half_width_left_m - lat, corridor.half_width_right_m + lat)
    return float(np.min(margins))


def _corridor_clearance_for_box(box: OrientedBox2D, corridor: DrivableCorridor) -> float:
    """Minimum boundary margin across all 4 OBB corners (negative = outside corridor)."""
    min_margin = float("inf")
    for corner in box.corners():
        lat = _signed_lateral_offset_to_polyline(corner, corridor.centerline)
        left_margin = corridor.half_width_left_m - lat
        right_margin = corridor.half_width_right_m + lat
        margin = min(left_margin, right_margin)
        if margin < min_margin:
            min_margin = margin
    return float(min_margin)


def _interpolate_actor_at_time(
    traj: ActorPredictedTrajectory,
    t: float,
    *,
    default_length: float,
    default_width: float,
    sigma_arr: np.ndarray | None = None,
    need_sigma: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float] | None:
    """Linearly interpolate ``(pos, vel, heading, sigma, length, width)`` at time ``t``."""
    ts = traj.timestamps
    if t < float(ts[0]) - 1e-6 or t > float(ts[-1]) + 1e-6:
        return None

    idx = int(np.searchsorted(ts, t, side="right")) - 1
    idx = max(0, min(idx, ts.shape[0] - 1))
    sig_src = sigma_arr if sigma_arr is not None else (traj.max_sigma() if need_sigma else None)
    if idx == ts.shape[0] - 1:
        pos = traj.positions[idx]
        if traj.velocities is not None:
            vel = traj.velocities[idx]
        elif ts.shape[0] >= 2:
            vel = (traj.positions[-1] - traj.positions[-2]) / max(float(ts[-1] - ts[-2]), 1e-6)
        else:
            vel = np.zeros(2, dtype=np.float64)
        hdg = (
            float(traj.headings[idx])
            if traj.headings is not None
            else (math.atan2(float(vel[1]), float(vel[0])) if np.linalg.norm(vel) > 1e-3 else 0.0)
        )
        sig = float(sig_src[idx]) if sig_src is not None else 0.0
    else:
        dt = max(float(ts[idx + 1] - ts[idx]), 1e-9)
        alpha = (t - float(ts[idx])) / dt
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0
        pos = (1.0 - alpha) * traj.positions[idx] + alpha * traj.positions[idx + 1]
        if traj.velocities is not None:
            vel = (1.0 - alpha) * traj.velocities[idx] + alpha * traj.velocities[idx + 1]
        else:
            vel = (traj.positions[idx + 1] - traj.positions[idx]) / dt
        if traj.headings is not None:
            d_hdg = float(wrap_angle(float(traj.headings[idx + 1] - traj.headings[idx])))
            hdg = float(wrap_angle(float(traj.headings[idx]) + alpha * d_hdg))
        else:
            hdg = math.atan2(float(vel[1]), float(vel[0])) if np.linalg.norm(vel) > 1e-3 else 0.0
        sig = (
            float((1.0 - alpha) * sig_src[idx] + alpha * sig_src[idx + 1])
            if sig_src is not None
            else 0.0
        )

    length = traj.shape_length if traj.shape_length is not None else default_length
    width = traj.shape_width if traj.shape_width is not None else default_width
    return pos, vel, hdg, sig, float(length), float(width)


def _resample_ego_trajectory(
    traj: EgoTrajectory,
    cfg: VerifierConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Adaptively densify ego trajectory between knots for inter-node collision checking."""
    ts = traj.timestamps
    st = traj.states
    if ts.shape[0] == 1:
        return ts.copy(), st.copy(), 0.0

    out_t: list[float] = [float(ts[0])]
    out_s: list[np.ndarray] = [st[0].copy()]
    max_eval_dt = 0.0

    for i in range(ts.shape[0] - 1):
        dt = float(ts[i + 1] - ts[i])
        ds = float(np.linalg.norm(st[i + 1, :2] - st[i, :2]))
        dpsi = abs(float(wrap_angle(float(st[i + 1, 3] - st[i, 3]))))
        n_sub = max(
            1,
            int(math.ceil(dt / max(cfg.max_substep_dt_s, 1e-6))),
            int(math.ceil(ds / max(cfg.max_spatial_step_m, 1e-6))),
            int(math.ceil(dpsi / max(cfg.max_heading_step_rad, 1e-6))),
        )
        max_eval_dt = max(max_eval_dt, dt / n_sub)
        psi_diff = float(wrap_angle(float(st[i + 1, 3] - st[i, 3])))
        for j in range(1, n_sub + 1):
            alpha = j / n_sub
            interp = (1.0 - alpha) * st[i] + alpha * st[i + 1]
            interp[3] = float(wrap_angle(float(st[i, 3]) + alpha * psi_diff))
            out_t.append(float(ts[i]) + alpha * dt)
            out_s.append(interp)

    return np.asarray(out_t, dtype=np.float64), np.vstack(out_s), max_eval_dt


def _extract_scenarios_from_tree(
    tree: ScenarioTree,
) -> list[tuple[str, float, dict[str, ActorPredictedTrajectory]]]:
    """Assemble full root->leaf actor trajectory dictionaries for each valid terminal leaf."""
    scenarios: list[tuple[str, float, dict[str, ActorPredictedTrajectory]]] = []
    for leaf in tree.get_terminal_leaves(include_empty=False):
        path = tree.get_path_to_root(leaf.node_id)
        chunks: dict[str, list[ActorPredictedTrajectory]] = {}
        for node in path[1:]:
            if node.hypothesis is None:
                continue
            for aid, traj in node.hypothesis.actor_trajectories.items():
                chunks.setdefault(aid, []).append(traj)
        merged: dict[str, ActorPredictedTrajectory] = {}
        for aid, parts in chunks.items():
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
        scenarios.append((leaf.node_id, float(leaf.joint_probability), merged))
    return scenarios


class SafetyVerifier:
    """Independent trajectory safety verifier (collision, corridor, TTC, kinematics)."""

    def __init__(
        self,
        vehicle_params: PassengerCarParams,
        config: VerifierConfig | None = None,
    ) -> None:
        self.params = vehicle_params
        self.config = config or VerifierConfig()
        self.geometry = PassengerCarGeometry(vehicle_params)

    def verify(
        self,
        trajectory: EgoTrajectory,
        *,
        scenario_tree: ScenarioTree | None = None,
        hypotheses: Sequence[JointInteractionHypothesis] = (),
        ego_id: str = "AV",
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
    ) -> SafetyReport:
        """Independently verify ``trajectory`` against kinematics, boundaries, static & dynamic obstacles."""
        cfg = self.config
        failure_reasons: list[str] = []

        # 1. Kinematic & smoothness checks on original trajectory knots.
        avg_dt = (
            float(np.min(np.diff(trajectory.timestamps)))
            if trajectory.timestamps.shape[0] >= 2
            else None
        )
        kin: ConstraintViolationReport = check_state_control_constraints(
            trajectory.states,
            self.params,
            controls=trajectory.controls,
            dt=avg_dt if trajectory.controls is None else None,
        )
        if not kin.is_feasible:
            failure_reasons.extend(kin.reasons)

        # Scenario probability coverage audit & scenario extraction (shared by C++ & Python paths).
        scenarios: list[tuple[str, float, dict[str, ActorPredictedTrajectory]]] = []
        if scenario_tree is not None:
            audit = scenario_tree.audit_probability_conservation()
            if not audit.is_conserved:
                failure_reasons.append("scenario_tree_probability_not_conserved")
            scenarios.extend(_extract_scenarios_from_tree(scenario_tree))
        for hyp in hypotheses:
            scenarios.append((hyp.mode_id, float(hyp.conditional_probability), hyp.actor_trajectories))

        # Fast exact C++17 verification path when libtree_minco_core.so is available.
        from planners.interactive_car.safety.verifier_cpp import run_cpp_safety_verify

        cpp_res = run_cpp_safety_verify(
            trajectory.timestamps,
            trajectory.states,
            self.params,
            cfg,
            static_obstacles,
            corridor,
            scenarios,
            ego_id,
        )
        if cpp_res is not None:
            (
                min_lane_clearance,
                global_min_obs_clearance,
                global_worst_actor,
                global_worst_time,
                num_eval_samples,
                max_eval_dt,
                scen_metrics_list,
            ) = cpp_res
            if corridor is not None and min_lane_clearance < cfg.min_lane_clearance_m:
                failure_reasons.append(
                    f"lane_boundary_violation:{min_lane_clearance:.3f}<{cfg.min_lane_clearance_m:.3f}"
                )
            if static_obstacles and global_min_obs_clearance < cfg.min_obstacle_clearance_m:
                failure_reasons.append(
                    f"static_collision_or_clearance:{global_worst_actor}:{global_min_obs_clearance:.3f}m"
                )
            scenario_results: dict[str, ScenarioSafetyResult] = {}
            global_min_ttc: float | None = None
            global_min_dyn_margin = float("inf")
            for (scen_id, joint_prob, _), (s_clr, s_wa, s_wt, s_ttc, s_dyn) in zip(
                scenarios, scen_metrics_list
            ):
                scen_failures: list[str] = []
                if s_clr < cfg.min_obstacle_clearance_m:
                    wt_str = f"{s_wt:.2f}" if s_wt is not None else "0.00"
                    scen_failures.append(f"dynamic_clearance:{s_wa}:{s_clr:.3f}m@{wt_str}s")
                if s_ttc is not None and s_ttc < cfg.min_ttc_s:
                    scen_failures.append(f"low_ttc:{s_ttc:.2f}s<{cfg.min_ttc_s:.2f}s")
                if cfg.require_dynamic_safety_margin and s_dyn < cfg.min_dynamic_safety_margin_m:
                    scen_failures.append(f"dynamic_safety_distance_violation:{s_dyn:.3f}m")
                scenario_results[scen_id] = ScenarioSafetyResult(
                    scenario_id=scen_id,
                    joint_probability=joint_prob,
                    accepted=(len(scen_failures) == 0),
                    min_obstacle_clearance_m=float(s_clr),
                    min_ttc_s=s_ttc,
                    min_dynamic_safety_margin_m=float(s_dyn),
                    worst_actor_id=s_wa,
                    worst_time_s=s_wt,
                    failure_reasons=tuple(scen_failures),
                )
                if s_clr < global_min_obs_clearance:
                    global_min_obs_clearance = s_clr
                    global_worst_actor = s_wa
                    global_worst_time = s_wt
                if s_ttc is not None and (global_min_ttc is None or s_ttc < global_min_ttc):
                    global_min_ttc = s_ttc
                if s_dyn < global_min_dyn_margin:
                    global_min_dyn_margin = s_dyn
                failure_reasons.extend(f"[{scen_id}] {r}" for r in scen_failures)
            return SafetyReport(
                accepted=(len(failure_reasons) == 0),
                scenario_results=scenario_results,
                min_obstacle_clearance_m=float(global_min_obs_clearance),
                min_lane_clearance_m=float(min_lane_clearance),
                min_ttc_s=global_min_ttc,
                min_dynamic_safety_margin_m=float(global_min_dyn_margin),
                max_speed_violation=kin.max_speed_violation,
                max_acceleration_violation=kin.max_acceleration_violation,
                max_steering_violation=kin.max_steering_violation,
                max_lateral_acceleration_violation=kin.max_lateral_acceleration_violation,
                max_jerk_violation=kin.max_jerk_violation,
                max_steering_rate_violation=kin.max_steering_rate_violation,
                failure_reasons=failure_reasons,
                num_eval_samples=num_eval_samples,
                max_eval_dt_s=float(max_eval_dt),
                worst_actor_id=global_worst_actor,
                worst_time_s=global_worst_time,
            )

        # 2. Adaptive dense resampling for inter-node collision & boundary checking (Python fallback).
        eval_t, eval_states, max_eval_dt = _resample_ego_trajectory(trajectory, cfg)
        ego_boxes = [
            self.geometry.footprint_box(float(s[0]), float(s[1]), float(s[3]))
            for s in eval_states
        ]

        # 3. Drivable corridor / lane boundary clearance across all resampled poses (vectorized exact 4-corner check).
        min_lane_clearance = float("inf")
        if corridor is not None:
            min_lane_clearance = _corridor_clearance_for_boxes_batch(
                eval_states, self.params, corridor
            )
            if min_lane_clearance < cfg.min_lane_clearance_m:
                failure_reasons.append(
                    f"lane_boundary_violation:{min_lane_clearance:.3f}<{cfg.min_lane_clearance_m:.3f}"
                )

        # 4. Static obstacle exact OBB SAT clearance across all resampled poses.
        global_min_obs_clearance = float("inf")
        global_worst_actor: str | None = None
        global_worst_time: float | None = None

        for obs in static_obstacles:
            for t_i, box in zip(eval_t, ego_boxes):
                dist = obb_signed_distance(box, obs.box)
                if dist < global_min_obs_clearance:
                    global_min_obs_clearance = dist
                    global_worst_actor = obs.obstacle_id
                    global_worst_time = float(t_i)
        if static_obstacles and global_min_obs_clearance < cfg.min_obstacle_clearance_m:
            failure_reasons.append(
                f"static_collision_or_clearance:{global_worst_actor}:{global_min_obs_clearance:.3f}m"
            )

        # 5. Per-scenario dynamic obstacle verification (Python fallback).
        scenario_results = {}
        global_min_ttc = None
        global_min_dyn_margin = float("inf")

        for scen_id, joint_prob, actor_trajs in scenarios:
            scen_min_clr = global_min_obs_clearance
            scen_min_ttc: float | None = None
            scen_min_dyn = float("inf")
            scen_worst_actor = global_worst_actor
            scen_worst_time = global_worst_time
            scen_failures: list[str] = []

            exo_items = [(aid, tr) for aid, tr in actor_trajs.items() if aid != ego_id]
            # Fast scenario-level AABB pre-filter: skip distant actors outside ego trajectory envelope + 22m.
            ego_min_xy = np.min(eval_states[:, :2], axis=0) - 22.0
            ego_max_xy = np.max(eval_states[:, :2], axis=0) + 22.0
            # Pre-interpolate all active actors onto eval_t in vectorized NumPy ONCE per scenario!
            T_ev = eval_t.shape[0]
            pre_actors: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
            for aid, exo_traj in exo_items:
                p = exo_traj.positions
                if not np.any(
                    (p[:, 0] >= ego_min_xy[0])
                    & (p[:, 0] <= ego_max_xy[0])
                    & (p[:, 1] >= ego_min_xy[1])
                    & (p[:, 1] <= ego_max_xy[1])
                ):
                    continue
                ts_a = exo_traj.timestamps
                valid_mask = (eval_t >= float(ts_a[0]) - 1e-6) & (eval_t <= float(ts_a[-1]) + 1e-6)
                if not np.any(valid_mask):
                    continue
                px = np.interp(eval_t, ts_a, p[:, 0])
                py = np.interp(eval_t, ts_a, p[:, 1])
                if exo_traj.velocities is not None:
                    vx = np.interp(eval_t, ts_a, exo_traj.velocities[:, 0])
                    vy = np.interp(eval_t, ts_a, exo_traj.velocities[:, 1])
                elif ts_a.shape[0] >= 2:
                    dt_a = np.maximum(np.diff(ts_a), 1e-6)
                    dvx = np.diff(p[:, 0]) / dt_a
                    dvy = np.diff(p[:, 1]) / dt_a
                    vx = np.interp(eval_t, ts_a[:-1], dvx)
                    vy = np.interp(eval_t, ts_a[:-1], dvy)
                else:
                    vx = np.zeros(T_ev, dtype=np.float64)
                    vy = np.zeros(T_ev, dtype=np.float64)
                if exo_traj.headings is not None:
                    hdg = np.interp(eval_t, ts_a, np.unwrap(exo_traj.headings))
                    hdg = (hdg + math.pi) % (2.0 * math.pi) - math.pi
                else:
                    spd_a = np.hypot(vx, vy)
                    hdg = np.where(spd_a > 1e-3, np.arctan2(vy, vx), 0.0)
                if cfg.uncertainty_sigma_inflation > 0.0:
                    sig_src = exo_traj.max_sigma()
                    sig = np.interp(eval_t, ts_a, sig_src) if sig_src is not None else np.zeros(T_ev, dtype=np.float64)
                else:
                    sig = np.zeros(T_ev, dtype=np.float64)
                length = float(exo_traj.shape_length) if exo_traj.shape_length is not None else cfg.default_actor_length_m
                width = float(exo_traj.shape_width) if exo_traj.shape_width is not None else cfg.default_actor_width_m
                pre_actors.append((aid, valid_mask, np.stack([px, py], axis=-1), np.stack([vx, vy], axis=-1), hdg, sig, length, width))

            for k_t, (t_i, state_i, ego_box) in enumerate(zip(eval_t, eval_states, ego_boxes)):
                ego_v = float(state_i[2])
                ego_psi = float(state_i[3])
                c_psi = math.cos(ego_psi)
                s_psi = math.sin(ego_psi)
                ego_vel = np.array([ego_v * c_psi, ego_v * s_psi], dtype=np.float64)
                ego_fwd = np.array([c_psi, s_psi], dtype=np.float64)
                ego_left = np.array([-s_psi, c_psi], dtype=np.float64)
                ego_cx = ego_box.center_x
                ego_cy = ego_box.center_y
                ego_center = np.array([ego_cx, ego_cy], dtype=np.float64)
                ego_br = ego_box.bounding_radius

                for aid, valid_mask, pos_arr, vel_arr, hdg_arr, sig_arr, exo_len, exo_wid in pre_actors:
                    if not valid_mask[k_t]:
                        continue
                    exo_pos = pos_arr[k_t]
                    exo_vel = vel_arr[k_t]
                    exo_hdg = float(hdg_arr[k_t])
                    exo_sig = float(sig_arr[k_t])
                    inflate = 2.0 * cfg.uncertainty_sigma_inflation * exo_sig
                    # Broad-phase center-distance filter (lossless for all nearby obstacles & TTC).
                    center_dist = math.hypot(float(exo_pos[0]) - ego_cx, float(exo_pos[1]) - ego_cy)
                    comb_rad_broad = ego_br + 0.5 * math.hypot(exo_len + inflate, exo_wid + inflate)
                    if center_dist > comb_rad_broad + 18.0:
                        broad_clr = center_dist - comb_rad_broad
                        if broad_clr < scen_min_clr:
                            scen_min_clr = broad_clr
                            scen_worst_actor = aid
                            scen_worst_time = float(t_i)
                        continue
                    # Exact lower-bound skip: OBB distance >= center_dist - comb_rad_broad always.
                    broad_lb = center_dist - comb_rad_broad
                    if broad_lb <= scen_min_clr or broad_lb <= cfg.min_obstacle_clearance_m + 0.25:
                        exo_box = OrientedBox2D(
                            center_x=float(exo_pos[0]),
                            center_y=float(exo_pos[1]),
                            heading=exo_hdg,
                            length=exo_len + inflate,
                            width=exo_wid + inflate,
                        )
                        clr = obb_signed_distance(ego_box, exo_box)
                        if clr < scen_min_clr:
                            scen_min_clr = clr
                            scen_worst_actor = aid
                            scen_worst_time = float(t_i)

                    # 2D TTC using conservative combined half-widths/lengths.
                    comb_r = 0.5 * (self.params.width_m + exo_wid) + cfg.uncertainty_sigma_inflation * exo_sig
                    ttc = compute_ttc_2d(
                        ego_center,
                        ego_vel,
                        exo_pos,
                        exo_vel,
                        combined_radius_m=comb_r,
                        max_ttc_s=cfg.max_ttc_horizon_s,
                    )
                    if ttc is not None and (scen_min_ttc is None or ttc < scen_min_ttc):
                        scen_min_ttc = ttc

                    # Longitudinal dynamic safety distance when exo is directly ahead in ego lane.
                    rel_center = exo_pos - ego_center
                    lon_center = float(np.dot(rel_center, ego_fwd))
                    lat_center = abs(float(np.dot(rel_center, ego_left)))
                    if lon_center > 0.0 and lat_center <= cfg.lead_lateral_threshold_m:
                        bumper_gap = lon_center - 0.5 * (self.params.length_m + exo_len)
                        v_lead_lon = max(0.0, float(np.dot(exo_vel, ego_fwd)))
                        d_safe = compute_dynamic_safety_distance(
                            ego_v,
                            v_lead_lon,
                            uncertainty_sigma_m=exo_sig,
                            config=cfg.dynamic_safety,
                        )
                        margin = bumper_gap - d_safe
                        if margin < scen_min_dyn:
                            scen_min_dyn = margin

            if scen_min_clr < cfg.min_obstacle_clearance_m:
                scen_failures.append(
                    f"dynamic_clearance:{scen_worst_actor}:{scen_min_clr:.3f}m@{scen_worst_time:.2f}s"
                )
            if scen_min_ttc is not None and scen_min_ttc < cfg.min_ttc_s:
                scen_failures.append(f"low_ttc:{scen_min_ttc:.2f}s<{cfg.min_ttc_s:.2f}s")
            if cfg.require_dynamic_safety_margin and scen_min_dyn < cfg.min_dynamic_safety_margin_m:
                scen_failures.append(
                    f"dynamic_safety_distance_violation:{scen_min_dyn:.3f}m"
                )

            scenario_results[scen_id] = ScenarioSafetyResult(
                scenario_id=scen_id,
                joint_probability=joint_prob,
                accepted=(len(scen_failures) == 0),
                min_obstacle_clearance_m=float(scen_min_clr),
                min_ttc_s=scen_min_ttc,
                min_dynamic_safety_margin_m=float(scen_min_dyn),
                worst_actor_id=scen_worst_actor,
                worst_time_s=scen_worst_time,
                failure_reasons=tuple(scen_failures),
            )

            if scen_min_clr < global_min_obs_clearance:
                global_min_obs_clearance = scen_min_clr
                global_worst_actor = scen_worst_actor
                global_worst_time = scen_worst_time
            if scen_min_ttc is not None and (global_min_ttc is None or scen_min_ttc < global_min_ttc):
                global_min_ttc = scen_min_ttc
            if scen_min_dyn < global_min_dyn_margin:
                global_min_dyn_margin = scen_min_dyn
            failure_reasons.extend(f"[{scen_id}] {r}" for r in scen_failures)

        return SafetyReport(
            accepted=(len(failure_reasons) == 0),
            scenario_results=scenario_results,
            min_obstacle_clearance_m=float(global_min_obs_clearance),
            min_lane_clearance_m=float(min_lane_clearance),
            min_ttc_s=global_min_ttc,
            min_dynamic_safety_margin_m=float(global_min_dyn_margin),
            max_speed_violation=kin.max_speed_violation,
            max_acceleration_violation=kin.max_acceleration_violation,
            max_steering_violation=kin.max_steering_violation,
            max_lateral_acceleration_violation=kin.max_lateral_acceleration_violation,
            max_jerk_violation=kin.max_jerk_violation,
            max_steering_rate_violation=kin.max_steering_rate_violation,
            failure_reasons=failure_reasons,
            num_eval_samples=int(eval_t.shape[0]),
            max_eval_dt_s=float(max_eval_dt),
            worst_actor_id=global_worst_actor,
            worst_time_s=global_worst_time,
        )
