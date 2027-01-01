"""Interaction event detection, rich topology signatures, ego strategy sensitivity,
and interaction-aware adaptive branching for M3 AIME.

Pipeline:
    Interaction Topology (Cut-in / Crossing / Merge-Yield / Lead Braking + Passing Order)
        -> Ego Strategy Sensitivity (PassengerCar Bicycle + SafetyVerifier feasibility)
        -> Adaptive Branching (InteractionAwareBranchPolicy)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Sequence

import numpy as np

from planners.interactive_car.aime.branch_policy import (
    BranchDecision,
    BranchPolicyConfig,
    CovarianceGrowthBranchPolicy,
)
from planners.interactive_car.aime.topology import (
    TopologyAnalysis,
    compute_relative_angle_topology,
    topologies_compatible,
)
from planners.interactive_car.safety.risk_metrics import (
    DynamicSafetyDistanceConfig,
    compute_dynamic_safety_distance,
    compute_ttc_2d,
)
from planners.interactive_car.safety.verifier import (
    EgoTrajectory,
    SafetyVerifier,
    VerifierConfig,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    JointInteractionHypothesis,
    ObservationFrame,
)
from planners.interactive_car.vehicle.bicycle_model import (
    ExtendedKinematicBicycle,
    wrap_angle,
)
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


class InteractionEventType(str, Enum):
    """First-version core interaction event taxonomy (M3 + §4.4 extensible)."""

    CUT_IN = "CUT_IN"
    CROSSING_CONFLICT = "CROSSING_CONFLICT"
    MERGE_YIELD = "MERGE_YIELD"
    LEAD_BRAKING = "LEAD_BRAKING"
    FOLLOWING = "FOLLOWING"
    OVERTAKING = "OVERTAKING"
    LANE_CHANGE = "LANE_CHANGE"
    MULTI_AGENT_CONFLICT_ORDER_CHANGE = "MULTI_AGENT_CONFLICT_ORDER_CHANGE"


class PassingOrder(str, Enum):
    """Relative order in which ego and exo pass a shared conflict region."""

    EGO_FIRST = "ego_first"
    EXO_FIRST = "exo_first"
    SIMULTANEOUS = "simultaneous"
    NONE = "none"


@dataclass(frozen=True)
class InteractionEvent:
    """Structured multi-actor interaction event detected in a joint hypothesis."""

    event_type: InteractionEventType
    actor_ids: tuple[str, ...]
    start_time_s: float
    end_time_s: float
    conflict_point: tuple[float, float] | None
    passing_order: PassingOrder
    min_clearance_m: float
    min_ttc_s: float | None
    confidence: float
    source_hypothesis_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class InteractionDetectorConfig:
    """Thresholds for geometric + kinematic detection of the 4 core interaction types."""

    interaction_radius_m: float = 45.0
    lane_half_width_m: float = 1.75
    cut_in_start_lat_m: float = 1.6
    cut_in_enter_lat_m: float = 1.4
    cut_in_lon_min_m: float = -5.0
    cut_in_lon_max_m: float = 35.0
    crossing_min_angle_rad: float = math.radians(35.0)
    crossing_max_angle_rad: float = math.radians(145.0)
    crossing_conflict_radius_m: float = 4.0
    merge_min_angle_rad: float = math.radians(10.0)
    merge_conflict_radius_m: float = 3.5
    order_time_margin_s: float = 0.35
    lead_braking_decel_mps2: float = -1.5
    lead_braking_speed_drop_mps: float = 2.0
    lead_braking_max_lon_m: float = 45.0
    safety_critical_clearance_m: float = 3.5
    safety_critical_ttc_s: float = 3.0
    dynamic_safety: DynamicSafetyDistanceConfig = field(default_factory=DynamicSafetyDistanceConfig)


@dataclass(frozen=True)
class InteractionTopologySummary:
    """Rich topology combining base relative angles with detected interaction events & orders."""

    mode_id: str
    base_topology: TopologyAnalysis
    events: tuple[InteractionEvent, ...]
    passing_order_by_actor: dict[str, PassingOrder]
    event_types_by_actor: dict[str, tuple[InteractionEventType, ...]]
    is_safety_critical: bool
    signature: str


def _infer_velocities_and_headings(
    traj: ActorPredictedTrajectory,
) -> tuple[np.ndarray, np.ndarray]:
    pos = traj.positions
    ts = traj.timestamps
    n = pos.shape[0]
    if traj.velocities is not None:
        vel = traj.velocities
    elif n >= 2:
        dt = np.diff(ts)[:, None]
        seg_v = np.diff(pos, axis=0) / np.maximum(dt, 1e-6)
        vel = np.vstack([seg_v, seg_v[-1:]])
    else:
        vel = np.zeros((n, 2), dtype=np.float64)

    if traj.headings is not None:
        hdg = traj.headings
    else:
        spd = np.linalg.norm(vel, axis=-1)
        hdg = np.where(spd > 1e-3, np.arctan2(vel[:, 1], vel[:, 0]), 0.0)
    return vel, hdg


def _closest_path_conflict(
    ego_pos: np.ndarray,
    exo_pos: np.ndarray,
    ts: np.ndarray,
    conflict_radius_m: float,
    order_time_margin_s: float,
) -> tuple[tuple[float, float], float, float, float, PassingOrder] | None:
    """Find spatial path intersection / closest path pair and determine passing order."""
    # Pairwise spatial distances [T_ego, T_exo]
    diff = ego_pos[:, None, :] - exo_pos[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    flat_idx = int(np.argmin(dists))
    i_ego, j_exo = np.unravel_index(flat_idx, dists.shape)
    min_path_dist = float(dists[i_ego, j_exo])
    if min_path_dist > conflict_radius_m:
        return None

    pt = 0.5 * (ego_pos[i_ego] + exo_pos[j_exo])
    t_ego = float(ts[i_ego])
    t_exo = float(ts[j_exo])
    dt_order = t_ego - t_exo
    if dt_order < -order_time_margin_s:
        order = PassingOrder.EGO_FIRST
    elif dt_order > order_time_margin_s:
        order = PassingOrder.EXO_FIRST
    else:
        order = PassingOrder.SIMULTANEOUS
    return (float(pt[0]), float(pt[1])), t_ego, t_exo, min_path_dist, order


def detect_interaction_events(
    hypothesis: JointInteractionHypothesis,
    *,
    ego_id: str = "AV",
    config: InteractionDetectorConfig | None = None,
) -> list[InteractionEvent]:
    """Detect Cut-in, Crossing, Merge/Yield, and Lead Braking directly from trajectories."""
    cfg = config or InteractionDetectorConfig()
    if ego_id not in hypothesis.actor_trajectories:
        return []

    ego_traj = hypothesis.actor_trajectories[ego_id]
    ego_pos = ego_traj.positions
    ts = ego_traj.timestamps
    n = ego_pos.shape[0]
    if n < 2:
        return []

    ego_vel, ego_hdg = _infer_velocities_and_headings(ego_traj)
    ego_spd = np.linalg.norm(ego_vel, axis=-1)
    ego_fwd = np.stack([np.cos(ego_hdg), np.sin(ego_hdg)], axis=-1)
    ego_left = np.stack([-np.sin(ego_hdg), np.cos(ego_hdg)], axis=-1)

    events: list[InteractionEvent] = []
    for aid, exo_traj in hypothesis.actor_trajectories.items():
        if aid == ego_id:
            continue
        exo_pos = exo_traj.positions[:n]
        exo_vel, exo_hdg = _infer_velocities_and_headings(exo_traj)
        exo_vel = exo_vel[:n]
        exo_hdg = exo_hdg[:n]
        exo_spd = np.linalg.norm(exo_vel, axis=-1)

        rel_pos = exo_pos - ego_pos
        center_dists = np.linalg.norm(rel_pos, axis=-1)
        min_clr = float(np.min(center_dists))
        if min_clr > cfg.interaction_radius_m:
            continue

        # Local ego-frame longitudinal & lateral coordinates of exo over time.
        lon = np.sum(rel_pos * ego_fwd, axis=-1)
        lat = np.sum(rel_pos * ego_left, axis=-1)
        abs_lat = np.abs(lat)

        # Compute min TTC along horizon only when actor comes reasonably close.
        min_ttc: float | None = None
        if min_clr <= 15.0:
            for k in range(n):
                ttc_k = compute_ttc_2d(
                    ego_pos[k], ego_vel[k], exo_pos[k], exo_vel[k], combined_radius_m=2.2
                )
                if ttc_k is not None and (min_ttc is None or ttc_k < min_ttc):
                    min_ttc = ttc_k

        # Relative heading angle (use representative heading where both vehicles move).
        moving_mask = (ego_spd > 0.5) & (exo_spd > 0.5)
        if np.any(moving_mask):
            d_psi_arr = np.abs(wrap_angle(exo_hdg[moving_mask] - ego_hdg[moving_mask]))
            rel_angle = float(np.median(d_psi_arr))
        else:
            rel_angle = abs(float(wrap_angle(float(exo_hdg[0] - ego_hdg[0]))))

        # 1) CROSSING_CONFLICT
        if cfg.crossing_min_angle_rad <= rel_angle <= cfg.crossing_max_angle_rad:
            conflict = _closest_path_conflict(
                ego_pos, exo_pos, ts, cfg.crossing_conflict_radius_m, cfg.order_time_margin_s
            )
            if conflict is not None:
                c_pt, t_ego, t_exo, _, order = conflict
                events.append(
                    InteractionEvent(
                        event_type=InteractionEventType.CROSSING_CONFLICT,
                        actor_ids=(ego_id, aid),
                        start_time_s=min(t_ego, t_exo),
                        end_time_s=max(t_ego, t_exo),
                        conflict_point=c_pt,
                        passing_order=order,
                        min_clearance_m=min_clr,
                        min_ttc_s=min_ttc,
                        confidence=float(hypothesis.conditional_probability),
                        source_hypothesis_ids=(hypothesis.mode_id,),
                        detail=f"rel_angle={math.degrees(rel_angle):.1f}deg,t_ego={t_ego:.2f},t_exo={t_exo:.2f}",
                    )
                )
                continue

        # 2) CUT_IN: starts laterally outside ego lane and enters ego corridor near ego.
        starts_outside = float(abs_lat[0]) >= cfg.cut_in_start_lat_m
        enter_mask = (
            (abs_lat <= cfg.cut_in_enter_lat_m)
            & (lon >= cfg.cut_in_lon_min_m)
            & (lon <= cfg.cut_in_lon_max_m)
        )
        if starts_outside and np.any(enter_mask):
            enter_indices = np.nonzero(enter_mask)[0]
            k_enter = int(enter_indices[0])
            k_end = int(enter_indices[-1])
            # Determine passing order at entry / conflict point.
            conflict = _closest_path_conflict(
                ego_pos, exo_pos, ts, cfg.merge_conflict_radius_m, cfg.order_time_margin_s
            )
            if conflict is not None:
                c_pt, t_ego, t_exo, _, order = conflict
            else:
                c_pt = (float(exo_pos[k_enter, 0]), float(exo_pos[k_enter, 1]))
                if float(lon[k_enter]) > 2.0:
                    order = PassingOrder.EXO_FIRST
                elif float(lon[k_enter]) < -2.0:
                    order = PassingOrder.EGO_FIRST
                else:
                    order = PassingOrder.SIMULTANEOUS

            # Distinguish explicit merge/yield (angled merge or strong exo yielding decel) vs pure cut-in.
            exo_speed_drop = float(exo_spd[0] - np.min(exo_spd))
            is_angled_merge = cfg.merge_min_angle_rad <= rel_angle < cfg.crossing_min_angle_rad
            if is_angled_merge or (order == PassingOrder.EGO_FIRST and exo_speed_drop >= 1.5):
                etype = InteractionEventType.MERGE_YIELD
            else:
                etype = InteractionEventType.CUT_IN

            events.append(
                InteractionEvent(
                    event_type=etype,
                    actor_ids=(ego_id, aid),
                    start_time_s=float(ts[k_enter]),
                    end_time_s=float(ts[k_end]),
                    conflict_point=c_pt,
                    passing_order=order,
                    min_clearance_m=min_clr,
                    min_ttc_s=min_ttc,
                    confidence=float(hypothesis.conditional_probability),
                    source_hypothesis_ids=(hypothesis.mode_id,),
                    detail=f"lat0={lat[0]:.2f}m->lat={lat[k_enter]:.2f}m,lon={lon[k_enter]:.2f}m",
                )
            )
            continue

        # 3) MERGE_YIELD: converging angle or lateral approach toward conflict point (including yielding before entering).
        lat_closing = float(abs_lat[0] - np.min(abs_lat)) >= 0.8 and float(np.min(abs_lat)) <= cfg.lane_half_width_m + 1.0
        if (cfg.merge_min_angle_rad <= rel_angle < cfg.crossing_min_angle_rad) or lat_closing:
            conflict = _closest_path_conflict(
                ego_pos, exo_pos, ts, cfg.merge_conflict_radius_m, cfg.order_time_margin_s
            )
            exo_speed_drop = float(exo_spd[0] - np.min(exo_spd))
            if conflict is not None or (lat_closing and exo_speed_drop >= 1.5):
                if conflict is not None:
                    c_pt, t_ego, t_exo, _, order = conflict
                    t_start, t_end = min(t_ego, t_exo), max(t_ego, t_exo)
                else:
                    k_min = int(np.argmin(abs_lat))
                    c_pt = (float(exo_pos[k_min, 0]), float(exo_pos[k_min, 1]))
                    order = PassingOrder.EGO_FIRST if float(lon[k_min]) <= 0.0 else PassingOrder.EXO_FIRST
                    t_start, t_end = float(ts[0]), float(ts[k_min])
                events.append(
                    InteractionEvent(
                        event_type=InteractionEventType.MERGE_YIELD,
                        actor_ids=(ego_id, aid),
                        start_time_s=t_start,
                        end_time_s=t_end,
                        conflict_point=c_pt,
                        passing_order=order,
                        min_clearance_m=min_clr,
                        min_ttc_s=min_ttc,
                        confidence=float(hypothesis.conditional_probability),
                        source_hypothesis_ids=(hypothesis.mode_id,),
                        detail=f"merge_angle={math.degrees(rel_angle):.1f}deg,exo_drop={exo_speed_drop:.2f}m/s",
                    )
                )
                continue

        # 4) LEAD_BRAKING: exo ahead in ego lane decelerating hard or eroding dynamic safety margin.
        in_lane_ahead = (lon > 0.0) & (lon <= cfg.lead_braking_max_lon_m) & (abs_lat <= cfg.lane_half_width_m)
        if np.any(in_lane_ahead):
            dt_arr = np.maximum(np.diff(ts), 1e-6)
            exo_acc = np.diff(exo_spd) / dt_arr
            min_exo_acc = float(np.min(exo_acc)) if exo_acc.size > 0 else 0.0
            exo_speed_drop = float(exo_spd[0] - np.min(exo_spd))

            # Check dynamic safety distance violation along in-lane-ahead segment.
            min_dyn_margin = float("inf")
            k_trigger = int(np.nonzero(in_lane_ahead)[0][0])
            for k in np.nonzero(in_lane_ahead)[0]:
                v_e = float(ego_spd[k])
                v_l = max(0.0, float(np.dot(exo_vel[k], ego_fwd[k])))
                d_safe = compute_dynamic_safety_distance(v_e, v_l, config=cfg.dynamic_safety)
                bumper_gap = float(lon[k]) - 4.6
                margin = bumper_gap - d_safe
                if margin < min_dyn_margin:
                    min_dyn_margin = margin
                    k_trigger = int(k)

            is_braking = (
                min_exo_acc <= cfg.lead_braking_decel_mps2
                or exo_speed_drop >= cfg.lead_braking_speed_drop_mps
            )
            if is_braking:
                events.append(
                    InteractionEvent(
                        event_type=InteractionEventType.LEAD_BRAKING,
                        actor_ids=(ego_id, aid),
                        start_time_s=float(ts[0]),
                        end_time_s=float(ts[k_trigger]),
                        conflict_point=(float(exo_pos[k_trigger, 0]), float(exo_pos[k_trigger, 1])),
                        passing_order=PassingOrder.EXO_FIRST,
                        min_clearance_m=min_clr,
                        min_ttc_s=min_ttc,
                        confidence=float(hypothesis.conditional_probability),
                        source_hypothesis_ids=(hypothesis.mode_id,),
                        detail=f"min_acc={min_exo_acc:.2f}m/s2,drop={exo_speed_drop:.2f}m/s,dyn_margin={min_dyn_margin:.2f}m",
                    )
                )

    return events


def analyze_interaction_topology(
    hypothesis: JointInteractionHypothesis,
    *,
    ego_id: str = "AV",
    horizon_steps: int | None = None,
    config: InteractionDetectorConfig | None = None,
) -> InteractionTopologySummary:
    """Build rich interaction topology signature combining winding angles + events + passing order."""
    cfg = config or InteractionDetectorConfig()
    base = compute_relative_angle_topology(hypothesis, ego_id=ego_id, horizon_steps=horizon_steps)
    events = detect_interaction_events(hypothesis, ego_id=ego_id, config=cfg)

    passing_order_by_actor: dict[str, PassingOrder] = {}
    event_types_by_actor: dict[str, list[InteractionEventType]] = {}
    safety_critical = "safety_critical" in hypothesis.interaction_tags

    for ev in events:
        other_actors = [a for a in ev.actor_ids if a != ego_id]
        for aid in other_actors:
            event_types_by_actor.setdefault(aid, []).append(ev.event_type)
            passing_order_by_actor[aid] = ev.passing_order
        if (
            ev.passing_order == PassingOrder.SIMULTANEOUS
            or ev.min_clearance_m <= cfg.safety_critical_clearance_m
            or (ev.min_ttc_s is not None and ev.min_ttc_s <= cfg.safety_critical_ttc_s)
            or ev.event_type in (InteractionEventType.CUT_IN, InteractionEventType.LEAD_BRAKING)
        ):
            safety_critical = True

    if (
        base.overall_min_clearance_m is not None
        and base.overall_min_clearance_m <= cfg.safety_critical_clearance_m
    ):
        safety_critical = True

    ev_parts: list[str] = []
    for aid in sorted(event_types_by_actor.keys()):
        etypes = ",".join(sorted({et.value for et in event_types_by_actor[aid]}))
        order = passing_order_by_actor.get(aid, PassingOrder.NONE).value
        ev_parts.append(f"{aid}:{etypes}:{order}")

    frozen_events_by_actor = {
        aid: tuple(sorted({et for et in etypes}, key=lambda e: e.value))
        for aid, etypes in event_types_by_actor.items()
    }
    rich_sig = (
        f"{base.signature}|events({';'.join(ev_parts)})"
        if ev_parts
        else f"{base.signature}|events(none)"
    )
    return InteractionTopologySummary(
        mode_id=hypothesis.mode_id,
        base_topology=base,
        events=tuple(events),
        passing_order_by_actor=passing_order_by_actor,
        event_types_by_actor=frozen_events_by_actor,
        is_safety_critical=safety_critical,
        signature=rich_sig,
    )


def interaction_topologies_compatible(
    s1: InteractionTopologySummary,
    s2: InteractionTopologySummary,
    *,
    angle_threshold_rad: float = math.pi / 6.0,
    tags1: Sequence[str] | set[str] = (),
    tags2: Sequence[str] | set[str] = (),
) -> bool:
    """Two modes may merge ONLY if passing order, interaction events, AND relative angles all match."""
    all_event_actors = set(s1.event_types_by_actor.keys()) | set(s2.event_types_by_actor.keys())
    for aid in all_event_actors:
        et1 = s1.event_types_by_actor.get(aid, ())
        et2 = s2.event_types_by_actor.get(aid, ())
        if et1 != et2:
            return False
        ord1 = s1.passing_order_by_actor.get(aid, PassingOrder.NONE)
        ord2 = s2.passing_order_by_actor.get(aid, PassingOrder.NONE)
        if ord1 != ord2:
            return False

    return topologies_compatible(
        s1.base_topology,
        s2.base_topology,
        angle_threshold_rad=angle_threshold_rad,
        require_same_order_tags=True,
        tags1=tags1,
        tags2=tags2,
    )


@dataclass(frozen=True)
class EgoStrategySensitivityResult:
    """Result of evaluating whether distinct modalities require different ego responses."""

    strategy_sensitive: bool
    corridor_changed: bool
    first_stage_control_changed: bool
    feasible_actions_by_mode: dict[str, tuple[str, ...]]
    best_action_by_mode: dict[str, str | None]
    earliest_conflict_time_s: float | None
    summary: str


class EgoStrategySensitivityEvaluator:
    """Evaluates ego action/corridor sensitivity across modes using PassengerCar + SafetyVerifier."""

    # Ordered from highest-progress to most-conservative longitudinal response.
    DEFAULT_ACTIONS: tuple[tuple[str, float], ...] = (
        ("accelerate", 1.2),
        ("cruise", 0.0),
        ("gentle_brake", -1.5),
        ("hard_brake", -3.5),
        ("emergency_stop", -4.8),
    )

    def __init__(
        self,
        vehicle_params: PassengerCarParams | None = None,
        verifier_config: VerifierConfig | None = None,
    ) -> None:
        self.params = vehicle_params or PassengerCarParams()
        self.model = ExtendedKinematicBicycle(self.params)
        self.verifier = SafetyVerifier(
            self.params,
            verifier_config
            or VerifierConfig(
                min_obstacle_clearance_m=0.35,
                min_ttc_s=1.0,
                max_substep_dt_s=0.35,
                max_spatial_step_m=3.5,
                max_heading_step_rad=0.25,
                max_ttc_horizon_s=5.0,
            ),
        )

    def _rollout_action(
        self,
        obs: ObservationFrame,
        target_accel: float,
        timestamps: np.ndarray,
    ) -> EgoTrajectory:
        ego = obs.ego
        clamped_acc = float(
            np.clip(target_accel, self.params.min_acceleration_mps2, self.params.max_acceleration_mps2)
        )
        t_full = np.concatenate(([obs.timestamp], timestamps))
        n_steps = timestamps.shape[0]
        states = np.zeros((n_steps + 1, 6), dtype=np.float64)
        states[0] = np.array(
            [ego.x, ego.y, ego.speed, ego.heading, clamped_acc, 0.0],
            dtype=np.float64,
        )
        controls = np.zeros((n_steps, 2), dtype=np.float64)
        for i in range(n_steps):
            dt = float(t_full[i + 1] - t_full[i])
            if states[i, 2] <= 1e-3 and clamped_acc < 0.0:
                states[i, 4] = 0.0
            elif states[i, 2] >= self.params.max_speed_mps and clamped_acc > 0.0:
                states[i, 4] = 0.0
            nxt = self.model.propagate_rk4(
                states[i], controls[i], dt, clamp_reverse_speed=True
            )
            nxt[2] = min(nxt[2], self.params.max_speed_mps)
            states[i + 1] = nxt

        return EgoTrajectory(
            timestamps=timestamps.copy(),
            states=states[1:],
            coordinate_frame=obs.coordinate_frame,
        )

    def evaluate(
        self,
        observation: ObservationFrame,
        hypotheses: Sequence[JointInteractionHypothesis],
        *,
        eval_horizon_s: float = 4.0,
    ) -> EgoStrategySensitivityResult:
        """Roll out passenger-car primitives and verify feasibility under each hypothesis."""
        if not hypotheses:
            return EgoStrategySensitivityResult(
                strategy_sensitive=False,
                corridor_changed=False,
                first_stage_control_changed=False,
                feasible_actions_by_mode={},
                best_action_by_mode={},
                earliest_conflict_time_s=None,
                summary="no_hypotheses",
            )

        # Subsample timestamps to ~0.2s for fast interactive evaluation.
        ref_ts = hypotheses[0].timestamps
        mask = (ref_ts - observation.timestamp) <= eval_horizon_s + 1e-6
        ts_eval = ref_ts[mask]
        if ts_eval.shape[0] == 0:
            ts_eval = ref_ts[:1]
        if ts_eval.shape[0] > 12:
            stride = max(1, ts_eval.shape[0] // 12)
            ts_eval = ts_eval[::stride]

        candidate_trajs = {
            name: self._rollout_action(observation, acc, ts_eval)
            for name, acc in self.DEFAULT_ACTIONS
        }

        feasible_by_mode: dict[str, tuple[str, ...]] = {}
        best_by_mode: dict[str, str | None] = {}
        earliest_conflict: float | None = None

        for hyp in hypotheses:
            # Broad-phase filter to actors within 25m of ego rollout envelope (keeps O(1) actors in dense scenes).
            ego_id = observation.ego.actor_id
            ego_p0 = observation.ego.position
            near_trajs = {}
            for aid, tr in hyp.actor_trajectories.items():
                if aid == ego_id:
                    near_trajs[aid] = tr
                else:
                    dists = np.linalg.norm(tr.positions - ego_p0[None, :], axis=-1)
                    if float(np.min(dists)) <= max(35.0, observation.ego.speed * eval_horizon_s + 15.0):
                        near_trajs[aid] = tr
            compact_hyp = JointInteractionHypothesis(
                mode_id=hyp.mode_id,
                conditional_probability=hyp.conditional_probability,
                actor_trajectories=near_trajs,
                interaction_tags=hyp.interaction_tags,
                confidence_semantics=hyp.confidence_semantics,
                source_id=hyp.source_id,
            )
            feasible: list[str] = []
            for action_name, _ in self.DEFAULT_ACTIONS:
                rep = self.verifier.verify(
                    candidate_trajs[action_name],
                    hypotheses=[compact_hyp],
                    ego_id=ego_id,
                )
                if rep.accepted:
                    feasible.append(action_name)
                elif action_name == "cruise" and rep.worst_time_s is not None:
                    if earliest_conflict is None or rep.worst_time_s < earliest_conflict:
                        earliest_conflict = rep.worst_time_s
            feasible_by_mode[hyp.mode_id] = tuple(feasible)
            best_by_mode[hyp.mode_id] = feasible[0] if feasible else None

        distinct_feasible_sets = set(feasible_by_mode.values())
        distinct_best_actions = set(best_by_mode.values())
        corridor_changed = len(distinct_feasible_sets) > 1
        first_ctrl_changed = len(distinct_best_actions) > 1
        sensitive = corridor_changed or first_ctrl_changed

        summary = (
            f"sensitive={sensitive},best={best_by_mode},earliest_conflict={earliest_conflict}"
        )
        return EgoStrategySensitivityResult(
            strategy_sensitive=sensitive,
            corridor_changed=corridor_changed,
            first_stage_control_changed=first_ctrl_changed,
            feasible_actions_by_mode=feasible_by_mode,
            best_action_by_mode=best_by_mode,
            earliest_conflict_time_s=earliest_conflict,
            summary=summary,
        )


@dataclass(frozen=True)
class InteractionBranchConfig:
    """Configuration for ``InteractionAwareBranchPolicy``."""

    detector: InteractionDetectorConfig = field(default_factory=InteractionDetectorConfig)
    response_lead_time_s: float = 1.0
    min_branch_step: int = 2
    allow_uncorrelated_cov_branch: bool = False
    auxiliary_cov_policy: BranchPolicyConfig = field(
        default_factory=lambda: BranchPolicyConfig(covariance_growth_ratio=9.0, check_step_stride=2)
    )


class InteractionAwareBranchPolicy:
    """Interaction-driven branch policy suppressing irrelevant covariance splits.

    Triggers branching when:
    1. One of the 4 core interaction events (CUT_IN, CROSSING_CONFLICT,
       MERGE_YIELD, LEAD_BRAKING) enters the ego response window; OR
    2. Sibling modes exhibit ego strategy sensitivity (different optimal first-stage
       controls or feasible corridors); OR
    3. Safety-critical risk exists; OR
    4. Covariance growth exceeds threshold ON an interacting/nearby actor
       (irrelevant far-away covariance growth does NOT trigger spurious splits!).
    """

    def __init__(self, config: InteractionBranchConfig | None = None) -> None:
        self.config = config or InteractionBranchConfig()
        self._cov_policy = CovarianceGrowthBranchPolicy(self.config.auxiliary_cov_policy)

    def decide(
        self,
        hypothesis: JointInteractionHypothesis,
        *,
        depth: int,
        remaining_steps: int,
        topology: TopologyAnalysis | None = None,
        safety_critical: bool = False,
        cumulative_sigma_offsets: dict[str, float] | None = None,
        sensitivity: EgoStrategySensitivityResult | None = None,
        interaction_summary: InteractionTopologySummary | None = None,
        ego_id: str = "AV",
    ) -> BranchDecision:
        cfg = self.config
        effective_len = min(hypothesis.num_steps, max(1, int(remaining_steps)))
        if cfg.auxiliary_cov_policy.horizon_steps is not None:
            effective_len = min(effective_len, cfg.auxiliary_cov_policy.horizon_steps)

        summary = interaction_summary or analyze_interaction_topology(
            hypothesis, ego_id=ego_id, horizon_steps=effective_len, config=cfg.detector
        )
        is_crit = safety_critical or summary.is_safety_critical
        topo_sigs = [summary.signature]

        if effective_len <= cfg.min_branch_step:
            return BranchDecision(
                should_branch=False,
                branch_step_index=effective_len,
                branch_time_s=None,
                trigger_reasons=["remaining_horizon_too_short"],
                affected_actor_ids=[],
                topology_signatures=topo_sigs,
                safety_critical=is_crit,
            )

        ts = hypothesis.timestamps[:effective_len]
        triggers: list[str] = []
        affected: set[str] = set()
        candidate_branch_steps: list[int] = []

        # Signal 1: Core interaction events entering ego response window.
        for ev in summary.events:
            triggers.append(f"interaction_event:{ev.event_type.value}:{ev.passing_order.value}")
            for aid in ev.actor_ids:
                if aid != ego_id:
                    affected.add(aid)
            target_t = ev.start_time_s - cfg.response_lead_time_s
            idx = int(np.searchsorted(ts, target_t, side="left")) + 1
            idx = max(cfg.min_branch_step, min(idx, effective_len - 1))
            candidate_branch_steps.append(idx)

        # Signal 2: Ego strategy sensitivity across sibling modalities.
        if sensitivity is not None and sensitivity.strategy_sensitive:
            if sensitivity.first_stage_control_changed:
                triggers.append("ego_first_stage_control_diverges")
            if sensitivity.corridor_changed:
                triggers.append("ego_feasible_corridor_diverges")
            if sensitivity.earliest_conflict_time_s is not None:
                target_t = sensitivity.earliest_conflict_time_s - cfg.response_lead_time_s
                idx = int(np.searchsorted(ts, target_t, side="left")) + 1
                idx = max(cfg.min_branch_step, min(idx, effective_len - 1))
                candidate_branch_steps.append(idx)
            else:
                candidate_branch_steps.append(max(cfg.min_branch_step, effective_len // 3))

        # Signal 3: Safety-critical low-clearance / short-TTC branch preservation.
        if is_crit and not candidate_branch_steps:
            triggers.append("safety_critical_branch")
            candidate_branch_steps.append(max(cfg.min_branch_step, effective_len // 3))

        # Signal 4: Auxiliary covariance growth ONLY for relevant interacting/nearby actors
        # (prevents spurious branching caused by irrelevant far-away covariance growth!).
        cov_decision = self._cov_policy.decide(
            hypothesis,
            depth=depth,
            remaining_steps=effective_len,
            topology=summary.base_topology,
            safety_critical=is_crit,
            cumulative_sigma_offsets=cumulative_sigma_offsets,
        )
        if cov_decision.should_branch:
            nearby_actors = {
                aid
                for aid, clr in summary.base_topology.min_clearance_m.items()
                if clr <= cfg.detector.interaction_radius_m
            }
            relevant_cov_actors = [
                aid
                for aid in cov_decision.affected_actor_ids
                if aid in affected or aid in nearby_actors
            ]
            if relevant_cov_actors or cfg.allow_uncorrelated_cov_branch:
                triggers.extend(cov_decision.trigger_reasons)
                affected.update(relevant_cov_actors)
                candidate_branch_steps.append(
                    max(cfg.min_branch_step, min(cov_decision.branch_step_index, effective_len - 1))
                )

        if not candidate_branch_steps:
            return BranchDecision(
                should_branch=False,
                branch_step_index=effective_len,
                branch_time_s=None,
                trigger_reasons=["no_interaction_or_strategy_sensitivity"],
                affected_actor_ids=[],
                topology_signatures=topo_sigs,
                safety_critical=is_crit,
            )

        best_step = min(candidate_branch_steps)
        if best_step >= effective_len:
            return BranchDecision(
                should_branch=False,
                branch_step_index=effective_len,
                branch_time_s=None,
                trigger_reasons=triggers + ["branch_at_horizon_end"],
                affected_actor_ids=sorted(affected),
                topology_signatures=topo_sigs,
                safety_critical=is_crit,
            )

        return BranchDecision(
            should_branch=True,
            branch_step_index=best_step,
            branch_time_s=float(ts[best_step - 1]),
            trigger_reasons=triggers,
            affected_actor_ids=sorted(affected),
            topology_signatures=topo_sigs,
            safety_critical=is_crit,
        )
