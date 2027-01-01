"""Single-scenario Path-Time MINCO + L-BFGS-B planner with independent RK4 & SafetyVerifier."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from planners.interactive_car.optimization.base import (
    OptimizationProblem,
    OptimizationResult,
)
from planners.interactive_car.optimization.lbfgs_backend import (
    AugmentedLagrangianConfig,
    AugmentedLagrangianSolver,
    LBFGSConfig,
    SciPyLBFGSBackend,
)
from planners.interactive_car.optimization.objective import (
    CostBreakdown,
    ObjectiveWeights,
    SingleScenarioObjective,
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
from planners.interactive_car.trajectory.minco.path_time_minco import (
    PathTimeBoundary,
    PathTimeEvaluation,
    PathTimeMINCO,
    PathTimeMINCOConfig,
)
from planners.interactive_car.types import (
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
)
from planners.interactive_car.vehicle.bicycle_model import ExtendedKinematicBicycle
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class SingleScenarioPlannerConfig:
    """Configuration for ``SingleScenarioMINCOPlanner``."""

    minco: PathTimeMINCOConfig = field(default_factory=PathTimeMINCOConfig)
    lbfgs: LBFGSConfig = field(default_factory=LBFGSConfig)
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    use_alm: bool = False
    alm_outer_iterations: int = 3
    alm_initial_rho: float = 10.0
    alm_rho_scale: float = 3.0
    obstacle_clearance_m: float = 0.85
    dynamic_obstacle_clearance_m: float = 2.0
    lane_clearance_m: float = 0.60
    ego_num_circles: int = 3
    sigma_inflation: float = 0.0
    max_rollout_pos_error_m: float = 0.6

    @classmethod
    def from_json(cls, path: str | Path) -> "SingleScenarioPlannerConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        w = raw.get("weights", {})
        return cls(
            minco=PathTimeMINCOConfig(
                horizon_s=float(raw.get("horizon_s", 4.0)),
                num_path_pieces=int(raw.get("num_path_pieces", 4)),
                num_time_pieces=int(raw.get("num_time_pieces", 4)),
                num_eval_samples=int(raw.get("num_eval_samples", 41)),
                optimize_time_allocation=bool(raw.get("optimize_time_allocation", True)),
            ),
            lbfgs=LBFGSConfig(
                max_iterations=int(raw.get("max_iterations", 120)),
                max_evaluations=int(raw.get("max_evaluations", 300)),
                ftol=float(raw.get("ftol", 1e-9)),
                gtol=float(raw.get("gtol", 1e-6)),
                timeout_ms=float(raw.get("timeout_ms", 500.0)),
            ),
            weights=ObjectiveWeights(
                ref=float(w.get("ref", 1.0)),
                progress=float(w.get("progress", 2.0)),
                geom_smooth=float(w.get("geom_smooth", 0.05)),
                comfort_accel=float(w.get("comfort_accel", 0.5)),
                comfort_lat_accel=float(w.get("comfort_lat_accel", 1.0)),
                comfort_jerk=float(w.get("comfort_jerk", 0.25)),
                comfort_steer_rate=float(w.get("comfort_steer_rate", 2.0)),
                obstacle=float(w.get("obstacle", 40.0)),
                lane=float(w.get("lane", 25.0)),
                terminal=float(w.get("terminal", 1.5)),
                kinematic_bounds=float(w.get("kinematic_bounds", 30.0)),
            ),
            alm_outer_iterations=int(raw.get("alm_outer_iterations", 3)),
            alm_initial_rho=float(raw.get("alm_initial_rho", 10.0)),
            alm_rho_scale=float(raw.get("alm_rho_scale", 3.0)),
        )


@dataclass
class SingleScenarioPlanReport:
    """Complete result of one single-scenario MINCO + L-BFGS planning call."""

    status: PlannerStatus
    trajectory: EgoTrajectory | None
    rollout_states: np.ndarray | None
    rollout_max_pos_error_m: float
    evaluation: PathTimeEvaluation | None
    cost_breakdown: CostBreakdown | None
    optimization_result: OptimizationResult
    safety_report: SafetyReport | None
    decision_variables: np.ndarray | None
    elapsed_ms: float
    fallback_reason: str | None = None


def _sample_route_points(
    ego_pos: np.ndarray,
    ego_heading: float,
    route_polyline: np.ndarray,
    total_dist_m: float,
    num_pieces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth initial interior waypoints, p_end, and p_s_end along ``route_polyline``."""
    dist = max(float(total_dist_m), 2.0)
    if route_polyline.ndim != 2 or route_polyline.shape[0] < 2:
        ux, uy = math.cos(ego_heading), math.sin(ego_heading)
        fracs = np.linspace(0.0, 1.0, num_pieces + 1)[1:]
        pts = ego_pos[None, :] + (fracs * dist)[:, None] * np.array([[ux, uy]])
        return pts[:-1], pts[-1], np.array([dist * ux, dist * uy], dtype=np.float64)

    poly = np.asarray(route_polyline, dtype=np.float64)
    seg_v = np.diff(poly, axis=0)
    seg_len = np.linalg.norm(seg_v, axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))
    total_poly_s = float(cum_s[-1])

    # Project ego onto polyline to find starting arc length s0.
    seg_len_sq = np.maximum(seg_len**2, 1e-12)
    diff = ego_pos[None, :] - poly[:-1]
    t = np.clip(np.sum(diff * seg_v, axis=1) / seg_len_sq, 0.0, 1.0)
    proj = poly[:-1] + t[:, None] * seg_v
    best_i = int(np.argmin(np.linalg.norm(ego_pos[None, :] - proj, axis=1)))
    s0 = float(cum_s[best_i] + t[best_i] * seg_len[best_i])

    def _interp_at_s(s_query: float) -> tuple[np.ndarray, np.ndarray]:
        if s_query <= total_poly_s:
            idx = int(np.searchsorted(cum_s[1:], s_query, side="right"))
            idx = min(max(idx, 0), poly.shape[0] - 2)
            L_i = max(float(seg_len[idx]), 1e-9)
            alpha = (s_query - float(cum_s[idx])) / L_i
            pt = poly[idx] + alpha * seg_v[idx]
            tan = seg_v[idx] / L_i
            return pt, tan
        # Extrapolate straight past end of route polyline.
        L_last = max(float(seg_len[-1]), 1e-9)
        tan = seg_v[-1] / L_last
        pt = poly[-1] + (s_query - total_poly_s) * tan
        return pt, tan

    pts_list: list[np.ndarray] = []
    tan_end = np.array([math.cos(ego_heading), math.sin(ego_heading)], dtype=np.float64)
    for k in range(1, num_pieces + 1):
        frac = k / num_pieces
        pt, tan = _interp_at_s(s0 + frac * dist)
        pts_list.append(pt)
        if k == num_pieces:
            tan_end = tan

    pts_arr = np.vstack(pts_list)
    return pts_arr[:-1], pts_arr[-1], dist * tan_end


class SingleScenarioMINCOPlanner:
    """Single-scenario Path-Time MINCO planner solved by L-BFGS-B + independent verification."""

    def __init__(
        self,
        vehicle_params: PassengerCarParams,
        config: SingleScenarioPlannerConfig | None = None,
    ) -> None:
        self.params = vehicle_params
        self.config = config or SingleScenarioPlannerConfig()
        self.bicycle = ExtendedKinematicBicycle(vehicle_params)
        self.verifier = SafetyVerifier(vehicle_params, self.config.verifier)

    def build_minco(
        self,
        observation: ObservationFrame,
        target_speed_mps: float,
    ) -> tuple[PathTimeMINCO, float]:
        ego = observation.ego
        horizon = self.config.minco.horizon_s
        nom_speed = max(0.5 * (ego.speed + target_speed_mps), 2.0)
        path_scale = max(nom_speed * horizon, 6.0)
        boundary = PathTimeBoundary(
            t0=ego.timestamp,
            x0=ego.x,
            y0=ego.y,
            v0=ego.speed,
            heading0=ego.heading,
            accel0=ego.acceleration,
            steering0=ego.steering_angle,
            path_scale_m=path_scale,
        )
        return PathTimeMINCO(boundary, self.params, self.config.minco), path_scale

    def build_initial_guess(
        self,
        minco: PathTimeMINCO,
        observation: ObservationFrame,
        path_scale: float,
        target_speed_mps: float,
        *,
        lateral_offset_m: float = 0.0,
    ) -> np.ndarray:
        ego = observation.ego
        q_init, p_end, p_s_end = _sample_route_points(
            ego.position,
            ego.heading,
            observation.route_polyline,
            path_scale,
            minco.Mp,
        )
        if abs(lateral_offset_m) > 1e-6 and q_init.shape[0] > 0:
            # Smooth lateral bump on interior waypoints to break symmetry around centered obstacles.
            t_vec = p_s_end / max(float(np.linalg.norm(p_s_end)), 1e-6)
            n_left = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
            for i in range(q_init.shape[0]):
                frac = (i + 1) / minco.Mp
                bump = math.sin(math.pi * frac)
                q_init[i] = q_init[i] + (lateral_offset_m * bump) * n_left
        s_dot_end = max(0.05, target_speed_mps / path_scale)
        return minco.pack_initial_guess(q_init, p_end, p_s_end, s_dot_end=s_dot_end)

    def _variable_scales(self, minco: PathTimeMINCO, path_scale: float) -> np.ndarray:
        scales = np.ones(minco.num_variables, dtype=np.float64)
        # Scale spatial positions & terminal tangent proportionally to path length for good Hessian conditioning.
        pos_scale = max(path_scale * 0.25, 2.0)
        scales[0 : minco._i_vend_end] = pos_scale
        return scales

    def plan(
        self,
        observation: ObservationFrame,
        *,
        hypothesis: JointInteractionHypothesis | None = None,
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
        target_speed_mps: float | None = None,
        terminal_position: np.ndarray | None = None,
        terminal_speed_mps: float | None = None,
        warm_start: np.ndarray | None = None,
        lateral_seed_offsets_m: Sequence[float] = (0.0,),
    ) -> SingleScenarioPlanReport:
        """Optimize a single-scenario trajectory and independently verify RK4 rollout & safety."""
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
        minco, path_scale = self.build_minco(observation, v_target)
        scales = self._variable_scales(minco, path_scale)

        static_circles = circles_from_static_obstacles(static_obstacles)
        dynamic_circles = (
            dynamic_circles_from_hypothesis(
                hypothesis,
                minco.boundary.t0 + minco.rel_times,
                ego_id=observation.ego.actor_id,
                sigma_inflation=cfg.sigma_inflation,
            )
            if hypothesis is not None
            else []
        )

        # Build candidate initial seeds (e.g. warm start or multi-side obstacle bypass seeds).
        if warm_start is not None:
            seeds = [np.asarray(warm_start, dtype=np.float64).reshape(minco.num_variables)]
        else:
            seeds = [
                self.build_initial_guess(
                    minco, observation, path_scale, v_target, lateral_offset_m=off
                )
                for off in lateral_seed_offsets_m
            ]

        best_report: SingleScenarioPlanReport | None = None

        for seed_z in seeds:
            def _make_obj(lam: np.ndarray | None, rho: float) -> SingleScenarioObjective:
                return SingleScenarioObjective(
                    minco,
                    self.params,
                    route_polyline=observation.route_polyline,
                    target_speed_mps=v_target,
                    weights=cfg.weights,
                    static_circles=static_circles,
                    dynamic_circles=dynamic_circles,
                    corridor=corridor,
                    obstacle_clearance_m=cfg.obstacle_clearance_m,
                    dynamic_obstacle_clearance_m=cfg.dynamic_obstacle_clearance_m,
                    lane_clearance_m=cfg.lane_clearance_m,
                    ego_num_circles=cfg.ego_num_circles,
                    terminal_position=terminal_position,
                    terminal_speed_mps=terminal_speed_mps,
                    alm_multipliers=lam,
                    alm_rho=rho,
                )

            if cfg.use_alm:
                alm_solver = AugmentedLagrangianSolver(
                    AugmentedLagrangianConfig(
                        outer_iterations=cfg.alm_outer_iterations,
                        initial_rho=cfg.alm_initial_rho,
                        rho_scale=cfg.alm_rho_scale,
                        inner_lbfgs=cfg.lbfgs,
                    )
                )

                def _factory(lam: np.ndarray, rho: float) -> OptimizationProblem:
                    obj = _make_obj(lam, rho)
                    return OptimizationProblem(
                        initial_variables=seed_z,
                        objective_and_gradient=obj,
                        constraint_evaluator=obj.constraint_violations,
                        variable_scales=scales,
                    )

                opt_res = alm_solver.solve(
                    5, _factory, warm_start=seed_z if warm_start is not None else None
                )
            else:
                obj = _make_obj(None, 0.0)
                problem = OptimizationProblem(
                    initial_variables=seed_z,
                    objective_and_gradient=obj,
                    constraint_evaluator=obj.constraint_violations,
                    variable_scales=scales,
                )
                opt_res = SciPyLBFGSBackend(cfg.lbfgs).solve(
                    problem, warm_start=seed_z if warm_start is not None else None
                )

            if opt_res.status == "OPTIMIZATION_TIMEOUT":
                cand = SingleScenarioPlanReport(
                    status=PlannerStatus.OPTIMIZATION_TIMEOUT,
                    trajectory=None,
                    rollout_states=None,
                    rollout_max_pos_error_m=float("inf"),
                    evaluation=None,
                    cost_breakdown=None,
                    optimization_result=opt_res,
                    safety_report=None,
                    decision_variables=opt_res.variables,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    fallback_reason="OPTIMIZATION_TIMEOUT",
                )
                if best_report is None:
                    best_report = cand
                continue

            if opt_res.variables is None or opt_res.status in (
                "INVALID_GRADIENT_OR_OBJECTIVE",
                "INVALID_INITIAL_GUESS",
                "OPTIMIZATION_FAILED",
            ):
                cand = SingleScenarioPlanReport(
                    status=PlannerStatus.OPTIMIZATION_FAILED,
                    trajectory=None,
                    rollout_states=None,
                    rollout_max_pos_error_m=float("inf"),
                    evaluation=None,
                    cost_breakdown=None,
                    optimization_result=opt_res,
                    safety_report=None,
                    decision_variables=None,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    fallback_reason=opt_res.status,
                )
                if best_report is None:
                    best_report = cand
                continue

            # Evaluate pure (non-ALM) objective breakdown & trajectory.
            eval_obj = _make_obj(None, 0.0)
            _, _, breakdown, ev = eval_obj.evaluate_full(opt_res.variables)
            traj = ev.to_ego_trajectory(coordinate_frame=observation.coordinate_frame)

            # Independent Extended Kinematic Bicycle RK4 rollout consistency check!
            dt_step = float(minco.rel_times[1] - minco.rel_times[0])
            x0 = traj.states[0].copy()
            rollout_states = self.bicycle.rollout(
                x0, traj.controls, dt_step, substeps=4, clamp_reverse_speed=True
            )
            rollout_pos_err = float(
                np.max(np.linalg.norm(rollout_states[:, :2] - traj.states[:, :2], axis=-1))
            )

            # Independent SafetyVerifier check (never trusts soft obstacle penalties!).
            safety_rep = self.verifier.verify(
                traj,
                hypotheses=[hypothesis] if hypothesis is not None else (),
                ego_id=observation.ego.actor_id,
                static_obstacles=static_obstacles,
                corridor=corridor,
            )

            if not opt_res.success and opt_res.status != "MAX_ITER_OR_EVAL":
                status = PlannerStatus.OPTIMIZATION_FAILED
                fb = opt_res.status
            elif not safety_rep.accepted:
                status = PlannerStatus.SAFETY_REJECTED
                fb = "; ".join(safety_rep.failure_reasons[:3])
            elif rollout_pos_err > cfg.max_rollout_pos_error_m:
                status = PlannerStatus.SAFETY_REJECTED
                fb = f"rollout_mismatch:{rollout_pos_err:.3f}m>{cfg.max_rollout_pos_error_m:.3f}m"
            else:
                status = PlannerStatus.SUCCESS
                fb = None

            cand = SingleScenarioPlanReport(
                status=status,
                trajectory=traj if status == PlannerStatus.SUCCESS else None,
                rollout_states=rollout_states,
                rollout_max_pos_error_m=rollout_pos_err,
                evaluation=ev,
                cost_breakdown=breakdown,
                optimization_result=opt_res,
                safety_report=safety_rep,
                decision_variables=opt_res.variables.copy(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_reason=fb,
            )

            # Prefer accepted trajectories with lowest objective.
            if best_report is None:
                best_report = cand
            elif cand.status == PlannerStatus.SUCCESS and best_report.status != PlannerStatus.SUCCESS:
                best_report = cand
            elif (
                cand.status == best_report.status
                and cand.cost_breakdown is not None
                and best_report.cost_breakdown is not None
                and cand.cost_breakdown.total < best_report.cost_breakdown.total
            ):
                best_report = cand

        assert best_report is not None
        best_report.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_report
