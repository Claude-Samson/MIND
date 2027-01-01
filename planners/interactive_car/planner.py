"""Top-level InteractiveCarPlanner wiring Prediction -> AIME -> Tree-MINCO -> SafetyVerifier -> Execution."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Sequence

from planners.interactive_car.aime import (
    AIMEConfig,
    AIMEExplorer,
    ExplorationReport,
)
from planners.interactive_car.execution import (
    ControlCommand,
    FallbackCommand,
    FallbackConfig,
    FallbackController,
    RecedingHorizonConfig,
    RecedingHorizonExecutor,
)
from planners.interactive_car.optimization import LBFGSConfig, ObjectiveWeights
from planners.interactive_car.prediction import PredictionProvider
from planners.interactive_car.safety import (
    DrivableCorridor,
    EgoTrajectory,
    StaticObstacle,
    VerifierConfig,
)
from planners.interactive_car.trajectory.tree_problem import (
    TreeMINCOPlanReport,
    TreeMINCOPlanner,
    TreeMINCOPlannerConfig,
    TreeRiskConfig,
)
from planners.interactive_car.types import (
    ContractValidationError,
    ObservationFrame,
    PlannerResult,
    PlannerStatus,
)
from planners.interactive_car.vehicle import PassengerCarParams


@dataclass(frozen=True)
class InteractiveCarPlannerConfig:
    """Unified configuration for ``InteractiveCarPlanner``."""

    vehicle: PassengerCarParams = field(default_factory=PassengerCarParams)
    aime: AIMEConfig = field(default_factory=lambda: AIMEConfig.interaction_aware(horizon_s=4.0))
    tree_minco: TreeMINCOPlannerConfig = field(default_factory=TreeMINCOPlannerConfig)
    execution: RecedingHorizonConfig = field(default_factory=RecedingHorizonConfig)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    default_corridor_half_width_m: float = 3.5
    use_warm_start: bool = True

    @classmethod
    def from_json(cls, planner_json_path: str | Path) -> "InteractiveCarPlannerConfig":
        p_path = Path(planner_json_path)
        with open(p_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        base_dir = p_path.parent
        veh_path = raw.get("vehicle_config", "vehicle.json")
        vehicle = PassengerCarParams.from_json(
            Path(veh_path) if Path(veh_path).is_absolute() else base_dir / veh_path
        )

        aime_path = raw.get("aime_config", "aime.json")
        aime_file = Path(aime_path) if Path(aime_path).is_absolute() else base_dir / aime_path
        with open(aime_file, "r", encoding="utf-8") as f:
            aime_raw = json.load(f)

        horizon_s = float(aime_raw.get("horizon_s", raw.get("horizon_s", 4.0)))
        sample_period_s = float(aime_raw.get("sample_period_s", 0.1))
        mode = str(aime_raw.get("mode", "interaction_aware"))
        if mode == "interaction_aware":
            aime_cfg = AIMEConfig.interaction_aware(
                horizon_s=horizon_s,
                sample_period_s=sample_period_s,
                max_depth=int(aime_raw.get("max_depth", 2)),
                max_total_nodes=int(aime_raw.get("max_total_nodes", 32)),
                max_leaf_nodes=int(aime_raw.get("max_leaf_nodes", 8)),
                max_prediction_calls=int(aime_raw.get("max_prediction_calls", 16)),
                time_budget_ms=aime_raw.get("time_budget_ms"),
            )
        else:
            aime_cfg = AIMEConfig.strict(
                horizon_s=horizon_s,
                sample_period_s=sample_period_s,
                max_depth=int(aime_raw.get("max_depth", 2)),
                max_total_nodes=int(aime_raw.get("max_total_nodes", 32)),
                max_leaf_nodes=int(aime_raw.get("max_leaf_nodes", 8)),
                max_prediction_calls=int(aime_raw.get("max_prediction_calls", 16)),
                time_budget_ms=aime_raw.get("time_budget_ms"),
            )

        opt_path = raw.get("optimizer_config", "optimizer.json")
        opt_file = Path(opt_path) if Path(opt_path).is_absolute() else base_dir / opt_path
        with open(opt_file, "r", encoding="utf-8") as f:
            opt_raw = json.load(f)
        w = dict(opt_raw.get("weights", {}))
        w.update(raw.get("weights", {}))
        risk_raw = raw.get("risk", {})
        ver_raw = raw.get("verifier", {})

        tree_cfg = TreeMINCOPlannerConfig(
            horizon_s=horizon_s,
            num_path_pieces_per_edge=int(raw.get("num_path_pieces_per_edge", 2)),
            num_time_pieces_per_edge=int(raw.get("num_time_pieces_per_edge", 2)),
            samples_per_second=float(raw.get("samples_per_second", 8.0)),
            weights=ObjectiveWeights(
                ref=float(w.get("ref", 1.5)),
                progress=float(w.get("progress", 2.0)),
                geom_smooth=float(w.get("geom_smooth", 0.02)),
                comfort_accel=float(w.get("comfort_accel", 0.4)),
                comfort_lat_accel=float(w.get("comfort_lat_accel", 0.8)),
                comfort_jerk=float(w.get("comfort_jerk", 0.2)),
                comfort_steer_rate=float(w.get("comfort_steer_rate", 1.5)),
                obstacle=float(w.get("obstacle", 150.0)),
                lane=float(w.get("lane", 120.0)),
                terminal=float(w.get("terminal", 2.0)),
                kinematic_bounds=float(w.get("kinematic_bounds", 100.0)),
            ),
            risk=TreeRiskConfig(
                cvar_alpha=float(risk_raw.get("cvar_alpha", 0.8)),
                lambda_risk=float(risk_raw.get("lambda_risk", 1.0)),
                cvar_smooth_beta=float(risk_raw.get("cvar_smooth_beta", 8.0)),
                scenario_feasibility_barrier_weight=float(
                    risk_raw.get("scenario_feasibility_barrier_weight", 0.6)
                ),
                residual_speed_risk_weight=float(risk_raw.get("residual_speed_risk_weight", 0.25)),
                default_shared_prefix_s=float(risk_raw.get("default_shared_prefix_s", 1.2)),
            ),
            lbfgs=LBFGSConfig(
                max_iterations=int(raw.get("max_iterations", opt_raw.get("max_iterations", 100))),
                max_evaluations=int(raw.get("max_evaluations", opt_raw.get("max_evaluations", 200))),
                ftol=float(raw.get("ftol", opt_raw.get("ftol", 1e-6))),
                gtol=float(raw.get("gtol", opt_raw.get("gtol", 1e-4))),
                timeout_ms=float(raw.get("timeout_ms", opt_raw.get("timeout_ms", 1000.0))),
            ),
            verifier=VerifierConfig(
                min_obstacle_clearance_m=float(ver_raw.get("min_obstacle_clearance_m", 0.25)),
                min_lane_clearance_m=float(ver_raw.get("min_lane_clearance_m", 0.0)),
                min_ttc_s=float(ver_raw.get("min_ttc_s", 1.0)),
            ),
            dynamic_obstacle_clearance_m=float(raw.get("dynamic_obstacle_clearance_m", 3.6)),
            max_rollout_pos_error_m=float(raw.get("max_rollout_pos_error_m", 0.8)),
            alm_max_outer_iterations=int(raw.get("alm_max_outer_iterations", 2)),
            alm_initial_rho=float(raw.get("alm_initial_rho", 600.0)),
            alm_rho_scale=float(raw.get("alm_rho_scale", 3.0)),
            alm_max_rho=float(raw.get("alm_max_rho", 50000.0)),
            alm_polish_max_iterations=int(raw.get("alm_polish_max_iterations", 60)),
        )

        return cls(
            vehicle=vehicle,
            aime=aime_cfg,
            tree_minco=tree_cfg,
            default_corridor_half_width_m=float(raw.get("default_corridor_half_width_m", 3.5)),
            use_warm_start=bool(raw.get("use_warm_start", True)),
        )


@dataclass
class CycleOutput:
    """Rich cycle output combining standardized ``PlannerResult`` with executable command."""

    result: PlannerResult
    control: ControlCommand
    used_fallback: bool
    aime_report: ExplorationReport | None
    tree_report: TreeMINCOPlanReport | None
    fallback_command: FallbackCommand | None = None
    consistency_warning: str | None = None


class InteractiveCarPlanner:
    """Decoupled passenger-car interactive planner (AIME + Tree-MINCO + L-BFGS + SafetyVerifier)."""

    def __init__(
        self,
        config: InteractiveCarPlannerConfig,
        prediction_provider: PredictionProvider,
    ) -> None:
        self.config = config
        self.prediction_provider = prediction_provider
        self.aime = AIMEExplorer(config.aime, vehicle_params=config.vehicle)
        self.tree_planner = TreeMINCOPlanner(config.vehicle, config.tree_minco)
        self.executor = RecedingHorizonExecutor(config.vehicle, config.execution)
        self.fallback_ctrl = FallbackController(config.vehicle, config.fallback)

        self._last_observation: ObservationFrame | None = None
        self._last_tree_report: TreeMINCOPlanReport | None = None
        self._last_shared_prefix: EgoTrajectory | None = None
        self._prefix_reuse_streak: int = 0
        self._max_prefix_reuse_streak: int = 3
        self._cycle_count: int = 0

    def reset(self) -> None:
        self._last_observation = None
        self._last_tree_report = None
        self._last_shared_prefix = None
        self._prefix_reuse_streak = 0
        self._cycle_count = 0

    def update_observation(self, observation: ObservationFrame) -> None:
        self._last_observation = observation

    def plan_cycle(
        self,
        observation: ObservationFrame,
        *,
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
    ) -> CycleOutput:
        """Run one complete receding-horizon cycle and return both ``PlannerResult`` and control."""
        t0 = time.perf_counter()
        self._cycle_count += 1
        self._last_observation = observation

        # 1. Check consistency with previous cycle's shared prefix (invalidate warm start on branch mismatch!).
        consistent, consistency_warn = self.executor.check_previous_plan_consistency(
            observation, self._last_shared_prefix
        )
        prev_for_warm = (
            self._last_tree_report if (self.config.use_warm_start and consistent) else None
        )

        # 2. Build drivable corridor if route polyline is present and none was explicitly supplied.
        eff_corridor = corridor
        if eff_corridor is None and observation.route_polyline.shape[0] >= 2:
            hw = self.config.default_corridor_half_width_m
            eff_corridor = DrivableCorridor(
                centerline=observation.route_polyline,
                half_width_left_m=hw,
                half_width_right_m=hw,
            )

        # 3. Explore interaction modalities via decoupled AIME.
        try:
            aime_rep = self.aime.explore(
                observation,
                self.prediction_provider,
                request_prefix=f"cycle_{self._cycle_count:04d}",
            )
        except ContractValidationError as exc:
            return self._make_fallback_output(
                observation,
                status=PlannerStatus.INVALID_INPUT,
                reason=f"prediction_or_input_invalid:{exc}",
                t0=t0,
                aime_rep=None,
                tree_rep=None,
                consistency_warn=consistency_warn,
            )

        if aime_rep.status != PlannerStatus.SUCCESS:
            return self._make_fallback_output(
                observation,
                status=aime_rep.status,
                reason=f"aime_{aime_rep.status.value.lower()}",
                t0=t0,
                aime_rep=aime_rep,
                tree_rep=None,
                consistency_warn=consistency_warn,
            )

        # 4. Solve shared-prefix Tree-MINCO + independent per-scenario SafetyVerifier.
        tree_rep = self.tree_planner.plan(
            observation,
            aime_rep.tree,
            static_obstacles=static_obstacles,
            corridor=eff_corridor,
            target_speed_mps=observation.target_speed_mps,
            previous_report=prev_for_warm,
        )

        if tree_rep.status != PlannerStatus.SUCCESS or tree_rep.shared_prefix_trajectory is None:
            return self._make_fallback_output(
                observation,
                status=tree_rep.status,
                reason=tree_rep.fallback_reason or tree_rep.status.value,
                t0=t0,
                aime_rep=aime_rep,
                tree_rep=tree_rep,
                consistency_warn=consistency_warn,
                consistent=consistent,
                static_obstacles=static_obstacles,
                corridor=eff_corridor,
            )

        # 5. Extract short-horizon control from the verified shared prefix (§8.7).
        ctrl = self.executor.extract_control(observation, tree_rep.shared_prefix_trajectory)
        self._last_tree_report = tree_rep
        self._last_shared_prefix = tree_rep.shared_prefix_trajectory
        self._prefix_reuse_streak = 0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = PlannerResult(
            status=PlannerStatus.SUCCESS,
            selected_trajectory=tree_rep.shared_prefix_trajectory,
            scenario_tree=aime_rep.tree,
            optimization_report=tree_rep.optimization_result,
            safety_report=tree_rep.scenario_safety_reports,
            planning_latency_ms=elapsed_ms,
            fallback_reason=None,
        )
        return CycleOutput(
            result=result,
            control=ctrl,
            used_fallback=False,
            aime_report=aime_rep,
            tree_report=tree_rep,
            fallback_command=None,
            consistency_warning=consistency_warn,
        )

    def plan(
        self,
        observation: ObservationFrame,
        *,
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
    ) -> PlannerResult:
        """Standard §10.1 entry returning ``PlannerResult``."""
        return self.plan_cycle(
            observation, static_obstacles=static_obstacles, corridor=corridor
        ).result

    def _make_fallback_output(
        self,
        observation: ObservationFrame,
        *,
        status: PlannerStatus,
        reason: str,
        t0: float,
        aime_rep: ExplorationReport | None,
        tree_rep: TreeMINCOPlanReport | None,
        consistency_warn: str | None,
        consistent: bool = False,
        static_obstacles: Sequence[StaticObstacle] = (),
        corridor: DrivableCorridor | None = None,
    ) -> CycleOutput:
        # Tier-1 fallback: if a previously verified shared prefix still has valid remaining
        # horizon AND passes independent SafetyVerifier against the CURRENT cycle's ScenarioTree,
        # track it smoothly instead of inducing an abrupt braking shock (still logged as fallback).
        if (
            consistent
            and self._last_shared_prefix is not None
            and self._prefix_reuse_streak < self._max_prefix_reuse_streak
            and aime_rep is not None
            and aime_rep.status == PlannerStatus.SUCCESS
            and aime_rep.tree is not None
        ):
            rem_traj = self.executor.slice_remaining_trajectory(
                self._last_shared_prefix, observation.timestamp, min_remaining_s=0.25
            )
            if rem_traj is not None:
                recheck = self.tree_planner.verifier.verify(
                    rem_traj,
                    scenario_tree=aime_rep.tree,
                    ego_id=observation.ego.actor_id,
                    static_obstacles=static_obstacles,
                    corridor=corridor,
                )
                if recheck.accepted:
                    self._prefix_reuse_streak += 1
                    ctrl = self.executor.extract_control(
                        observation, rem_traj, source="verified_prefix_reuse"
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    tier1_reason = f"tier1_verified_prefix_reuse:{reason}"
                    result = PlannerResult(
                        status=status,
                        selected_trajectory=None,
                        scenario_tree=aime_rep.tree,
                        optimization_report=tree_rep.optimization_result if tree_rep is not None else None,
                        safety_report=tree_rep.scenario_safety_reports if tree_rep is not None else None,
                        planning_latency_ms=elapsed_ms,
                        fallback_reason=tier1_reason,
                    )
                    return CycleOutput(
                        result=result,
                        control=ctrl,
                        used_fallback=True,
                        aime_report=aime_rep,
                        tree_report=tree_rep,
                        fallback_command=None,
                        consistency_warning=consistency_warn,
                    )

        # Tier-2 fallback: invalidate cached prefix and execute explicit braking/lane-keeping fallback.
        self._last_shared_prefix = None
        self._prefix_reuse_streak = 0
        fb = self.fallback_ctrl.compute(observation, reason=reason)
        ctrl = ControlCommand(
            acceleration_mps2=fb.acceleration_mps2,
            steering_angle_rad=fb.steering_angle_rad,
            target_timestamp_s=observation.timestamp + self.config.execution.lookahead_dt_s,
            source="fallback",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = PlannerResult(
            status=status,
            selected_trajectory=None,
            scenario_tree=aime_rep.tree if aime_rep is not None else None,
            optimization_report=tree_rep.optimization_result if tree_rep is not None else None,
            safety_report=tree_rep.scenario_safety_reports if tree_rep is not None else None,
            planning_latency_ms=elapsed_ms,
            fallback_reason=reason,
        )
        return CycleOutput(
            result=result,
            control=ctrl,
            used_fallback=True,
            aime_report=aime_rep,
            tree_report=tree_rep,
            fallback_command=fb,
            consistency_warning=consistency_warn,
        )
