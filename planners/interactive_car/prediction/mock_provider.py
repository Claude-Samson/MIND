"""Deterministic neural-network-free PredictionProvider for testing & AIME dev."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from planners.interactive_car.types import (
    ActorObservation,
    ActorPredictedTrajectory,
    ConditionedActorHistory,
    ConfidenceSemantics,
    ContractValidationError,
    CovarianceSemantics,
    HorizonStatus,
    JointInteractionHypothesis,
    PredictionBatch,
    PredictionRequest,
)


@dataclass(frozen=True)
class MockScenarioConfig:
    """Configuration for ``DeterministicMockProvider``."""

    scenario_kind: str = "straight"  # straight | cut_in | crossing | merge_yield | lead_braking | empty
    supports_conditioned: bool = True
    horizon_override_s: float | None = None
    covariance_growth_rate: float = 0.08
    initial_sigma_m: float = 0.15
    provider_name: str = "deterministic_mock_provider"
    provider_version: str = "0.1.0"


ModeBuilderFn = Callable[[PredictionRequest], list[JointInteractionHypothesis]]


class DeterministicMockProvider:
    """Deterministic multi-modal joint interaction predictor without neural nets.

    - Supports zero external actors (ego-only predictions).
    - Skips invalid external actors (never fabricates valid trajectories for ``is_valid=False``).
    - When ``supports_conditioned=False``, rejects conditioned requests cleanly.
    - When ``supports_conditioned=True``, advances start kinematics from
      ``request.conditioned_history`` so recursive branches genuinely reflect
      their conditioned context rather than duplicating root trajectories.
    """

    def __init__(
        self,
        config: MockScenarioConfig | None = None,
        custom_builder: ModeBuilderFn | None = None,
    ) -> None:
        self._config = config or MockScenarioConfig()
        self._custom_builder = custom_builder

    @property
    def supports_conditioned_prediction(self) -> bool:
        return self._config.supports_conditioned

    def predict(self, request: PredictionRequest) -> PredictionBatch:
        if request.is_conditioned and not self._config.supports_conditioned:
            raise ContractValidationError(
                f"{self._config.provider_name} does not support conditioned prediction "
                f"(received branch_context_id={request.branch_context_id!r})"
            )

        if self._config.scenario_kind == "empty":
            return PredictionBatch(
                request_id=request.request_id,
                parent_context_id=request.branch_context_id,
                hypotheses=[],
                supports_conditioned_prediction=self._config.supports_conditioned,
                prediction_latency_ms=0.05,
                provider_name=self._config.provider_name,
                provider_version=self._config.provider_version,
                coordinate_frame=request.coordinate_frame,
                horizon_status=HorizonStatus.EMPTY,
                is_empty_prediction=True,
                warnings=("mock_empty_prediction",),
            )

        if self._custom_builder is not None:
            hypotheses = self._custom_builder(request)
            horizon_s = (
                self._config.horizon_override_s
                if self._config.horizon_override_s is not None
                else request.horizon_s
            )
            horizon_status = (
                HorizonStatus.SHORT_HORIZON
                if horizon_s + 1e-3 < request.horizon_s
                else HorizonStatus.COMPLETE
            )
            return PredictionBatch(
                request_id=request.request_id,
                parent_context_id=request.branch_context_id,
                hypotheses=hypotheses,
                supports_conditioned_prediction=self._config.supports_conditioned,
                prediction_latency_ms=0.1,
                provider_name=self._config.provider_name,
                provider_version=self._config.provider_version,
                coordinate_frame=request.coordinate_frame,
                horizon_status=horizon_status,
                is_empty_prediction=(len(hypotheses) == 0),
            )

        obs = request.observation
        ego_id = obs.ego.actor_id
        start_time = obs.timestamp
        cond_map: dict[str, ConditionedActorHistory] = {}
        if isinstance(request.conditioned_history, dict):
            cond_map = {
                k: v for k, v in request.conditioned_history.items()
                if isinstance(v, ConditionedActorHistory)
            }
            if ego_id in cond_map:
                start_time = float(cond_map[ego_id].timestamps[-1])

        horizon_s = (
            self._config.horizon_override_s
            if self._config.horizon_override_s is not None
            else request.horizon_s
        )
        dt = request.sample_period_s
        n_steps = max(1, int(round(horizon_s / dt)))
        rel_t = np.arange(1, n_steps + 1, dtype=np.float64) * dt
        timestamps = start_time + rel_t
        horizon_status = (
            HorizonStatus.SHORT_HORIZON
            if float(rel_t[-1]) + 1e-3 < request.horizon_s
            else HorizonStatus.COMPLETE
        )

        ego_x, ego_y, ego_vx, ego_vy, ego_h = self._ego_start_state(obs, cond_map)
        valid_exos = obs.valid_actors

        mode_specs = self._mode_specs(self._config.scenario_kind, has_exo=len(valid_exos) > 0)
        context_prefix = f"{request.branch_context_id}:" if request.branch_context_id else ""

        hypotheses: list[JointInteractionHypothesis] = []
        for spec in mode_specs:
            actor_trajs: dict[str, ActorPredictedTrajectory] = {}
            actor_trajs[ego_id] = self._rollout_constant_accel(
                actor_id=ego_id,
                timestamps=timestamps,
                rel_t=rel_t,
                x0=ego_x,
                y0=ego_y,
                vx0=ego_vx,
                vy0=ego_vy,
                heading0=ego_h,
                lon_accel=spec["ego_lon_accel"],
                lat_offset_end=spec["ego_lat_offset"],
                cov_scale=spec["cov_scale"],
                length=obs.ego.length,
                width=obs.ego.width,
            )
            for idx, exo in enumerate(valid_exos):
                ex0, ey0, evx0, evy0, eh0 = self._exo_start_state(exo, cond_map)
                # Apply primary interaction modulation to the closest/first valid exo.
                is_primary = idx == 0
                actor_trajs[exo.actor_id] = self._rollout_constant_accel(
                    actor_id=exo.actor_id,
                    timestamps=timestamps,
                    rel_t=rel_t,
                    x0=ex0,
                    y0=ey0,
                    vx0=evx0,
                    vy0=evy0,
                    heading0=eh0,
                    lon_accel=spec["exo_lon_accel"] if is_primary else 0.0,
                    lat_offset_end=spec["exo_lat_offset"] if is_primary else 0.0,
                    cov_scale=spec["cov_scale"] * (1.2 if is_primary else 0.9),
                    length=exo.length,
                    width=exo.width,
                )
            hypotheses.append(
                JointInteractionHypothesis(
                    mode_id=f"{context_prefix}{spec['name']}",
                    conditional_probability=spec["prob"],
                    actor_trajectories=actor_trajs,
                    interaction_tags=set(spec["tags"]),
                    topology_hint={"scenario_kind": self._config.scenario_kind, "role": spec["name"]},
                    confidence_semantics=ConfidenceSemantics.NORMALIZED_CONDITIONAL,
                    source_id=self._config.provider_name,
                )
            )

        return PredictionBatch(
            request_id=request.request_id,
            parent_context_id=request.branch_context_id,
            hypotheses=hypotheses,
            supports_conditioned_prediction=self._config.supports_conditioned,
            prediction_latency_ms=0.1,
            provider_name=self._config.provider_name,
            provider_version=self._config.provider_version,
            coordinate_frame=request.coordinate_frame,
            horizon_status=horizon_status,
            is_empty_prediction=False,
        )

    def _ego_start_state(
        self,
        obs,
        cond_map: dict[str, ConditionedActorHistory],
    ) -> tuple[float, float, float, float, float]:
        ego = obs.ego
        if ego.actor_id in cond_map:
            hist = cond_map[ego.actor_id]
            x0, y0 = float(hist.positions[-1, 0]), float(hist.positions[-1, 1])
            if hist.velocities is not None:
                vx0, vy0 = float(hist.velocities[-1, 0]), float(hist.velocities[-1, 1])
            elif hist.positions.shape[0] >= 2:
                dt_last = float(hist.timestamps[-1] - hist.timestamps[-2])
                vx0 = float(hist.positions[-1, 0] - hist.positions[-2, 0]) / dt_last
                vy0 = float(hist.positions[-1, 1] - hist.positions[-2, 1]) / dt_last
            else:
                vx0 = ego.speed * math.cos(ego.heading)
                vy0 = ego.speed * math.sin(ego.heading)
            h0 = (
                float(hist.headings[-1])
                if hist.headings is not None
                else (math.atan2(vy0, vx0) if math.hypot(vx0, vy0) > 1e-3 else ego.heading)
            )
            return x0, y0, vx0, vy0, h0
        return (
            ego.x,
            ego.y,
            ego.speed * math.cos(ego.heading),
            ego.speed * math.sin(ego.heading),
            ego.heading,
        )

    def _exo_start_state(
        self,
        exo: ActorObservation,
        cond_map: dict[str, ConditionedActorHistory],
    ) -> tuple[float, float, float, float, float]:
        if exo.actor_id in cond_map:
            hist = cond_map[exo.actor_id]
            x0, y0 = float(hist.positions[-1, 0]), float(hist.positions[-1, 1])
            if hist.velocities is not None:
                vx0, vy0 = float(hist.velocities[-1, 0]), float(hist.velocities[-1, 1])
            elif hist.positions.shape[0] >= 2:
                dt_last = float(hist.timestamps[-1] - hist.timestamps[-2])
                vx0 = float(hist.positions[-1, 0] - hist.positions[-2, 0]) / dt_last
                vy0 = float(hist.positions[-1, 1] - hist.positions[-2, 1]) / dt_last
            else:
                vx0, vy0 = exo.vx, exo.vy
            h0 = (
                float(hist.headings[-1])
                if hist.headings is not None
                else (math.atan2(vy0, vx0) if math.hypot(vx0, vy0) > 1e-3 else exo.heading)
            )
            return x0, y0, vx0, vy0, h0
        return exo.x, exo.y, exo.vx, exo.vy, exo.heading

    def _rollout_constant_accel(
        self,
        *,
        actor_id: str,
        timestamps: np.ndarray,
        rel_t: np.ndarray,
        x0: float,
        y0: float,
        vx0: float,
        vy0: float,
        heading0: float,
        lon_accel: float,
        lat_offset_end: float,
        cov_scale: float,
        length: float | None,
        width: float | None,
    ) -> ActorPredictedTrajectory:
        speed0 = math.hypot(vx0, vy0)
        ux = math.cos(heading0)
        uy = math.sin(heading0)
        nx = -uy
        ny = ux

        # Prevent negative longitudinal reversal during braking rollout.
        v_lon = np.maximum(speed0 + lon_accel * rel_t, 0.0)
        # Trapezoidal integration of longitudinal distance along initial heading.
        dt = np.diff(np.concatenate(([0.0], rel_t)))
        v_prev = np.concatenate(([speed0], v_lon[:-1]))
        s_lon = np.cumsum(0.5 * (v_prev + v_lon) * dt)

        # Smooth cubic lateral profile s_lat(tau) = L * (3 tau^2 - 2 tau^3).
        horizon = float(rel_t[-1])
        tau = rel_t / max(horizon, 1e-6)
        s_lat = lat_offset_end * (3.0 * tau**2 - 2.0 * tau**3)
        v_lat = lat_offset_end * (6.0 * tau - 6.0 * tau**2) / max(horizon, 1e-6)

        px = x0 + s_lon * ux + s_lat * nx
        py = y0 + s_lon * uy + s_lat * ny
        vx = v_lon * ux + v_lat * nx
        vy = v_lon * uy + v_lat * ny

        positions = np.stack([px, py], axis=-1)
        velocities = np.stack([vx, vy], axis=-1)
        speeds = np.hypot(vx, vy)
        headings = np.where(speeds > 1e-3, np.arctan2(vy, vx), heading0)

        sigma = self._config.initial_sigma_m + cov_scale * self._config.covariance_growth_rate * rel_t
        var = sigma**2
        cov = np.zeros((timestamps.shape[0], 2, 2), dtype=np.float64)
        cov[:, 0, 0] = var
        cov[:, 1, 1] = var

        return ActorPredictedTrajectory(
            actor_id=actor_id,
            timestamps=timestamps.copy(),
            positions=positions,
            headings=headings,
            velocities=velocities,
            covariance=cov,
            covariance_semantics=CovarianceSemantics.ISOTROPIC_XY_2X2,
            shape_length=length,
            shape_width=width,
        )

    @staticmethod
    def _mode_specs(scenario_kind: str, *, has_exo: bool) -> list[dict]:
        if not has_exo:
            return [
                {
                    "name": "ego_cruise",
                    "prob": 0.7,
                    "ego_lon_accel": 0.0,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.0,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.0,
                    "tags": {"ego_only", "cruise"},
                },
                {
                    "name": "ego_cautious",
                    "prob": 0.3,
                    "ego_lon_accel": -0.8,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.0,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.1,
                    "tags": {"ego_only", "decel"},
                },
            ]

        presets: dict[str, list[dict]] = {
            "straight": [
                {
                    "name": "keep_lane_nominal",
                    "prob": 0.65,
                    "ego_lon_accel": 0.0,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.0,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.0,
                    "tags": {"keep_lane"},
                },
                {
                    "name": "keep_lane_cautious",
                    "prob": 0.35,
                    "ego_lon_accel": -0.6,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -0.5,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.3,
                    "tags": {"keep_lane", "yield"},
                },
            ],
            "cut_in": [
                {
                    "name": "exo_stay_lane",
                    "prob": 0.55,
                    "ego_lon_accel": 0.0,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.0,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.0,
                    "tags": {"stay_lane"},
                },
                {
                    "name": "exo_cut_in_aggressive",
                    "prob": 0.30,
                    "ego_lon_accel": -1.5,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.4,
                    "exo_lat_offset": -3.2,
                    "cov_scale": 1.8,
                    "tags": {"cut_in", "safety_critical"},
                },
                {
                    "name": "exo_cut_in_yield",
                    "prob": 0.15,
                    "ego_lon_accel": 0.3,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -1.2,
                    "exo_lat_offset": -1.5,
                    "cov_scale": 1.5,
                    "tags": {"cut_in", "yield"},
                },
            ],
            "crossing": [
                {
                    "name": "exo_pass_first",
                    "prob": 0.50,
                    "ego_lon_accel": -1.5,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.5,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.5,
                    "tags": {"crossing", "exo_first", "safety_critical"},
                },
                {
                    "name": "ego_pass_first",
                    "prob": 0.35,
                    "ego_lon_accel": 0.5,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -1.2,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.4,
                    "tags": {"crossing", "ego_first"},
                },
                {
                    "name": "exo_stop_yield",
                    "prob": 0.15,
                    "ego_lon_accel": 0.2,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -2.5,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.2,
                    "tags": {"crossing", "yield"},
                },
            ],
            "merge_yield": [
                {
                    "name": "exo_merge_ahead",
                    "prob": 0.50,
                    "ego_lon_accel": -1.2,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.6,
                    "exo_lat_offset": -3.0,
                    "cov_scale": 1.6,
                    "tags": {"merge", "exo_first", "safety_critical"},
                },
                {
                    "name": "exo_yield_behind",
                    "prob": 0.50,
                    "ego_lon_accel": 0.4,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -1.5,
                    "exo_lat_offset": -2.5,
                    "cov_scale": 1.3,
                    "tags": {"merge", "yield"},
                },
            ],
            "lead_braking": [
                {
                    "name": "lead_cruise",
                    "prob": 0.60,
                    "ego_lon_accel": 0.0,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": 0.0,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.0,
                    "tags": {"car_following"},
                },
                {
                    "name": "lead_hard_brake",
                    "prob": 0.40,
                    "ego_lon_accel": -2.5,
                    "ego_lat_offset": 0.0,
                    "exo_lon_accel": -3.5,
                    "exo_lat_offset": 0.0,
                    "cov_scale": 1.9,
                    "tags": {"lead_braking", "safety_critical"},
                },
            ],
        }
        if scenario_kind not in presets:
            raise ContractValidationError(f"Unknown mock scenario_kind '{scenario_kind}'")
        return presets[scenario_kind]
