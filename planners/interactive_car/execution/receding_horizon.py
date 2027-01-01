"""Receding-horizon short-prefix control extractor and branch-consistency monitor (§8.7)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from planners.interactive_car.safety.verifier import EgoTrajectory
from planners.interactive_car.types import ObservationFrame
from planners.interactive_car.vehicle.bicycle_model import wrap_angle
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class RecedingHorizonConfig:
    """Short-horizon control extraction & state-tracking feedback gains."""

    lookahead_dt_s: float = 0.1
    max_tracking_pos_error_m: float = 2.0
    max_tracking_speed_error_mps: float = 3.0
    kp_speed: float = 0.4
    kp_lat: float = 0.20
    kp_heading: float = 0.60


@dataclass(frozen=True)
class ControlCommand:
    """Executable vehicle control ``[acceleration, steering_angle]`` extracted from shared prefix."""

    acceleration_mps2: float
    steering_angle_rad: float
    target_timestamp_s: float
    source: str  # "shared_prefix" | "fallback"

    def as_array(self) -> np.ndarray:
        return np.array([self.acceleration_mps2, self.steering_angle_rad], dtype=np.float64)


class RecedingHorizonExecutor:
    """Extracts short-horizon ``[a, delta]`` control from the verified shared prefix (§8.7).

    Does NOT claim L-BFGS outputs a feedback gain matrix; applies a lightweight,
    explicitly bounded feedforward + tracking correction and detects state/branch
    divergence between consecutive cycles.
    """

    def __init__(
        self,
        vehicle_params: PassengerCarParams,
        config: RecedingHorizonConfig | None = None,
    ) -> None:
        self.params = vehicle_params
        self.config = config or RecedingHorizonConfig()

    def check_previous_plan_consistency(
        self,
        observation: ObservationFrame,
        previous_prefix: EgoTrajectory | None,
    ) -> tuple[bool, str | None]:
        """Verify whether current ego observation remains consistent with previous shared prefix."""
        if previous_prefix is None or previous_prefix.timestamps.shape[0] < 2:
            return True, None
        t = observation.timestamp
        ts = previous_prefix.timestamps
        if t < float(ts[0]) - 1e-3 or t > float(ts[-1]) + 1e-3:
            return False, "previous_prefix_expired"

        st = previous_prefix.states
        px = float(np.interp(t, ts, st[:, 0]))
        py = float(np.interp(t, ts, st[:, 1]))
        pv = float(np.interp(t, ts, st[:, 2]))
        pos_err = math.hypot(observation.ego.x - px, observation.ego.y - py)
        spd_err = abs(observation.ego.speed - pv)
        if pos_err > self.config.max_tracking_pos_error_m:
            return False, f"branch_or_tracking_pos_mismatch:{pos_err:.2f}m"
        if spd_err > self.config.max_tracking_speed_error_mps:
            return False, f"branch_or_tracking_speed_mismatch:{spd_err:.2f}mps"
        return True, None

    def extract_control(
        self,
        observation: ObservationFrame,
        shared_prefix: EgoTrajectory,
    ) -> ControlCommand:
        """Sample feedforward ``(a, delta)`` at ``t0 + lookahead_dt_s`` with bounded tracking correction."""
        cfg = self.config
        ts = shared_prefix.timestamps
        st = shared_prefix.states
        t_query = min(float(ts[-1]), observation.timestamp + cfg.lookahead_dt_s)

        ref_x = float(np.interp(t_query, ts, st[:, 0]))
        ref_y = float(np.interp(t_query, ts, st[:, 1]))
        ref_v = float(np.interp(t_query, ts, st[:, 2]))
        ref_psi = float(wrap_angle(float(np.interp(t_query, ts, np.unwrap(st[:, 3])))))
        ref_a = float(np.interp(t_query, ts, st[:, 4]))
        ref_delta = float(np.interp(t_query, ts, st[:, 5]))

        # Lightweight bounded tracking feedback around the feedforward shared prefix.
        ego = observation.ego
        # Compare current ego against t0 point (or small feedback toward ref).
        cur_ref_x = float(np.interp(observation.timestamp, ts, st[:, 0]))
        cur_ref_y = float(np.interp(observation.timestamp, ts, st[:, 1]))
        cur_ref_v = float(np.interp(observation.timestamp, ts, st[:, 2]))
        cur_ref_psi = float(wrap_angle(float(np.interp(observation.timestamp, ts, np.unwrap(st[:, 3])))))

        dx = ego.x - cur_ref_x
        dy = ego.y - cur_ref_y
        lat_err = -math.sin(cur_ref_psi) * dx + math.cos(cur_ref_psi) * dy
        hdg_err = float(wrap_angle(cur_ref_psi - ego.heading))

        accel = float(
            np.clip(
                ref_a + cfg.kp_speed * (cur_ref_v - ego.speed),
                self.params.min_acceleration_mps2,
                self.params.max_acceleration_mps2,
            )
        )
        if ego.speed <= 0.1 and accel < 0.0:
            accel = 0.0

        steer = float(
            np.clip(
                ref_delta + cfg.kp_heading * hdg_err - cfg.kp_lat * lat_err,
                -self.params.max_steering_rad,
                self.params.max_steering_rad,
            )
        )
        return ControlCommand(
            acceleration_mps2=accel,
            steering_angle_rad=steer,
            target_timestamp_s=t_query,
            source="shared_prefix",
        )
