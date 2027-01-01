"""Explicit safety fallback controller for failed, rejected, or mismatched planning cycles (§10.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from planners.interactive_car.types import ObservationFrame
from planners.interactive_car.vehicle.bicycle_model import wrap_angle
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class FallbackConfig:
    """Configurable emergency/comfort braking and lane-keeping fallback gains."""

    comfort_decel_mps2: float = -2.5
    emergency_decel_mps2: float = -4.5
    emergency_clearance_m: float = 5.0
    lane_kp_lat: float = 0.25
    lane_kp_heading: float = 0.8
    max_fallback_steering_rad: float = 0.35


@dataclass(frozen=True)
class FallbackCommand:
    """Validated fallback control command ``[acceleration, steering_angle]`` with explicit reason."""

    acceleration_mps2: float
    steering_angle_rad: float
    reason: str
    is_emergency: bool

    def as_array(self) -> np.ndarray:
        return np.array([self.acceleration_mps2, self.steering_angle_rad], dtype=np.float64)


class FallbackController:
    """Deterministic lane-keeping deceleration fallback within passenger-car physical bounds.

    Never masquerades as a successful planning cycle; always attaches explicit
    ``reason`` and enforces vehicle acceleration & steering limits.
    """

    def __init__(
        self,
        vehicle_params: PassengerCarParams,
        config: FallbackConfig | None = None,
    ) -> None:
        self.params = vehicle_params
        self.config = config or FallbackConfig()

    def compute(self, observation: ObservationFrame, *, reason: str) -> FallbackCommand:
        cfg = self.config
        ego = observation.ego

        # Check closest valid external actor to choose comfort vs emergency deceleration.
        min_dist = float("inf")
        ego_pos = ego.position
        for actor in observation.valid_actors:
            d = math.hypot(actor.x - ego.x, actor.y - ego.y)
            if d < min_dist:
                min_dist = d
        is_emergency = min_dist <= cfg.emergency_clearance_m

        target_decel = cfg.emergency_decel_mps2 if is_emergency else cfg.comfort_decel_mps2
        if ego.speed <= 0.15:
            accel = 0.0
        else:
            desired_acc = float(
                np.clip(
                    target_decel,
                    self.params.min_acceleration_mps2,
                    self.params.max_acceleration_mps2,
                )
            )
            if not is_emergency:
                # Rate-limit non-emergency fallback acceleration to avoid inducing jerk spikes next cycle.
                max_da = 0.85 * self.params.max_jerk_mps3 * 0.1
                accel = float(
                    np.clip(
                        desired_acc,
                        ego.acceleration - max_da,
                        ego.acceleration + max_da,
                    )
                )
                accel = float(
                    np.clip(
                        accel,
                        self.params.min_acceleration_mps2,
                        self.params.max_acceleration_mps2,
                    )
                )
            else:
                accel = desired_acc

        # Gentle route-keeping steering clamped within safe fallback steering limit.
        steer = 0.0
        poly = observation.route_polyline
        if poly.ndim == 2 and poly.shape[0] >= 2:
            seg_v = np.diff(poly, axis=0)
            seg_len = np.linalg.norm(seg_v, axis=1)
            seg_len_sq = np.maximum(seg_len**2, 1e-12)
            diff = ego_pos[None, :] - poly[:-1]
            t = np.clip(np.sum(diff * seg_v, axis=1) / seg_len_sq, 0.0, 1.0)
            proj = poly[:-1] + t[:, None] * seg_v
            dists = np.linalg.norm(ego_pos[None, :] - proj, axis=1)
            idx = int(np.argmin(dists))
            L_i = max(float(seg_len[idx]), 1e-9)
            tan = seg_v[idx] / L_i
            nrm = np.array([-tan[1], tan[0]], dtype=np.float64)
            lat_err = float(np.dot(ego_pos - proj[idx], nrm))
            route_hdg = math.atan2(float(tan[1]), float(tan[0]))
            hdg_err = float(wrap_angle(route_hdg - ego.heading))
            raw_steer = cfg.lane_kp_heading * hdg_err - cfg.lane_kp_lat * lat_err
            max_s = min(cfg.max_fallback_steering_rad, self.params.max_steering_rad)
            steer = float(np.clip(raw_steer, -max_s, max_s))
            if not is_emergency:
                max_ds = 0.85 * self.params.max_steering_rate_radps * 0.1
                steer = float(np.clip(steer, ego.steering_angle - max_ds, ego.steering_angle + max_ds))

        return FallbackCommand(
            acceleration_mps2=accel,
            steering_angle_rad=steer,
            reason=reason,
            is_emergency=is_emergency,
        )
