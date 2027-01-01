"""State and control feasibility checks for passenger-car trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planners.interactive_car.types import ContractValidationError
from planners.interactive_car.vehicle.bicycle_model import ACTION_DIM, STATE_DIM
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class ConstraintViolationReport:
    """Maximum kinematic/dynamic constraint violations along a trajectory."""

    is_feasible: bool
    max_speed_violation: float
    max_acceleration_violation: float
    max_steering_violation: float
    max_steering_rate_violation: float
    max_jerk_violation: float
    max_lateral_acceleration_violation: float
    max_curvature_consistency_error: float
    reasons: tuple[str, ...] = ()


def check_state_control_constraints(
    states: np.ndarray,
    params: PassengerCarParams,
    *,
    controls: np.ndarray | None = None,
    dt: float | None = None,
    curvatures: np.ndarray | None = None,
    tol: float = 1e-6,
) -> ConstraintViolationReport:
    """Independently check all design-doc §5.4 passenger-car state & control bounds."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != STATE_DIM or x.shape[0] == 0:
        raise ContractValidationError(f"states must have shape [T, {STATE_DIM}], got {x.shape}")
    if not np.isfinite(x).all():
        raise ContractValidationError("states contains NaN or Inf")

    v = x[:, 2]
    a = x[:, 4]
    delta = x[:, 5]

    speed_viol = float(max(np.max(np.maximum(0.0, -v)), np.max(np.maximum(0.0, v - params.max_speed_mps))))
    accel_viol = float(
        max(
            np.max(np.maximum(0.0, params.min_acceleration_mps2 - a)),
            np.max(np.maximum(0.0, a - params.max_acceleration_mps2)),
        )
    )
    steer_viol = float(np.max(np.maximum(0.0, np.abs(delta) - params.max_steering_rad)))

    kappa_from_delta = np.tan(delta) / params.wheelbase_m
    lat_acc = (v**2) * np.abs(kappa_from_delta)
    lat_acc_viol = float(np.max(np.maximum(0.0, lat_acc - params.max_lateral_acceleration_mps2)))

    if curvatures is not None:
        k_arr = np.asarray(curvatures, dtype=np.float64).reshape(-1)
        if k_arr.shape[0] != x.shape[0]:
            raise ContractValidationError("curvatures length must match states length")
        delta_from_k = np.arctan(params.wheelbase_m * k_arr)
        curv_consistency_err = float(np.max(np.abs(delta - delta_from_k)))
    else:
        curv_consistency_err = 0.0

    jerk_viol = 0.0
    steer_rate_viol = 0.0
    if controls is not None:
        u = np.asarray(controls, dtype=np.float64)
        if u.ndim != 2 or u.shape[1] != ACTION_DIM:
            raise ContractValidationError(f"controls must have shape [N, {ACTION_DIM}], got {u.shape}")
        if u.size > 0:
            if not np.isfinite(u).all():
                raise ContractValidationError("controls contains NaN or Inf")
            jerk_viol = float(np.max(np.maximum(0.0, np.abs(u[:, 0]) - params.max_jerk_mps3)))
            steer_rate_viol = float(
                np.max(np.maximum(0.0, np.abs(u[:, 1]) - params.max_steering_rate_radps))
            )
    elif dt is not None and x.shape[0] >= 2:
        if dt <= 0.0:
            raise ContractValidationError(f"dt must be > 0, got {dt}")
        jerk_fd = np.diff(a) / dt
        sr_fd = np.diff(delta) / dt
        jerk_viol = float(np.max(np.maximum(0.0, np.abs(jerk_fd) - params.max_jerk_mps3)))
        steer_rate_viol = float(
            np.max(np.maximum(0.0, np.abs(sr_fd) - params.max_steering_rate_radps))
        )

    reasons: list[str] = []
    if speed_viol > tol:
        reasons.append(f"speed_violation:{speed_viol:.4f}")
    if accel_viol > tol:
        reasons.append(f"acceleration_violation:{accel_viol:.4f}")
    if steer_viol > tol:
        reasons.append(f"steering_violation:{steer_viol:.4f}")
    if steer_rate_viol > tol:
        reasons.append(f"steering_rate_violation:{steer_rate_viol:.4f}")
    if jerk_viol > tol:
        reasons.append(f"jerk_violation:{jerk_viol:.4f}")
    if lat_acc_viol > tol:
        reasons.append(f"lateral_acceleration_violation:{lat_acc_viol:.4f}")
    if curv_consistency_err > 1e-3:
        reasons.append(f"curvature_steering_mismatch:{curv_consistency_err:.4f}")

    return ConstraintViolationReport(
        is_feasible=(len(reasons) == 0),
        max_speed_violation=speed_viol,
        max_acceleration_violation=accel_viol,
        max_steering_violation=steer_viol,
        max_steering_rate_violation=steer_rate_viol,
        max_jerk_violation=jerk_viol,
        max_lateral_acceleration_violation=lat_acc_viol,
        max_curvature_consistency_error=curv_consistency_err,
        reasons=tuple(reasons),
    )
