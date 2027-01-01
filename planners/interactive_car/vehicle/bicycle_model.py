"""Extended Kinematic Bicycle model with RK4 integration and analytical Jacobians.

State vector (dim 6):   x = [px, py, v, psi, a, delta]
Control vector (dim 2): u = [jerk, steering_rate]
"""

from __future__ import annotations

import math

import numpy as np

from planners.interactive_car.types import ContractValidationError
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams

STATE_DIM = 6
ACTION_DIM = 2


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into ``[-pi, pi]``."""
    wrapped = np.arctan2(np.sin(angle), np.cos(angle))
    return float(wrapped) if np.ndim(angle) == 0 else wrapped


class ExtendedKinematicBicycle:
    """Passenger-car extended kinematic bicycle model.

    Continuous ODE:
        dp_x / dt   = v * cos(psi)
        dp_y / dt   = v * sin(psi)
        dv / dt     = a
        dpsi / dt   = (v / L) * tan(delta)
        da / dt     = jerk
        ddelta / dt = steering_rate
    """

    def __init__(self, params: PassengerCarParams) -> None:
        if not isinstance(params, PassengerCarParams):
            raise ContractValidationError("params must be PassengerCarParams")
        self.params = params

    def continuous_dynamics(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Evaluate continuous state derivative ``f(x, u)``."""
        x = np.asarray(state, dtype=np.float64).reshape(STATE_DIM)
        u = np.asarray(control, dtype=np.float64).reshape(ACTION_DIM)
        v = x[2]
        psi = x[3]
        a = x[4]
        delta = x[5]
        jerk = u[0]
        steering_rate = u[1]

        return np.array(
            [
                v * math.cos(psi),
                v * math.sin(psi),
                a,
                (v / self.params.wheelbase_m) * math.tan(delta),
                jerk,
                steering_rate,
            ],
            dtype=np.float64,
        )

    def linearize_continuous(
        self,
        state: np.ndarray,
        control: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical continuous-time Jacobians ``(df/dx, df/du)``."""
        x = np.asarray(state, dtype=np.float64).reshape(STATE_DIM)
        _ = np.asarray(control, dtype=np.float64).reshape(ACTION_DIM)
        v = x[2]
        psi = x[3]
        delta = x[5]
        L = self.params.wheelbase_m

        c_psi = math.cos(psi)
        s_psi = math.sin(psi)
        tan_d = math.tan(delta)
        cos_d = math.cos(delta)
        sec2_d = 1.0 / max(cos_d * cos_d, 1e-12)

        A = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        A[0, 2] = c_psi
        A[0, 3] = -v * s_psi
        A[1, 2] = s_psi
        A[1, 3] = v * c_psi
        A[2, 4] = 1.0
        A[3, 2] = tan_d / L
        A[3, 5] = (v / L) * sec2_d

        B = np.zeros((STATE_DIM, ACTION_DIM), dtype=np.float64)
        B[4, 0] = 1.0
        B[5, 1] = 1.0
        return A, B

    def _rk4_step_raw(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.continuous_dynamics(x, u)
        k2 = self.continuous_dynamics(x + 0.5 * dt * k1, u)
        k3 = self.continuous_dynamics(x + 0.5 * dt * k2, u)
        k4 = self.continuous_dynamics(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def propagate_rk4(
        self,
        state: np.ndarray,
        control: np.ndarray,
        dt: float,
        *,
        substeps: int = 1,
        wrap_heading: bool = True,
        clamp_reverse_speed: bool = False,
    ) -> np.ndarray:
        """Advance state by ``dt`` seconds using classical 4th-order Runge-Kutta."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ContractValidationError(f"dt must be finite and > 0, got {dt}")
        if substeps < 1:
            raise ContractValidationError(f"substeps must be >= 1, got {substeps}")
        x = np.asarray(state, dtype=np.float64).reshape(STATE_DIM).copy()
        u = np.asarray(control, dtype=np.float64).reshape(ACTION_DIM)
        h = float(dt) / int(substeps)
        for _ in range(int(substeps)):
            x = self._rk4_step_raw(x, u, h)
            if clamp_reverse_speed and x[2] < 0.0:
                x[2] = 0.0
                if x[4] < 0.0:
                    x[4] = 0.0
        if wrap_heading:
            x[3] = wrap_angle(x[3])
        return x

    def linearize_rk4(
        self,
        state: np.ndarray,
        control: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical discrete-time Jacobians ``(d x_{k+1}/dx_k, d x_{k+1}/du_k)`` for RK4."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ContractValidationError(f"dt must be finite and > 0, got {dt}")
        x = np.asarray(state, dtype=np.float64).reshape(STATE_DIM)
        u = np.asarray(control, dtype=np.float64).reshape(ACTION_DIM)
        I = np.eye(STATE_DIM, dtype=np.float64)

        # Stage 1
        k1 = self.continuous_dynamics(x, u)
        A1, B1 = self.linearize_continuous(x, u)
        dk1_dx = A1
        dk1_du = B1

        # Stage 2
        x2 = x + 0.5 * dt * k1
        k2 = self.continuous_dynamics(x2, u)
        A2, B2 = self.linearize_continuous(x2, u)
        dk2_dx = A2 @ (I + 0.5 * dt * dk1_dx)
        dk2_du = A2 @ (0.5 * dt * dk1_du) + B2

        # Stage 3
        x3 = x + 0.5 * dt * k2
        k3 = self.continuous_dynamics(x3, u)
        A3, B3 = self.linearize_continuous(x3, u)
        dk3_dx = A3 @ (I + 0.5 * dt * dk2_dx)
        dk3_du = A3 @ (0.5 * dt * dk2_du) + B3

        # Stage 4
        x4 = x + dt * k3
        A4, B4 = self.linearize_continuous(x4, u)
        dk4_dx = A4 @ (I + dt * dk3_dx)
        dk4_du = A4 @ (dt * dk3_du) + B4

        A_d = I + (dt / 6.0) * (dk1_dx + 2.0 * dk2_dx + 2.0 * dk3_dx + dk4_dx)
        B_d = (dt / 6.0) * (dk1_du + 2.0 * dk2_du + 2.0 * dk3_du + dk4_du)
        return A_d, B_d

    def rollout(
        self,
        x0: np.ndarray,
        controls: np.ndarray,
        dt: float,
        *,
        substeps: int = 1,
        wrap_heading: bool = True,
        clamp_reverse_speed: bool = False,
    ) -> np.ndarray:
        """Roll out state sequence of shape ``[N+1, 6]`` from ``x0`` and controls ``[N, 2]``."""
        u_seq = np.asarray(controls, dtype=np.float64)
        if u_seq.ndim != 2 or u_seq.shape[1] != ACTION_DIM:
            raise ContractValidationError(
                f"controls must have shape [N, {ACTION_DIM}], got {u_seq.shape}"
            )
        n = u_seq.shape[0]
        states = np.zeros((n + 1, STATE_DIM), dtype=np.float64)
        states[0] = np.asarray(x0, dtype=np.float64).reshape(STATE_DIM)
        if wrap_heading:
            states[0, 3] = wrap_angle(states[0, 3])
        for i in range(n):
            states[i + 1] = self.propagate_rk4(
                states[i],
                u_seq[i],
                dt,
                substeps=substeps,
                wrap_heading=wrap_heading,
                clamp_reverse_speed=clamp_reverse_speed,
            )
        return states

    def curvature_from_steering(self, steering_rad: float | np.ndarray) -> float | np.ndarray:
        val = np.tan(steering_rad) / self.params.wheelbase_m
        return float(val) if np.ndim(steering_rad) == 0 else val

    def steering_from_curvature(self, curvature_inv_m: float | np.ndarray) -> float | np.ndarray:
        val = np.arctan(self.params.wheelbase_m * curvature_inv_m)
        return float(val) if np.ndim(curvature_inv_m) == 0 else val

    def lateral_acceleration(
        self,
        speed_mps: float | np.ndarray,
        steering_rad: float | np.ndarray,
    ) -> float | np.ndarray:
        kappa = self.curvature_from_steering(steering_rad)
        val = (speed_mps**2) * kappa
        return float(val) if np.ndim(val) == 0 else val
