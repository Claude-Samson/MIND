"""Path-Time MINCO parameterization with exact composite real-time kinematics and adjoints.

Separates:
1. Spatial path p(s) in R^2, s in [0, 1] (quintic MINCO);
2. Monotonic time law s(t) in [0, 1], t in [0, T] (quintic MINCO).

Explicitly distinguishes geometric path smoothness ``int ||p'''(s)||^2 ds``
from real time-domain vehicle kinematics/comfort of ``p(s(t))``:
- speed v(t) = ||p_s|| * s_dot
- heading psi(t) = atan2(y_s, x_s)  (well-defined even when v(t) == 0!)
- curvature kappa(s) and steering delta(t) = arctan(L * kappa)
- longitudinal accel a_lon(t) and lateral accel a_lat(t) = v^2 * kappa
- real-time 2D jerk j_vec(t) = p_sss s_dot^3 + 3 p_ss s_dot s_ddot + p_s s_dddot
- steering rate delta_dot(t) = L / (1 + (L kappa)^2) * kappa'(s) * s_dot
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from scipy.linalg import lu_factor

from planners.interactive_car.safety.verifier import EgoTrajectory
from planners.interactive_car.trajectory.minco.polynomial import (
    QuinticMINCO,
    QuinticPiecewisePolynomial,
    _build_minco_matrix,
)
from planners.interactive_car.trajectory.minco.time_allocation import (
    MonotonicKnotMap,
    PositiveDurationMap,
)
from planners.interactive_car.types import ContractValidationError
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


def _softplus(x: float) -> float:
    if x > 30.0:
        return float(x)
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class PathTimeMINCOConfig:
    """Structural configuration for single-scenario Path-Time MINCO."""

    horizon_s: float = 4.0
    num_path_pieces: int = 4
    num_time_pieces: int = 4
    num_eval_samples: int = 41
    optimize_time_allocation: bool = True
    min_time_piece_s: float = 0.2
    min_progress_step: float = 0.02
    tangent_norm_eps: float = 1e-4

    def __post_init__(self) -> None:
        if self.horizon_s <= 0.0:
            raise ContractValidationError("horizon_s must be > 0")
        if self.num_path_pieces < 1 or self.num_time_pieces < 1:
            raise ContractValidationError("num_path_pieces and num_time_pieces must be >= 1")
        if self.num_eval_samples < 3:
            raise ContractValidationError("num_eval_samples must be >= 3")


@dataclass(frozen=True)
class PathTimeBoundary:
    """Initial vehicle state and nominal path length scale fixing t=0 boundary conditions."""

    t0: float
    x0: float
    y0: float
    v0: float
    heading0: float
    accel0: float
    steering0: float
    path_scale_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.path_scale_m) or self.path_scale_m <= 0.5:
            raise ContractValidationError(
                f"path_scale_m must be finite and > 0.5m, got {self.path_scale_m}"
            )


@dataclass
class PathTimeEvaluation:
    """Evaluated composite trajectory ``p(s(t))`` and all real-time kinematic channels."""

    timestamps: np.ndarray        # [N] global times t0 + rel_t
    rel_times: np.ndarray         # [N] in [0, T]
    s: np.ndarray                 # [N] progress in [0, 1]
    s_dot: np.ndarray             # [N]
    s_ddot: np.ndarray            # [N]
    s_dddot: np.ndarray           # [N]
    positions: np.ndarray         # [N, 2]
    p_s: np.ndarray               # [N, 2]
    p_ss: np.ndarray              # [N, 2]
    p_sss: np.ndarray             # [N, 2]
    sigma: np.ndarray             # [N] sqrt(||p_s||^2 + eps^2)
    speed: np.ndarray             # [N] v(t)
    heading: np.ndarray           # [N] psi(t)
    curvature: np.ndarray         # [N] kappa(s)
    steering: np.ndarray          # [N] delta(t)
    accel_lon: np.ndarray         # [N] a_lon(t)
    accel_lat: np.ndarray         # [N] a_lat(t)
    jerk_vec: np.ndarray          # [N, 2] real-time d^3 p / dt^3
    steering_rate: np.ndarray     # [N] real-time d(delta)/dt
    geom_jerk_energy: float       # int_0^1 ||p'''(s)||^2 ds (path-domain regularizer)
    time_jerk_energy: float       # int_0^T (s'''(t))^2 dt (progress-domain regularizer)
    path_poly: QuinticPiecewisePolynomial
    time_poly: QuinticPiecewisePolynomial
    # Cached raw unpacked variables for exact reverse-mode pullback:
    _z: np.ndarray
    _eta: np.ndarray
    _alpha: np.ndarray
    _gamma_end: float

    def to_states_6d(self) -> np.ndarray:
        """Pack evaluated trajectory into ``[N, 6] = [x, y, v, psi, a_lon, delta]``."""
        return np.stack(
            [
                self.positions[:, 0],
                self.positions[:, 1],
                self.speed,
                self.heading,
                self.accel_lon,
                self.steering,
            ],
            axis=-1,
        )

    def to_ego_trajectory(self, coordinate_frame: str = "world") -> EgoTrajectory:
        """Convert to ``EgoTrajectory`` for independent ``SafetyVerifier`` checking."""
        states = self.to_states_6d()
        # Approximate piecewise-constant controls [jerk_lon, steering_rate] between samples.
        dt = np.diff(self.rel_times)
        jerk_lon = np.diff(self.accel_lon) / np.maximum(dt, 1e-6)
        sr_mid = 0.5 * (self.steering_rate[:-1] + self.steering_rate[1:])
        controls = np.stack([jerk_lon, sr_mid], axis=-1)
        return EgoTrajectory(
            timestamps=self.timestamps.copy(),
            states=states,
            controls=controls,
            coordinate_frame=coordinate_frame,
        )


@dataclass
class PathTimeSensitivity:
    """Upstream gradients of a scalar objective w.r.t. every evaluated channel of ``PathTimeEvaluation``."""

    grad_positions: np.ndarray | None = None      # [N, 2]
    grad_p_s: np.ndarray | None = None            # [N, 2]
    grad_s: np.ndarray | None = None              # [N]
    grad_s_dot: np.ndarray | None = None          # [N]
    grad_speed: np.ndarray | None = None          # [N]
    grad_curvature: np.ndarray | None = None      # [N]
    grad_steering: np.ndarray | None = None       # [N]
    grad_accel_lon: np.ndarray | None = None      # [N]
    grad_accel_lat: np.ndarray | None = None      # [N]
    grad_jerk_vec: np.ndarray | None = None       # [N, 2]
    grad_steering_rate: np.ndarray | None = None  # [N]
    grad_geom_jerk_energy: float = 0.0
    grad_time_jerk_energy: float = 0.0


class PathTimeMINCO:
    """Decision-vector -> composite Path-Time MINCO evaluation + exact analytical pullback.

    Decision vector layout ``z``:
    - ``z[0 : 2*(Mp - 1)]``           : interior spatial waypoints ``q_1 .. q_{Mp-1}``
    - ``z[2*(Mp-1) : 2*Mp]``          : terminal spatial position ``p_end``
    - ``z[2*Mp : 2*Mp + 2]``          : terminal path tangent ``p_s_end``
    - ``z[offset_a : offset_a + Mt]`` : unconstrained monotonic progress logits ``alpha``
    - ``z[offset_g]``                 : unconstrained terminal progress speed ``gamma_end`` (``s_dot(T) = softplus(gamma)``)
    - (if ``optimize_time_allocation``) ``z[offset_e : offset_e + Mt]`` : duration logits ``eta``
    """

    def __init__(
        self,
        boundary: PathTimeBoundary,
        vehicle_params: PassengerCarParams,
        config: PathTimeMINCOConfig | None = None,
    ) -> None:
        self.boundary = boundary
        self.params = vehicle_params
        self.config = config or PathTimeMINCOConfig()

        self.Mp = self.config.num_path_pieces
        self.Mt = self.config.num_time_pieces
        self.N = self.config.num_eval_samples
        self.rel_times = np.linspace(0.0, self.config.horizon_s, self.N, dtype=np.float64)
        self.path_durations = np.full(self.Mp, 1.0 / self.Mp, dtype=np.float64)
        self._path_lu = lu_factor(_build_minco_matrix(self.path_durations))
        self._fixed_time_durations = np.full(self.Mt, self.config.horizon_s / self.Mt, dtype=np.float64)
        self._fixed_time_lu = (
            None
            if self.config.optimize_time_allocation
            else lu_factor(_build_minco_matrix(self._fixed_time_durations))
        )

        self.knot_map = MonotonicKnotMap(self.Mt, min_step=self.config.min_progress_step)
        self.duration_map = PositiveDurationMap(
            self.Mt, self.config.horizon_s, min_duration_s=self.config.min_time_piece_s
        )

        # Precompute exact t=0 boundary PVA for spatial path p(s) and time law s(t).
        S = self.boundary.path_scale_m
        c0 = math.cos(self.boundary.heading0)
        s0 = math.sin(self.boundary.heading0)
        kappa0 = math.tan(self.boundary.steering0) / self.params.wheelbase_m

        self.path_head_pva = np.array(
            [
                [self.boundary.x0, self.boundary.y0],
                [S * c0, S * s0],
                [-(S * S) * kappa0 * s0, (S * S) * kappa0 * c0],
            ],
            dtype=np.float64,
        )
        # Because p_s(0) . p_ss(0) == 0, s_dot(0) = v0 / S and s_ddot(0) = a0 / S are exact!
        self.time_head_pva = np.array(
            [
                [0.0],
                [self.boundary.v0 / S],
                [self.boundary.accel0 / S],
            ],
            dtype=np.float64,
        )

        # Slice offsets in decision vector z.
        self._i_q_end = 2 * (self.Mp - 1)
        self._i_pend_end = 2 * self.Mp
        self._i_vend_end = 2 * self.Mp + 2
        self._i_alpha_end = self._i_vend_end + self.Mt
        self._i_gamma = self._i_alpha_end
        self._i_eta_start = self._i_gamma + 1
        self._i_eta_end = (
            self._i_eta_start + self.Mt if self.config.optimize_time_allocation else self._i_eta_start
        )

    @property
    def num_variables(self) -> int:
        return int(self._i_eta_end)

    def pack_initial_guess(
        self,
        waypoints_2d: np.ndarray,
        p_end: np.ndarray,
        p_s_end: np.ndarray,
        *,
        alpha: np.ndarray | None = None,
        s_dot_end: float | None = None,
        eta: np.ndarray | None = None,
    ) -> np.ndarray:
        """Pack spatial waypoints, terminal state, and time-law parameters into ``z``."""
        z = np.zeros(self.num_variables, dtype=np.float64)
        if self.Mp > 1:
            q = np.asarray(waypoints_2d, dtype=np.float64).reshape(self.Mp - 1, 2)
            z[0 : self._i_q_end] = q.reshape(-1)
        z[self._i_q_end : self._i_pend_end] = np.asarray(p_end, dtype=np.float64).reshape(2)
        z[self._i_pend_end : self._i_vend_end] = np.asarray(p_s_end, dtype=np.float64).reshape(2)
        if alpha is not None:
            z[self._i_vend_end : self._i_alpha_end] = np.asarray(alpha, dtype=np.float64).reshape(self.Mt)
        target_sdot = (
            float(s_dot_end)
            if s_dot_end is not None
            else max(0.05, self.boundary.v0 / self.boundary.path_scale_m)
        )
        # Inverse softplus: log(exp(y) - 1)
        z[self._i_gamma] = (
            target_sdot if target_sdot > 20.0 else math.log(max(math.expm1(max(target_sdot, 1e-4)), 1e-8))
        )
        if self.config.optimize_time_allocation and eta is not None:
            z[self._i_eta_start : self._i_eta_end] = np.asarray(eta, dtype=np.float64).reshape(self.Mt)
        return z

    def _unpack(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        vec = np.asarray(z, dtype=np.float64).reshape(self.num_variables)
        q = vec[0 : self._i_q_end].reshape(self.Mp - 1, 2) if self.Mp > 1 else np.zeros((0, 2))
        p_end = vec[self._i_q_end : self._i_pend_end]
        p_s_end = vec[self._i_pend_end : self._i_vend_end]
        alpha = vec[self._i_vend_end : self._i_alpha_end]
        gamma_end = float(vec[self._i_gamma])
        if self.config.optimize_time_allocation:
            eta = vec[self._i_eta_start : self._i_eta_end]
        else:
            eta = np.zeros(self.Mt, dtype=np.float64)
        return q, p_end, p_s_end, alpha, gamma_end, eta

    def evaluate(self, z: np.ndarray) -> PathTimeEvaluation:
        """Forward pass: solve spatial & temporal MINCO and compute composite real-time kinematics."""
        q, p_end, p_s_end, alpha, gamma_end, eta = self._unpack(z)

        # 1. Solve spatial MINCO p(s), s in [0, 1] using pre-factored constant LU.
        path_tail_pva = np.array([p_end, p_s_end, [0.0, 0.0]], dtype=np.float64)
        path_poly = QuinticMINCO.solve(
            self.path_head_pva,
            path_tail_pva,
            q,
            self.path_durations,
            precomputed_lu=self._path_lu,
        )
        geom_energy, _, _ = path_poly.jerk_energy_and_grad()

        # 2. Solve temporal MINCO s(t), t in [0, T].
        time_durations = (
            self.duration_map.forward(eta)
            if self.config.optimize_time_allocation
            else self._fixed_time_durations
        )
        s_knots = self.knot_map.forward(alpha)  # [Mt - 1]
        s_dot_end = _softplus(gamma_end)
        time_tail_pva = np.array([[1.0], [s_dot_end], [0.0]], dtype=np.float64)
        time_poly = QuinticMINCO.solve(
            self.time_head_pva,
            time_tail_pva,
            s_knots[:, None],
            time_durations,
            precomputed_lu=self._fixed_time_lu,
        )
        time_energy, _, _ = time_poly.jerk_energy_and_grad()

        # 3. Evaluate s(t) and its real-time derivatives at fixed evaluation times.
        s_d = time_poly.evaluate(self.rel_times, max_order=3)
        s = s_d[0][:, 0]
        s_dot = s_d[1][:, 0]
        s_ddot = s_d[2][:, 0]
        s_dddot = s_d[3][:, 0]

        # 4. Evaluate spatial path p(s) at s_clipped in [0, 1].
        s_clamped = np.clip(s, 0.0, 1.0)
        p_d = path_poly.evaluate(s_clamped, max_order=3)
        positions = p_d[0]
        p_s = p_d[1]
        p_ss = p_d[2]
        p_sss = p_d[3]

        # 5. Composite real-time kinematics of p(s(t)).
        eps2 = self.config.tangent_norm_eps ** 2
        sq_norm = p_s[:, 0] ** 2 + p_s[:, 1] ** 2 + eps2
        sigma = np.sqrt(sq_norm)
        sigma3 = sigma * sq_norm

        cross12 = p_s[:, 0] * p_ss[:, 1] - p_s[:, 1] * p_ss[:, 0]
        cross13 = p_s[:, 0] * p_sss[:, 1] - p_s[:, 1] * p_sss[:, 0]
        dot12 = p_s[:, 0] * p_ss[:, 0] + p_s[:, 1] * p_ss[:, 1]

        speed = sigma * s_dot
        heading = np.arctan2(p_s[:, 1], p_s[:, 0])
        curvature = cross12 / sigma3

        L = self.params.wheelbase_m
        L_kappa = L * curvature
        steering = np.arctan(L_kappa)

        accel_lon = (dot12 / sigma) * (s_dot**2) + sigma * s_ddot
        accel_lat = (cross12 / sigma) * (s_dot**2)
        jerk_vec = (
            p_sss * (s_dot**3)[:, None]
            + 3.0 * p_ss * (s_dot * s_ddot)[:, None]
            + p_s * s_dddot[:, None]
        )

        kappa_s = cross13 / sigma3 - 3.0 * curvature * (dot12 / sq_norm)
        steering_rate = (L / (1.0 + L_kappa**2)) * kappa_s * s_dot

        return PathTimeEvaluation(
            timestamps=self.boundary.t0 + self.rel_times,
            rel_times=self.rel_times,
            s=s,
            s_dot=s_dot,
            s_ddot=s_ddot,
            s_dddot=s_dddot,
            positions=positions,
            p_s=p_s,
            p_ss=p_ss,
            p_sss=p_sss,
            sigma=sigma,
            speed=speed,
            heading=heading,
            curvature=curvature,
            steering=steering,
            accel_lon=accel_lon,
            accel_lat=accel_lat,
            jerk_vec=jerk_vec,
            steering_rate=steering_rate,
            geom_jerk_energy=geom_energy,
            time_jerk_energy=time_energy,
            path_poly=path_poly,
            time_poly=time_poly,
            _z=np.asarray(z, dtype=np.float64).copy(),
            _eta=eta.copy(),
            _alpha=alpha.copy(),
            _gamma_end=gamma_end,
        )

    def pullback(self, ev: PathTimeEvaluation, sens: PathTimeSensitivity) -> np.ndarray:
        """Exact analytical reverse-mode gradient ``dJ/dz`` from ``PathTimeSensitivity``."""
        N = self.N
        L = self.params.wheelbase_m
        eps2 = self.config.tangent_norm_eps ** 2

        p_s = ev.p_s
        p_ss = ev.p_ss
        p_sss = ev.p_sss
        s = ev.s
        s_dot = ev.s_dot
        s_ddot = ev.s_ddot
        s_dddot = ev.s_dddot

        sq_norm = p_s[:, 0] ** 2 + p_s[:, 1] ** 2 + eps2
        sigma = ev.sigma
        sigma3 = sigma * sq_norm
        cross12 = p_s[:, 0] * p_ss[:, 1] - p_s[:, 1] * p_ss[:, 0]
        cross13 = p_s[:, 0] * p_sss[:, 1] - p_s[:, 1] * p_sss[:, 0]
        dot12 = p_s[:, 0] * p_ss[:, 0] + p_s[:, 1] * p_ss[:, 1]
        kappa = ev.curvature
        L_kappa = L * kappa
        denom_L = 1.0 + L_kappa**2
        kappa_s = cross13 / sigma3 - 3.0 * kappa * (dot12 / sq_norm)

        # Accumulators w.r.t. intermediate path derivatives & temporal derivatives.
        g_p0 = np.zeros((N, 2), dtype=np.float64)
        g_p1 = np.zeros((N, 2), dtype=np.float64)
        g_p2 = np.zeros((N, 2), dtype=np.float64)
        g_p3 = np.zeros((N, 2), dtype=np.float64)

        g_s = np.zeros(N, dtype=np.float64)
        g_s1 = np.zeros(N, dtype=np.float64)
        g_s2 = np.zeros(N, dtype=np.float64)
        g_s3 = np.zeros(N, dtype=np.float64)

        # Direct sensitivities on positions, p_s, s, s_dot.
        if sens.grad_positions is not None:
            g_p0 += sens.grad_positions
        if sens.grad_p_s is not None:
            g_p1 += sens.grad_p_s
        if sens.grad_s is not None:
            g_s += sens.grad_s
        if sens.grad_s_dot is not None:
            g_s1 += sens.grad_s_dot

        # Accumulators on intermediate scalar quantities.
        g_sigma = np.zeros(N, dtype=np.float64)
        g_sq_norm = np.zeros(N, dtype=np.float64)
        g_cross12 = np.zeros(N, dtype=np.float64)
        g_cross13 = np.zeros(N, dtype=np.float64)
        g_dot12 = np.zeros(N, dtype=np.float64)
        g_kappa = np.zeros(N, dtype=np.float64)
        g_kappa_s = np.zeros(N, dtype=np.float64)

        # 1) Steering rate = (L / denom_L) * kappa_s * s_dot
        if sens.grad_steering_rate is not None:
            gsr = sens.grad_steering_rate
            factor = L / denom_L
            g_kappa_s += gsr * factor * s_dot
            g_s1 += gsr * factor * kappa_s
            # d/dkappa (L / (1 + L^2 k^2)) = -2 L^3 k / denom_L^2
            g_kappa += gsr * (-2.0 * (L**3) * kappa / (denom_L**2)) * kappa_s * s_dot

        # 2) Steering = arctan(L * kappa)
        if sens.grad_steering is not None:
            g_kappa += sens.grad_steering * (L / denom_L)

        # 3) Direct curvature
        if sens.grad_curvature is not None:
            g_kappa += sens.grad_curvature

        # 4) Real-time jerk_vec = p_sss s1^3 + 3 p_ss s1 s2 + p_s s3
        if sens.grad_jerk_vec is not None:
            gj = sens.grad_jerk_vec  # [N, 2]
            g_p3 += gj * (s_dot**3)[:, None]
            g_p2 += gj * (3.0 * s_dot * s_ddot)[:, None]
            g_p1 += gj * s_dddot[:, None]
            g_s1 += np.sum(gj * (3.0 * p_sss * (s_dot**2)[:, None] + 3.0 * p_ss * s_ddot[:, None]), axis=-1)
            g_s2 += np.sum(gj * (3.0 * p_ss * s_dot[:, None]), axis=-1)
            g_s3 += np.sum(gj * p_s, axis=-1)

        # 5) Lateral accel = (cross12 / sigma) * s1^2
        if sens.grad_accel_lat is not None:
            gay = sens.grad_accel_lat
            g_cross12 += gay * (s_dot**2) / sigma
            g_sigma -= gay * cross12 * (s_dot**2) / sq_norm
            g_s1 += gay * 2.0 * (cross12 / sigma) * s_dot

        # 6) Longitudinal accel = (dot12 / sigma) * s1^2 + sigma * s2
        if sens.grad_accel_lon is not None:
            ga = sens.grad_accel_lon
            g_dot12 += ga * (s_dot**2) / sigma
            g_sigma += ga * (s_ddot - (dot12 / sq_norm) * (s_dot**2))
            g_s1 += ga * 2.0 * (dot12 / sigma) * s_dot
            g_s2 += ga * sigma

        # 7) Speed = sigma * s1
        if sens.grad_speed is not None:
            gv = sens.grad_speed
            g_sigma += gv * s_dot
            g_s1 += gv * sigma

        # 8) Pull back kappa_s = cross13 / sigma^3 - 3 * kappa * dot12 / sq_norm
        g_cross13 += g_kappa_s / sigma3
        g_sigma += g_kappa_s * (-3.0 * cross13 / (sq_norm**2))
        g_kappa += g_kappa_s * (-3.0 * dot12 / sq_norm)
        g_dot12 += g_kappa_s * (-3.0 * kappa / sq_norm)
        g_sq_norm += g_kappa_s * (3.0 * kappa * dot12 / (sq_norm**2))

        # 9) Pull back kappa = cross12 / sigma^3
        g_cross12 += g_kappa / sigma3
        g_sigma += g_kappa * (-3.0 * cross12 / (sq_norm**2))

        # 10) Pull back cross13, cross12, dot12, sigma, sq_norm to p1, p2, p3
        # cross13 = p1x p3y - p1y p3x
        g_p1[:, 0] += g_cross13 * p_sss[:, 1]
        g_p1[:, 1] -= g_cross13 * p_sss[:, 0]
        g_p3[:, 0] -= g_cross13 * p_s[:, 1]
        g_p3[:, 1] += g_cross13 * p_s[:, 0]

        # cross12 = p1x p2y - p1y p2x
        g_p1[:, 0] += g_cross12 * p_ss[:, 1]
        g_p1[:, 1] -= g_cross12 * p_ss[:, 0]
        g_p2[:, 0] -= g_cross12 * p_s[:, 1]
        g_p2[:, 1] += g_cross12 * p_s[:, 0]

        # dot12 = p1 . p2
        g_p1 += g_dot12[:, None] * p_ss
        g_p2 += g_dot12[:, None] * p_s

        # sigma = sqrt(sq_norm), sq_norm = p1 . p1 + eps2
        g_sq_norm += g_sigma / (2.0 * sigma)
        g_p1 += (2.0 * g_sq_norm)[:, None] * p_s

        # 11) Pull back p(s) -> (s, path_poly coeffs)
        # Note: p_k(s) depends on s via d(p_k)/ds = p_{k+1}(s) where s is strictly inside (0, 1).
        s_clamped = np.clip(s, 0.0, 1.0)
        p4_full = ev.path_poly.evaluate(s_clamped, max_order=4)
        inside_mask = ((s > 0.0) & (s < 1.0)).astype(np.float64)
        g_s_from_p = (
            np.sum(g_p0 * p_s, axis=-1)
            + np.sum(g_p1 * p_ss, axis=-1)
            + np.sum(g_p2 * p_sss, axis=-1)
            + np.sum(g_p3 * p4_full[4], axis=-1)
        )
        g_s += g_s_from_p * inside_mask

        # Pull back spatial polynomial evaluation gradients to path coefficients.
        g_path_c, _ = ev.path_poly.pullback_eval_grads(
            s_clamped, [g_p0, g_p1, g_p2, g_p3], param_depends_on_durations=False
        )
        if sens.grad_geom_jerk_energy != 0.0:
            _, ge_c, _ = ev.path_poly.jerk_energy_and_grad()
            g_path_c += sens.grad_geom_jerk_energy * ge_c

        path_adj = ev.path_poly.propagate_adjoint(g_path_c)

        # 12) Pull back temporal polynomial s(t) evaluation gradients to time coefficients & durations.
        g_time_c, g_time_T_direct = ev.time_poly.pullback_eval_grads(
            self.rel_times,
            [g_s[:, None], g_s1[:, None], g_s2[:, None], g_s3[:, None]],
            param_depends_on_durations=self.config.optimize_time_allocation,
        )
        if sens.grad_time_jerk_energy != 0.0:
            _, te_c, te_T = ev.time_poly.jerk_energy_and_grad()
            g_time_c += sens.grad_time_jerk_energy * te_c
            g_time_T_direct += sens.grad_time_jerk_energy * te_T

        time_adj = ev.time_poly.propagate_adjoint(g_time_c, g_time_T_direct)

        # 13) Pack exact gradient vector dJ/dz!
        grad_z = np.zeros(self.num_variables, dtype=np.float64)
        if self.Mp > 1:
            grad_z[0 : self._i_q_end] = path_adj["grad_waypoints"].reshape(-1)
        grad_z[self._i_q_end : self._i_pend_end] = path_adj["grad_tail_pva"][0]
        grad_z[self._i_pend_end : self._i_vend_end] = path_adj["grad_tail_pva"][1]

        grad_z[self._i_vend_end : self._i_alpha_end] = self.knot_map.pullback(
            ev._alpha, time_adj["grad_waypoints"][:, 0]
        )
        # s_dot_end = softplus(gamma_end) => d(s_dot_end)/d(gamma_end) = sigmoid(gamma_end)
        grad_z[self._i_gamma] = float(time_adj["grad_tail_pva"][1, 0]) * _sigmoid(ev._gamma_end)

        if self.config.optimize_time_allocation:
            grad_z[self._i_eta_start : self._i_eta_end] = self.duration_map.pullback(
                ev._eta, time_adj["grad_durations"]
            )
        return grad_z
