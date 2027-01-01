"""Single-scenario differentiable objective & exact analytical gradients for Path-Time MINCO.

Clearly separates every cost term (§7.4):
- ``J_ref``            : distance squared to reference route polyline
- ``J_progress``       : target velocity tracking
- ``J_geom_smooth``    : path-domain geometric jerk energy int ||p'''(s)||^2 ds
- ``J_time_smooth``    : progress-domain jerk energy int (s'''(t))^2 dt
- ``J_comfort``        : REAL time-domain longitudinal accel, lateral accel, 2D jerk, steering rate
- ``J_obs``            : smooth C^2 multi-circle clearance cost (static + dynamic actors)
- ``J_lane``           : smooth C^2 drivable corridor boundary cost
- ``J_terminal``       : terminal speed & heading alignment
- ``J_kinematic``      : smooth C^2 / ALM bounds on v, a_lon, delta, a_lat, delta_dot, s_dot >= 0
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from planners.interactive_car.safety.verifier import (
    DrivableCorridor,
    StaticObstacle,
)
from planners.interactive_car.trajectory.minco.path_time_minco import (
    PathTimeEvaluation,
    PathTimeMINCO,
    PathTimeSensitivity,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    JointInteractionHypothesis,
)
from planners.interactive_car.vehicle.geometry import PassengerCarGeometry
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class ObjectiveWeights:
    """Per-term weights matching design doc §7.4."""

    ref: float = 1.5
    progress: float = 2.0
    geom_smooth: float = 0.02
    time_smooth: float = 0.1
    comfort_accel: float = 0.4
    comfort_lat_accel: float = 0.8
    comfort_jerk: float = 0.2
    comfort_steer_rate: float = 1.5
    obstacle: float = 150.0
    lane: float = 120.0
    terminal: float = 2.0
    kinematic_bounds: float = 100.0
    monotonicity: float = 250.0


@dataclass(frozen=True)
class CostBreakdown:
    """Individual scalar cost terms for transparent inspection and benchmarking."""

    total: float
    ref: float
    progress: float
    geom_smooth: float
    time_smooth: float
    comfort: float
    comfort_accel: float
    comfort_lat_accel: float
    comfort_jerk: float
    comfort_steer_rate: float
    obstacle: float
    lane: float
    terminal: float
    kinematic_bounds: float
    monotonicity: float


@dataclass(frozen=True)
class StaticCircleObstacle:
    """Static obstacle represented by one circle ``(x, y, radius)``."""

    obstacle_id: str
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class DynamicCircleObstacle:
    """Time-aligned dynamic actor circle sequence ``centers[N, 2]``, ``radii[N]``."""

    actor_id: str
    centers: np.ndarray  # [N, 2]
    radii: np.ndarray    # [N]
    valid_mask: np.ndarray  # [N] bool


def circles_from_static_obstacles(
    obstacles: Sequence[StaticObstacle],
    *,
    num_circles_per_box: int = 2,
) -> list[StaticCircleObstacle]:
    """Conservatively cover each static OBB with circles for differentiable obstacle avoidance."""
    out: list[StaticCircleObstacle] = []
    for obs in obstacles:
        box = obs.box
        n_c = max(1, int(num_circles_per_box))
        if box.length <= box.width * 1.3:
            n_c = 1
        seg = box.length / n_c
        r = 0.5 * math.hypot(seg, box.width)
        c = math.cos(box.heading)
        s = math.sin(box.heading)
        for i in range(n_c):
            lx = -0.5 * box.length + (i + 0.5) * seg
            out.append(
                StaticCircleObstacle(
                    obstacle_id=f"{obs.obstacle_id}_c{i}",
                    x=box.center_x + lx * c,
                    y=box.center_y + lx * s,
                    radius=r,
                )
            )
    return out


def dynamic_circles_from_hypothesis(
    hypothesis: JointInteractionHypothesis,
    eval_timestamps: np.ndarray,
    *,
    ego_id: str = "AV",
    default_length: float = 4.6,
    default_width: float = 1.9,
    num_circles_per_actor: int = 2,
    sigma_inflation: float = 0.0,
    max_relevant_distance_m: float | None = 35.0,
) -> list[DynamicCircleObstacle]:
    """Interpolate each relevant external actor in ``hypothesis`` onto ``eval_timestamps`` as covering circles."""
    ts_eval = np.asarray(eval_timestamps, dtype=np.float64).reshape(-1)
    N = ts_eval.shape[0]
    out: list[DynamicCircleObstacle] = []

    ego_ref_xy: np.ndarray | None = None
    if max_relevant_distance_m is not None and ego_id in hypothesis.actor_trajectories:
        et = hypothesis.actor_trajectories[ego_id]
        if et.timestamps.shape[0] >= 1:
            ex = np.interp(ts_eval, et.timestamps, et.positions[:, 0])
            ey = np.interp(ts_eval, et.timestamps, et.positions[:, 1])
            ego_ref_xy = np.stack([ex, ey], axis=-1)

    for aid, traj in hypothesis.actor_trajectories.items():
        if aid == ego_id:
            continue
        t_src = traj.timestamps
        pos_src = traj.positions
        if t_src.shape[0] < 1:
            continue
        valid = (ts_eval >= float(t_src[0]) - 1e-6) & (ts_eval <= float(t_src[-1]) + 1e-6)
        if not np.any(valid):
            continue

        px = np.interp(ts_eval, t_src, pos_src[:, 0])
        py = np.interp(ts_eval, t_src, pos_src[:, 1])
        if ego_ref_xy is not None and max_relevant_distance_m is not None:
            dists_to_ego = np.hypot(px - ego_ref_xy[:, 0], py - ego_ref_xy[:, 1])
            if float(np.min(dists_to_ego[valid])) > max_relevant_distance_m:
                continue
        if traj.headings is not None:
            # Unwrap headings for smooth linear interpolation.
            h_unwrapped = np.unwrap(traj.headings)
            hdg = np.interp(ts_eval, t_src, h_unwrapped)
        elif pos_src.shape[0] >= 2:
            dv = np.diff(pos_src, axis=0)
            seg_h = np.arctan2(dv[:, 1], dv[:, 0])
            seg_h = np.concatenate([seg_h, seg_h[-1:]])
            hdg = np.interp(ts_eval, t_src, np.unwrap(seg_h))
        else:
            hdg = np.zeros(N, dtype=np.float64)

        if sigma_inflation > 0.0:
            sig_src = traj.max_sigma()
            sig = np.interp(ts_eval, t_src, sig_src) if sig_src is not None else np.zeros(N, dtype=np.float64)
        else:
            sig = np.zeros(N, dtype=np.float64)

        length = float(traj.shape_length) if traj.shape_length is not None else default_length
        width = float(traj.shape_width) if traj.shape_width is not None else default_width
        if length <= width * 1.4:
            n_c = 1
        else:
            n_c = min(4, max(int(num_circles_per_actor), int(math.ceil(length / max(width * 1.4, 0.5)))))
        seg = length / n_c
        base_r = 0.5 * math.hypot(seg, width)

        ch = np.cos(hdg)
        sh = np.sin(hdg)
        for i in range(n_c):
            lx = -0.5 * length + (i + 0.5) * seg
            centers = np.stack([px + lx * ch, py + lx * sh], axis=-1)
            radii = base_r + sigma_inflation * sig
            out.append(
                DynamicCircleObstacle(
                    actor_id=f"{aid}_c{i}",
                    centers=centers,
                    radii=radii,
                    valid_mask=valid,
                )
            )
    return out


def _smooth_hinge_and_grad(violation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth C^1 quadratic-plus-cubic penalty ``v_+^2 + v_+^3`` and derivative ``2 v_+ + 3 v_+^2``."""
    pos = np.maximum(0.0, violation)
    return pos**2 + pos**3, 2.0 * pos + 3.0 * (pos**2)


def _polyline_projection_and_signed_lat(
    points: np.ndarray,
    polyline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project ``points[N, 2]`` onto ``polyline[M, 2]``.

    Returns ``(proj[N, 2], tangents[N, 2], normals_left[N, 2], signed_lat[N])``.
    """
    pts = np.asarray(points, dtype=np.float64)
    poly = np.asarray(polyline, dtype=np.float64)
    seg_a = poly[:-1]  # [S, 2]
    seg_b = poly[1:]
    seg_v = seg_b - seg_a  # [S, 2]
    seg_len_sq = np.sum(seg_v * seg_v, axis=1)  # [S]
    seg_len = np.sqrt(np.maximum(seg_len_sq, 1e-12))

    # diff: [N, S, 2]
    diff = pts[:, None, :] - seg_a[None, :, :]
    t = np.sum(diff * seg_v[None, :, :], axis=-1) / np.maximum(seg_len_sq[None, :], 1e-12)
    t = np.clip(t, 0.0, 1.0)
    proj_all = seg_a[None, :, :] + t[:, :, None] * seg_v[None, :, :]
    rel_all = pts[:, None, :] - proj_all
    d2 = np.sum(rel_all * rel_all, axis=-1)  # [N, S]
    best_s = np.argmin(d2, axis=1)  # [N]

    idx_n = np.arange(pts.shape[0])
    proj = proj_all[idx_n, best_s]
    tan = seg_v[best_s] / seg_len[best_s][:, None]
    nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=-1)
    rel = pts - proj
    signed_lat = np.sum(rel * nrm, axis=-1)
    return proj, tan, nrm, signed_lat


class SingleScenarioObjective:
    """Differentiable single-scenario objective with exact analytical gradients via ``PathTimeMINCO``."""

    def __init__(
        self,
        minco: PathTimeMINCO,
        vehicle_params: PassengerCarParams,
        *,
        route_polyline: np.ndarray,
        target_speed_mps: float,
        weights: ObjectiveWeights | None = None,
        static_circles: Sequence[StaticCircleObstacle] = (),
        dynamic_circles: Sequence[DynamicCircleObstacle] = (),
        corridor: DrivableCorridor | None = None,
        obstacle_clearance_m: float = 0.85,
        dynamic_obstacle_clearance_m: float = 2.0,
        lane_clearance_m: float = 0.60,
        ego_num_circles: int = 3,
        terminal_position: np.ndarray | None = None,
        terminal_speed_mps: float | None = None,
        alm_multipliers: np.ndarray | None = None,
        alm_rho: float = 0.0,
    ) -> None:
        self.minco = minco
        self.params = vehicle_params
        self.route_polyline = np.asarray(route_polyline, dtype=np.float64)
        self.target_speed_mps = float(target_speed_mps)
        self.weights = weights or ObjectiveWeights()
        self.static_circles = list(static_circles)
        self.dynamic_circles = list(dynamic_circles)
        self.corridor = corridor
        self.obstacle_clearance_m = float(obstacle_clearance_m)
        self.dynamic_obstacle_clearance_m = float(dynamic_obstacle_clearance_m)
        self.lane_clearance_m = float(lane_clearance_m)
        self.ego_num_circles = max(1, int(ego_num_circles))
        self.terminal_position = (
            np.asarray(terminal_position, dtype=np.float64).reshape(2)
            if terminal_position is not None
            else None
        )
        self.terminal_speed_mps = (
            float(terminal_speed_mps) if terminal_speed_mps is not None else None
        )
        self.alm_multipliers = alm_multipliers
        self.alm_rho = float(alm_rho)

        # Precompute ego longitudinal circle offsets & radius from rear-axle/reference point.
        geom = PassengerCarGeometry(vehicle_params)
        ref_circles = geom.covering_circles(0.0, 0.0, 0.0, num_circles=self.ego_num_circles)
        self.ego_circle_offsets = np.array([c.x for c in ref_circles], dtype=np.float64)
        self.ego_circle_radius = float(ref_circles[0].radius)

        # Trapezoidal quadrature weights over rel_times for smooth integral scaling.
        t = minco.rel_times
        dt = np.diff(t)
        qw = np.zeros_like(t)
        qw[0] = 0.5 * dt[0]
        qw[-1] = 0.5 * dt[-1]
        qw[1:-1] = 0.5 * (dt[:-1] + dt[1:])
        self.quad_w = qw

    def evaluate_full(
        self,
        z: np.ndarray,
    ) -> tuple[float, np.ndarray, CostBreakdown, PathTimeEvaluation]:
        """Compute ``(total_cost, grad_z, cost_breakdown, evaluation)`` with exact gradients."""
        ev = self.minco.evaluate(z)
        w = self.weights
        qw = self.quad_w
        N = self.minco.N
        p = self.params

        g_pos = np.zeros((N, 2), dtype=np.float64)
        g_ps = np.zeros((N, 2), dtype=np.float64)
        g_sdot = np.zeros(N, dtype=np.float64)
        g_v = np.zeros(N, dtype=np.float64)
        g_a = np.zeros(N, dtype=np.float64)
        g_ay = np.zeros(N, dtype=np.float64)
        g_jvec = np.zeros((N, 2), dtype=np.float64)
        g_delta = np.zeros(N, dtype=np.float64)
        g_sr = np.zeros(N, dtype=np.float64)

        # 1) Reference route tracking J_ref
        j_ref = 0.0
        if w.ref > 0.0 and self.route_polyline.shape[0] >= 2:
            proj, _, _, _ = _polyline_projection_and_signed_lat(ev.positions, self.route_polyline)
            diff = ev.positions - proj
            j_ref = float(w.ref * np.sum(qw * np.sum(diff * diff, axis=-1)))
            g_pos += (2.0 * w.ref * qw)[:, None] * diff

        # 2) Progress / target speed tracking J_progress
        v_err = ev.speed - self.target_speed_mps
        j_prog = float(w.progress * np.sum(qw * (v_err**2)))
        g_v += 2.0 * w.progress * qw * v_err

        # 3) Path-domain & progress-domain geometric smoothness (scale-invariant, separate from time-domain comfort!)
        geom_inv_scale = 1.0 / max(self.minco.boundary.path_scale_m ** 2, 1.0)
        j_geom = float(w.geom_smooth * geom_inv_scale * ev.geom_jerk_energy)
        j_tsmooth = float(w.time_smooth * ev.time_jerk_energy)

        # 4) Real time-domain vehicle comfort J_comfort of p(s(t))
        j_c_acc = float(w.comfort_accel * np.sum(qw * (ev.accel_lon**2)))
        g_a += 2.0 * w.comfort_accel * qw * ev.accel_lon

        j_c_lat = float(w.comfort_lat_accel * np.sum(qw * (ev.accel_lat**2)))
        g_ay += 2.0 * w.comfort_lat_accel * qw * ev.accel_lat

        j_c_jerk = float(w.comfort_jerk * np.sum(qw * np.sum(ev.jerk_vec**2, axis=-1)))
        g_jvec += (2.0 * w.comfort_jerk * qw)[:, None] * ev.jerk_vec

        j_c_sr = float(w.comfort_steer_rate * np.sum(qw * (ev.steering_rate**2)))
        g_sr += 2.0 * w.comfort_steer_rate * qw * ev.steering_rate

        j_comfort = j_c_acc + j_c_lat + j_c_jerk + j_c_sr

        # 5) Multi-circle obstacle avoidance J_obs (static + dynamic) with exact tangent lever-arm gradient!
        j_obs = 0.0
        if w.obstacle > 0.0 and (self.static_circles or self.dynamic_circles):
            sigma = ev.sigma
            sigma3 = sigma**3
            t_hat = ev.p_s / sigma[:, None]  # [N, 2]

            for d_off in self.ego_circle_offsets:
                c_ego = ev.positions + d_off * t_hat  # [N, 2]
                g_ce = np.zeros((N, 2), dtype=np.float64)

                # Static circles
                for sc in self.static_circles:
                    obs_c = np.array([sc.x, sc.y], dtype=np.float64)
                    diff = c_ego - obs_c[None, :]
                    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-10)
                    safe_r = self.ego_circle_radius + sc.radius + self.obstacle_clearance_m
                    viol = safe_r - dist
                    pen, dpen = _smooth_hinge_and_grad(viol)
                    if np.any(pen > 0.0):
                        j_obs += float(w.obstacle * np.sum(qw * pen))
                        # d(viol)/dc_ego = -diff / dist
                        scale = -(w.obstacle * qw * dpen) / dist
                        g_ce += scale[:, None] * diff

                # Dynamic actor circles
                for dc in self.dynamic_circles:
                    diff = c_ego - dc.centers
                    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-10)
                    safe_r = self.ego_circle_radius + dc.radii + self.dynamic_obstacle_clearance_m
                    viol = np.where(dc.valid_mask, safe_r - dist, 0.0)
                    pen, dpen = _smooth_hinge_and_grad(viol)
                    if np.any(pen > 0.0):
                        j_obs += float(w.obstacle * np.sum(qw * pen))
                        scale = -(w.obstacle * qw * dpen) / dist
                        g_ce += scale[:, None] * diff

                if np.any(g_ce != 0.0):
                    g_pos += g_ce
                    # Pull back through c_ego = p + d_off * (p_s / sigma):
                    # d(p_s / sigma)/dp_s * g = g / sigma - (g . p_s) / sigma^3 * p_s
                    g_dot_ps = np.sum(g_ce * ev.p_s, axis=-1)
                    g_ps += d_off * (
                        g_ce / sigma[:, None] - (g_dot_ps / sigma3)[:, None] * ev.p_s
                    )

        # 6) Lane / drivable corridor boundary J_lane (checks front & rear axle/bumper envelope)
        j_lane = 0.0
        if w.lane > 0.0 and self.corridor is not None:
            half_w = 0.5 * p.width_m + self.lane_clearance_m
            max_left = self.corridor.half_width_left_m - half_w
            max_right = self.corridor.half_width_right_m - half_w
            sigma = ev.sigma
            sigma3 = sigma**3
            t_hat = ev.p_s / sigma[:, None]
            # Check all ego covering circles for corridor compliance (prevents corner poke during yaw).
            for d_off in self.ego_circle_offsets:
                pts_chk = ev.positions + d_off * t_hat
                _, _, nrm, signed_lat = _polyline_projection_and_signed_lat(
                    pts_chk, self.corridor.centerline
                )
                v_left = signed_lat - max_left
                v_right = -signed_lat - max_right
                p_l, dp_l = _smooth_hinge_and_grad(v_left)
                p_r, dp_r = _smooth_hinge_and_grad(v_right)
                if np.any(p_l > 0.0) or np.any(p_r > 0.0):
                    j_lane += float(w.lane * np.sum(qw * (p_l + p_r)))
                    g_lat = w.lane * qw * (dp_l - dp_r)
                    g_pt = g_lat[:, None] * nrm
                    g_pos += g_pt
                    g_dot_ps = np.sum(g_pt * ev.p_s, axis=-1)
                    g_ps += d_off * (
                        g_pt / sigma[:, None] - (g_dot_ps / sigma3)[:, None] * ev.p_s
                    )

        # 7) Terminal cost J_terminal
        j_term = 0.0
        if w.terminal > 0.0:
            if self.terminal_position is not None:
                dp_end = ev.positions[-1] - self.terminal_position
                j_term += float(w.terminal * np.dot(dp_end, dp_end))
                g_pos[-1] += 2.0 * w.terminal * dp_end
            if self.terminal_speed_mps is not None:
                dv_end = float(ev.speed[-1] - self.terminal_speed_mps)
                j_term += float(w.terminal * (dv_end**2))
                g_v[-1] += 2.0 * w.terminal * dv_end
            if self.route_polyline.shape[0] >= 2:
                proj_end, tan_end, _, _ = _polyline_projection_and_signed_lat(
                    ev.positions[-1:], self.route_polyline
                )
                # Terminal route-center convergence (prevents lane-change overshoot at t=T).
                dp_route_end = ev.positions[-1] - proj_end[0]
                j_term += float(w.terminal * np.dot(dp_route_end, dp_route_end))
                g_pos[-1] += 2.0 * w.terminal * dp_route_end
                # Heading alignment: 1 - t_hat . tan_route
                t_hat_end = ev.p_s[-1] / ev.sigma[-1]
                dot_align = float(np.dot(t_hat_end, tan_end[0]))
                j_term += float(w.terminal * (1.0 - dot_align))
                # d(-t_hat . r)/dp_s = -(r / sigma - (r . p_s) / sigma^3 * p_s)
                r_vec = tan_end[0]
                sig_e = float(ev.sigma[-1])
                r_dot_ps = float(np.dot(r_vec, ev.p_s[-1]))
                g_ps[-1] += -w.terminal * (r_vec / sig_e - (r_dot_ps / (sig_e**3)) * ev.p_s[-1])

        # 8) Kinematic & dynamic bounds J_kinematic (+ optional ALM terms)
        j_kin = 0.0
        if w.kinematic_bounds > 0.0:
            # Speed in [0, v_max]
            p_vl, dp_vl = _smooth_hinge_and_grad(-ev.speed)
            p_vu, dp_vu = _smooth_hinge_and_grad(ev.speed - p.max_speed_mps)
            j_kin += float(w.kinematic_bounds * np.sum(qw * (p_vl + p_vu)))
            g_v += w.kinematic_bounds * qw * (-dp_vl + dp_vu)

            # Longitudinal acceleration in [-d_max, a_max]
            p_al, dp_al = _smooth_hinge_and_grad(p.min_acceleration_mps2 - ev.accel_lon)
            p_au, dp_au = _smooth_hinge_and_grad(ev.accel_lon - p.max_acceleration_mps2)
            j_kin += float(w.kinematic_bounds * np.sum(qw * (p_al + p_au)))
            g_a += w.kinematic_bounds * qw * (-dp_al + dp_au)

            # Steering in [-delta_max, delta_max]
            p_dl, dp_dl = _smooth_hinge_and_grad(-ev.steering - p.max_steering_rad)
            p_du, dp_du = _smooth_hinge_and_grad(ev.steering - p.max_steering_rad)
            j_kin += float(w.kinematic_bounds * np.sum(qw * (p_dl + p_du)))
            g_delta += w.kinematic_bounds * qw * (-dp_dl + dp_du)

            # Lateral acceleration in [-a_y_max, a_y_max]
            p_yl, dp_yl = _smooth_hinge_and_grad(-ev.accel_lat - p.max_lateral_acceleration_mps2)
            p_yu, dp_yu = _smooth_hinge_and_grad(ev.accel_lat - p.max_lateral_acceleration_mps2)
            j_kin += float(w.kinematic_bounds * np.sum(qw * (p_yl + p_yu)))
            g_ay += w.kinematic_bounds * qw * (-dp_yl + dp_yu)

            # Steering rate in [-0.90 * sr_max, 0.90 * sr_max] (interior margin so equilibrium satisfies hard bound)
            sr_bound = 0.90 * p.max_steering_rate_radps
            p_sl, dp_sl = _smooth_hinge_and_grad(-ev.steering_rate - sr_bound)
            p_su, dp_su = _smooth_hinge_and_grad(ev.steering_rate - sr_bound)
            j_kin += float(w.kinematic_bounds * np.sum(qw * (p_sl + p_su)))
            g_sr += w.kinematic_bounds * qw * (-dp_sl + dp_su)

            # Real-time jerk magnitude ||j_vec|| <= max_jerk_mps3 (with conservative 0.92 factor for discrete FD margin)
            j_norm = np.sqrt(np.sum(ev.jerk_vec**2, axis=-1) + 1e-8)
            j_bound = 0.92 * p.max_jerk_mps3
            p_jk, dp_jk = _smooth_hinge_and_grad(j_norm - j_bound)
            if np.any(p_jk > 0.0):
                j_kin += float(w.kinematic_bounds * np.sum(qw * p_jk))
                g_jvec += (w.kinematic_bounds * qw * dp_jk / j_norm)[:, None] * ev.jerk_vec

        # Optional Augmented Lagrangian terms on aggregate kinematic inequalities (dim = 5)
        if self.alm_rho > 0.0 and self.alm_multipliers is not None and self.alm_multipliers.size == 5:
            rho = self.alm_rho
            lam = self.alm_multipliers
            # Smooth aggregate violation per channel via mean(max(0, v)^2) or pointwise ALM:
            # Pointwise squared ALM with shared channel multiplier keeps C^1 exact gradients!
            channels = [
                (ev.speed - p.max_speed_mps, g_v, 1.0, float(lam[0])),
                (ev.accel_lon - p.max_acceleration_mps2, g_a, 1.0, float(lam[1])),
                (p.min_acceleration_mps2 - ev.accel_lon, g_a, -1.0, float(lam[2])),
                (np.abs(ev.steering) - p.max_steering_rad, g_delta, None, float(lam[3])),
                (np.abs(ev.accel_lat) - p.max_lateral_acceleration_mps2, g_ay, None, float(lam[4])),
            ]
            for viol_arr, g_target, sign_val, lam_i in channels:
                shifted = np.maximum(0.0, viol_arr + lam_i / rho)
                if np.any(shifted > 0.0):
                    # Subtract constant (lam_i^2 / (2 rho)) baseline only where inactive -> standard ALM form
                    j_kin += float(0.5 * rho * np.sum(qw * (shifted**2)))
                    if sign_val is not None:
                        g_target += rho * qw * shifted * sign_val
                    else:
                        # Smooth sign on active points (active only when |x| > bound > 0!)
                        raw = ev.steering if g_target is g_delta else ev.accel_lat
                        g_target += rho * qw * shifted * np.sign(raw)

        # 9) Monotonicity & non-degenerate tangent norm guard: s_dot >= 0 and ||p_s|| >= 0.25 * S
        p_mono, dp_mono = _smooth_hinge_and_grad(-ev.s_dot)
        min_tangent = 0.25 * self.minco.boundary.path_scale_m
        p_tan, dp_tan = _smooth_hinge_and_grad(min_tangent - ev.sigma)
        j_mono = float(w.monotonicity * np.sum(qw * (p_mono + p_tan)))
        g_sdot += -w.monotonicity * qw * dp_mono
        if np.any(dp_tan > 0.0):
            # d(sigma)/dp_s = p_s / sigma
            g_ps += (-w.monotonicity * qw * dp_tan / ev.sigma)[:, None] * ev.p_s

        total = j_ref + j_prog + j_geom + j_tsmooth + j_comfort + j_obs + j_lane + j_term + j_kin + j_mono
        sens = PathTimeSensitivity(
            grad_positions=g_pos,
            grad_p_s=g_ps,
            grad_s_dot=g_sdot,
            grad_speed=g_v,
            grad_steering=g_delta,
            grad_accel_lon=g_a,
            grad_accel_lat=g_ay,
            grad_jerk_vec=g_jvec,
            grad_steering_rate=g_sr,
            grad_geom_jerk_energy=w.geom_smooth * geom_inv_scale,
            grad_time_jerk_energy=w.time_smooth,
        )
        grad_z = self.minco.pullback(ev, sens)

        breakdown = CostBreakdown(
            total=float(total),
            ref=j_ref,
            progress=j_prog,
            geom_smooth=j_geom,
            time_smooth=j_tsmooth,
            comfort=j_comfort,
            comfort_accel=j_c_acc,
            comfort_lat_accel=j_c_lat,
            comfort_jerk=j_c_jerk,
            comfort_steer_rate=j_c_sr,
            obstacle=j_obs,
            lane=j_lane,
            terminal=j_term,
            kinematic_bounds=j_kin,
            monotonicity=j_mono,
        )
        return float(total), grad_z, breakdown, ev

    def __call__(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad, _, _ = self.evaluate_full(z)
        return val, grad

    def constraint_violations(self, z: np.ndarray) -> np.ndarray:
        """Evaluate aggregate inequality constraint vector ``g(z) <= 0`` (dim 5)."""
        ev = self.minco.evaluate(z)
        p = self.params
        return np.array(
            [
                float(np.max(ev.speed - p.max_speed_mps)),
                float(np.max(ev.accel_lon - p.max_acceleration_mps2)),
                float(np.max(p.min_acceleration_mps2 - ev.accel_lon)),
                float(np.max(np.abs(ev.steering) - p.max_steering_rad)),
                float(np.max(np.abs(ev.accel_lat) - p.max_lateral_acceleration_mps2)),
            ],
            dtype=np.float64,
        )
