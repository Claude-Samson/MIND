"""Unit tests for M4 QuinticMINCO, Path-Time MINCO kinematics, and exact analytical gradients."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.optimization import (
    ObjectiveWeights,
    SingleScenarioObjective,
    check_directional_derivative,
    check_gradient_central_fd,
    check_multiscale_gradient,
    circles_from_static_obstacles,
    dynamic_circles_from_hypothesis,
)
from planners.interactive_car.safety import DrivableCorridor, StaticObstacle
from planners.interactive_car.trajectory.minco import (
    PathTimeBoundary,
    PathTimeMINCO,
    PathTimeMINCOConfig,
    PathTimeSensitivity,
    QuinticMINCO,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    CovarianceSemantics,
    JointInteractionHypothesis,
)
from planners.interactive_car.vehicle import OrientedBox2D, PassengerCarParams


class TestQuinticMINCOPolynomial(unittest.TestCase):
    """Verify boundary interpolation, C^4 continuity, and exact adjoint gradients."""

    def test_boundaries_continuity_and_exact_adjoint_gradients(self):
        head = np.array([[0.0, 0.0], [5.0, 1.0], [0.5, -0.2]])
        tail = np.array([[30.0, 4.0], [6.0, 0.0], [0.0, 0.0]])
        waypoints = np.array([[10.0, 1.2], [20.0, 3.1]])
        durations = np.array([1.2, 1.5, 1.3])

        poly = QuinticMINCO.solve(head, tail, waypoints, durations)
        self.assertEqual(poly.num_pieces, 3)

        # 1) Exact head/tail PVA interpolation
        d0 = poly.evaluate(np.array([0.0]), max_order=2)
        dT = poly.evaluate(np.array([poly.total_duration]), max_order=2)
        for order in range(3):
            np.testing.assert_allclose(d0[order][0], head[order], atol=1e-10)
            np.testing.assert_allclose(dT[order][0], tail[order], atol=1e-10)

        # 2) Exact interior waypoint interpolation and C^4 continuity across knots
        eps = 1e-8
        for i in range(2):
            tk = poly.cumulative_t[i + 1]
            left = poly.evaluate(np.array([tk - eps]), max_order=4)
            right = poly.evaluate(np.array([tk + eps]), max_order=4)
            np.testing.assert_allclose(left[0][0], waypoints[i], atol=1e-6)
            np.testing.assert_allclose(right[0][0], waypoints[i], atol=1e-6)
            for order in range(1, 5):
                np.testing.assert_allclose(left[order][0], right[order][0], atol=1e-4)

        # 3) Exact adjoint gradient check w.r.t. waypoints AND durations (jerk energy + eval cost)
        eval_ts = np.array([0.4, 1.7, 3.1])

        def _obj_grad(vec: np.ndarray):
            q_v = vec[:4].reshape(2, 2)
            T_v = vec[4:7]
            p = QuinticMINCO.solve(head, tail, q_v, T_v)
            e, ec, eT = p.jerk_energy_and_grad()
            vals = p.evaluate(eval_ts, max_order=2)
            # Combine position + velocity + acceleration sample quadratic cost
            j_eval = float(np.sum(vals[0] ** 2) + 0.5 * np.sum(vals[1] ** 2) + 0.25 * np.sum(vals[2] ** 2))
            gc, gT = p.pullback_eval_grads(
                eval_ts,
                [2.0 * vals[0], vals[1], 0.5 * vals[2]],
                param_depends_on_durations=True,
            )
            adj = p.propagate_adjoint(ec + gc, eT + gT)
            grad = np.concatenate([adj["grad_waypoints"].reshape(-1), adj["grad_durations"]])
            return e + j_eval, grad

        z0 = np.concatenate([waypoints.reshape(-1), durations])
        rep = check_gradient_central_fd(_obj_grad, z0, eps=1e-6, atol=1e-5, rtol=1e-5)
        self.assertTrue(
            rep.passed,
            msg=f"MINCO adjoint failed: max_abs={rep.max_abs_error}, max_rel={rep.max_rel_error}, idx={rep.worst_index}",
        )


class TestPathTimeMINCOAndObjectiveGradients(unittest.TestCase):
    """Verify Path-Time MINCO boundaries, standstill heading, and §7.6 full gradient checks."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )

    def test_initial_boundary_fidelity_and_standstill_well_defined_heading(self):
        # Standstill v0=0, heading0=0.4 rad, steering0=0.12 rad -> heading & steering must be exact!
        boundary = PathTimeBoundary(
            t0=1.0,
            x0=2.0,
            y0=-1.0,
            v0=0.0,
            heading0=0.4,
            accel0=0.5,
            steering0=0.12,
            path_scale_m=15.0,
        )
        minco = PathTimeMINCO(
            boundary,
            self.params,
            PathTimeMINCOConfig(horizon_s=4.0, num_path_pieces=3, num_time_pieces=3, num_eval_samples=21),
        )
        q = np.array([[7.0, 1.0], [12.0, 3.0]])
        z = minco.pack_initial_guess(q, np.array([17.0, 5.0]), np.array([14.0, 5.0]), s_dot_end=0.2)
        ev = minco.evaluate(z)

        self.assertAlmostEqual(ev.positions[0, 0], 2.0, places=8)
        self.assertAlmostEqual(ev.positions[0, 1], -1.0, places=8)
        self.assertAlmostEqual(ev.speed[0], 0.0, places=8)
        self.assertAlmostEqual(ev.heading[0], 0.4, places=6)
        self.assertAlmostEqual(ev.accel_lon[0], 0.5, places=6)
        self.assertAlmostEqual(ev.steering[0], 0.12, places=6)
        self.assertTrue(np.isfinite(ev.heading).all())

    def test_path_time_minco_all_channels_pullback_matches_central_fd(self):
        boundary = PathTimeBoundary(
            t0=0.0, x0=0.0, y0=0.0, v0=6.0, heading0=0.05, accel0=0.3, steering0=0.04, path_scale_m=24.0
        )
        cfg = PathTimeMINCOConfig(
            horizon_s=4.0,
            num_path_pieces=3,
            num_time_pieces=3,
            num_eval_samples=17,
            optimize_time_allocation=True,
        )
        minco = PathTimeMINCO(boundary, self.params, cfg)
        z = minco.pack_initial_guess(
            np.array([[8.0, 0.8], [16.5, 2.2]]),
            np.array([25.0, 3.0]),
            np.array([24.0, 1.5]),
            alpha=np.array([0.1, -0.2, 0.15]),
            s_dot_end=0.3,
            eta=np.array([0.2, -0.1, 0.05]),
        )

        # Synthetic smooth objective exercising EVERY single channel of PathTimeEvaluation!
        def _all_channel_obj(vec: np.ndarray):
            ev = minco.evaluate(vec)
            val = float(
                0.1 * np.sum(ev.positions**2)
                + 0.2 * np.sum((ev.speed - 7.0) ** 2)
                + 0.3 * np.sum(ev.curvature**2)
                + 0.4 * np.sum(ev.steering**2)
                + 0.5 * np.sum(ev.accel_lon**2)
                + 0.6 * np.sum(ev.accel_lat**2)
                + 0.05 * np.sum(ev.jerk_vec**2)
                + 0.7 * np.sum(ev.steering_rate**2)
                + 0.02 * ev.geom_jerk_energy
                + 0.03 * ev.time_jerk_energy
            )
            sens = PathTimeSensitivity(
                grad_positions=0.2 * ev.positions,
                grad_speed=0.4 * (ev.speed - 7.0),
                grad_curvature=0.6 * ev.curvature,
                grad_steering=0.8 * ev.steering,
                grad_accel_lon=1.0 * ev.accel_lon,
                grad_accel_lat=1.2 * ev.accel_lat,
                grad_jerk_vec=0.1 * ev.jerk_vec,
                grad_steering_rate=1.4 * ev.steering_rate,
                grad_geom_jerk_energy=0.02,
                grad_time_jerk_energy=0.03,
            )
            return val, minco.pullback(ev, sens)

        rep = check_gradient_central_fd(_all_channel_obj, z, eps=1e-6, atol=1e-4, rtol=1e-4)
        self.assertTrue(
            rep.passed,
            msg=f"PathTimeMINCO pullback failed: max_abs={rep.max_abs_error}, "
            f"max_rel={rep.max_rel_error}, worst_idx={rep.worst_index}",
        )

    def test_single_scenario_objective_full_gradient_checks_section_7_6(self):
        boundary = PathTimeBoundary(
            t0=0.0, x0=0.0, y0=0.0, v0=8.0, heading0=0.0, accel0=0.0, steering0=0.02, path_scale_m=30.0
        )
        cfg = PathTimeMINCOConfig(
            horizon_s=4.0,
            num_path_pieces=3,
            num_time_pieces=3,
            num_eval_samples=21,
            optimize_time_allocation=True,
        )
        minco = PathTimeMINCO(boundary, self.params, cfg)
        route = np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0]])
        corridor = DrivableCorridor(centerline=route, half_width_left_m=3.5, half_width_right_m=3.5)

        # Static obstacle near path + dynamic actor crossing/braking so obstacle & lane & kinematic gradients are active!
        static_obs = [StaticObstacle("box1", OrientedBox2D(14.0, 0.5, 0.0, length=4.0, width=2.0))]
        ts = minco.rel_times
        exo_pos = np.stack([22.0 + 4.0 * ts, np.full_like(ts, 0.3)], axis=-1)
        hyp = JointInteractionHypothesis(
            "m0",
            1.0,
            {
                "AV": ActorPredictedTrajectory("AV", ts, np.stack([8.0 * ts, np.zeros_like(ts)], axis=-1)),
                "exo_1": ActorPredictedTrajectory(
                    "exo_1",
                    ts,
                    exo_pos,
                    covariance=np.broadcast_to(np.eye(2) * 0.09, (ts.shape[0], 2, 2)).copy(),
                    covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
                ),
            },
        )

        obj = SingleScenarioObjective(
            minco,
            self.params,
            route_polyline=route,
            target_speed_mps=9.0,
            weights=ObjectiveWeights(),
            static_circles=circles_from_static_obstacles(static_obs),
            dynamic_circles=dynamic_circles_from_hypothesis(hyp, ts, sigma_inflation=0.5),
            corridor=corridor,
            alm_multipliers=np.array([0.2, 0.1, 0.0, 0.3, 0.1]),
            alm_rho=5.0,
        )
        z = minco.pack_initial_guess(
            np.array([[10.0, 1.8], [20.0, 2.2]]),
            np.array([30.0, 0.5]),
            np.array([28.0, -1.0]),
            alpha=np.array([0.1, -0.1, 0.0]),
            s_dot_end=0.28,
            eta=np.array([0.1, 0.0, -0.1]),
        )

        # 1) Element-wise central FD (covers waypoints, terminal, alpha, gamma, eta, obstacles, lane, ALM!)
        rep = check_gradient_central_fd(obj, z, eps=1e-6, atol=1e-3, rtol=2e-4)
        self.assertTrue(
            rep.passed,
            msg=f"Objective central FD failed: max_abs={rep.max_abs_error}, "
            f"max_rel={rep.max_rel_error}, idx={rep.worst_index}, "
            f"ana={rep.analytical_grad[rep.worst_index]}, num={rep.numerical_grad[rep.worst_index]}",
        )

        # 2) Random directional derivatives
        max_abs_dir, max_rel_dir = check_directional_derivative(obj, z, num_directions=8, eps=1e-6)
        self.assertLess(max_rel_dir, 2e-4, msg=f"Directional derivative rel error={max_rel_dir}")

        # 3) Multi-scale gradient check
        ms = check_multiscale_gradient(obj, z, scales=(0.8, 1.0, 1.2), eps=1e-6, atol=5e-3, rtol=5e-4)
        for sc, r in ms.items():
            self.assertTrue(r.passed, msg=f"Multiscale {sc} failed: max_rel={r.max_rel_error}")


if __name__ == "__main__":
    unittest.main()
