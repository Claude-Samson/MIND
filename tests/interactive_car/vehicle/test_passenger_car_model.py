"""Unit tests for M3 passenger-car Extended Kinematic Bicycle, constraints, and geometry."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.vehicle import (
    ExtendedKinematicBicycle,
    OrientedBox2D,
    PassengerCarGeometry,
    PassengerCarParams,
    check_state_control_constraints,
    obb_collides,
    obb_signed_distance,
    wrap_angle,
)


class TestPassengerCarDynamics(unittest.TestCase):
    """Tests for ExtendedKinematicBicycle RK4 integration and analytical Jacobians."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )
        self.model = ExtendedKinematicBicycle(self.params)

    def test_config_loaded_with_non_legacy_wheelbase(self):
        self.assertAlmostEqual(self.params.wheelbase_m, 2.7, places=6)
        self.assertAlmostEqual(self.params.length_m, 4.7, places=6)
        self.assertEqual(self.params.reference_point, "rear_axle")
        self.assertAlmostEqual(self.params.center_offset_from_reference_m, 1.25, places=6)

    def test_straight_line_and_constant_acceleration_exactness(self):
        # Constant accel a=2.0 m/s^2 from v0=5.0 m/s over T=2.0s: x = v0*T + 0.5*a*T^2 = 14.0m
        x0 = np.array([0.0, 0.0, 5.0, 0.0, 2.0, 0.0])
        controls = np.zeros((20, 2))
        states = self.model.rollout(x0, controls, dt=0.1)
        self.assertAlmostEqual(states[-1, 0], 14.0, places=6)
        self.assertAlmostEqual(states[-1, 1], 0.0, places=6)
        self.assertAlmostEqual(states[-1, 2], 9.0, places=6)
        self.assertAlmostEqual(states[-1, 3], 0.0, places=6)

    def test_constant_curvature_circle_matches_analytical_arc(self):
        v = 6.0
        delta = 0.25
        kappa = math.tan(delta) / self.params.wheelbase_m
        radius = 1.0 / kappa
        omega = v * kappa
        T = 2.0
        x0 = np.array([0.0, 0.0, v, 0.0, 0.0, delta])
        states = self.model.rollout(x0, np.zeros((40, 2)), dt=T / 40.0)

        expected_psi = wrap_angle(omega * T)
        expected_x = radius * math.sin(omega * T)
        expected_y = radius * (1.0 - math.cos(omega * T))
        self.assertAlmostEqual(states[-1, 0], expected_x, places=5)
        self.assertAlmostEqual(states[-1, 1], expected_y, places=5)
        self.assertAlmostEqual(wrap_angle(states[-1, 3] - expected_psi), 0.0, places=6)

    def test_rk4_matches_fine_substep_reference_under_jerk_and_steering_rate(self):
        x0 = np.array([1.0, -2.0, 7.5, 0.3, 0.8, 0.1])
        u = np.array([-1.2, 0.25])
        dt = 0.1
        coarse = self.model.propagate_rk4(x0, u, dt, substeps=1, wrap_heading=False)
        fine = self.model.propagate_rk4(x0, u, dt, substeps=100, wrap_heading=False)
        np.testing.assert_allclose(coarse, fine, atol=1e-7)

    def test_continuous_and_rk4_jacobians_match_central_finite_differences(self):
        x = np.array([3.2, -1.5, 8.4, 0.65, -0.7, 0.18])
        u = np.array([1.3, -0.22])
        eps = 1e-6

        # 1) Continuous Jacobians (A_c, B_c)
        A_c, B_c = self.model.linearize_continuous(x, u)
        A_fd = np.zeros_like(A_c)
        for j in range(6):
            dx = np.zeros(6)
            dx[j] = eps
            A_fd[:, j] = (
                self.model.continuous_dynamics(x + dx, u)
                - self.model.continuous_dynamics(x - dx, u)
            ) / (2.0 * eps)
        B_fd = np.zeros_like(B_c)
        for j in range(2):
            du = np.zeros(2)
            du[j] = eps
            B_fd[:, j] = (
                self.model.continuous_dynamics(x, u + du)
                - self.model.continuous_dynamics(x, u - du)
            ) / (2.0 * eps)
        np.testing.assert_allclose(A_c, A_fd, atol=1e-7)
        np.testing.assert_allclose(B_c, B_fd, atol=1e-7)

        # 2) Discrete RK4 Jacobians (A_d, B_d)
        dt = 0.2
        A_d, B_d = self.model.linearize_rk4(x, u, dt)
        Ad_fd = np.zeros_like(A_d)
        for j in range(6):
            dx = np.zeros(6)
            dx[j] = eps
            Ad_fd[:, j] = (
                self.model.propagate_rk4(x + dx, u, dt, wrap_heading=False)
                - self.model.propagate_rk4(x - dx, u, dt, wrap_heading=False)
            ) / (2.0 * eps)
        Bd_fd = np.zeros_like(B_d)
        for j in range(2):
            du = np.zeros(2)
            du[j] = eps
            Bd_fd[:, j] = (
                self.model.propagate_rk4(x, u + du, dt, wrap_heading=False)
                - self.model.propagate_rk4(x, u - du, dt, wrap_heading=False)
            ) / (2.0 * eps)
        np.testing.assert_allclose(A_d, Ad_fd, atol=1e-7)
        np.testing.assert_allclose(B_d, Bd_fd, atol=1e-7)

    def test_state_and_control_constraint_checks(self):
        x0 = np.array([0.0, 0.0, 6.0, 0.0, 0.5, 0.05])
        u_ok = np.tile(np.array([0.5, 0.05]), (10, 1))
        states_ok = self.model.rollout(x0, u_ok, dt=0.1)
        rep_ok = check_state_control_constraints(states_ok, self.params, controls=u_ok)
        self.assertTrue(rep_ok.is_feasible, msg=str(rep_ok.reasons))

        # High speed + sharp steering violates lateral acceleration v^2*|kappa| <= a_y_max.
        states_bad = states_ok.copy()
        states_bad[3, 2] = 14.0
        states_bad[3, 5] = 0.45
        rep_bad = check_state_control_constraints(states_bad, self.params, controls=u_ok)
        self.assertFalse(rep_bad.is_feasible)
        self.assertGreater(rep_bad.max_lateral_acceleration_violation, 0.0)


class TestPassengerCarGeometry(unittest.TestCase):
    """Tests for footprint transformation, exact OBB SAT distance, and covering circles."""

    def test_rear_axle_footprint_transform_and_covering_circles(self):
        params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )
        geom = PassengerCarGeometry(params)
        box = geom.footprint_box(10.0, 5.0, math.pi / 2.0)
        # Facing +y: center should be offset +1.25m in y from rear axle.
        self.assertAlmostEqual(box.center_x, 10.0, places=6)
        self.assertAlmostEqual(box.center_y, 6.25, places=6)

        corners = box.corners()
        circles = geom.covering_circles(10.0, 5.0, math.pi / 2.0, num_circles=3)
        self.assertEqual(len(circles), 3)
        for corner in corners:
            min_d = min(math.hypot(corner[0] - c.x, corner[1] - c.y) - c.radius for c in circles)
            self.assertLessEqual(min_d, 1e-6, "Every footprint corner must be covered")

    def test_obb_signed_distance_exact_separation_and_penetration(self):
        b1 = OrientedBox2D(0.0, 0.0, 0.0, length=4.0, width=2.0)
        b2 = OrientedBox2D(6.5, 0.0, 0.0, length=4.0, width=2.0)
        # Front of b1 at x=2.0, rear of b2 at x=4.5 -> gap = 2.5m.
        self.assertAlmostEqual(obb_signed_distance(b1, b2), 2.5, places=6)
        self.assertFalse(obb_collides(b1, b2))

        # Overlapping by 0.6m along x (front of b1 at 2.0, rear of b3 at 1.4).
        b3 = OrientedBox2D(3.4, 0.0, 0.0, length=4.0, width=2.0)
        self.assertAlmostEqual(obb_signed_distance(b1, b3), -0.6, places=6)
        self.assertTrue(obb_collides(b1, b3))

        # Rotated 45 deg box corner separation check.
        b4 = OrientedBox2D(0.0, 4.0, math.pi / 4.0, length=2.0, width=2.0)
        # Lowest corner of b4 is at y = 4.0 - sqrt(2); top edge of b1 is at y = 1.0.
        expected_gap = (4.0 - math.sqrt(2.0)) - 1.0
        self.assertAlmostEqual(obb_signed_distance(b1, b4), expected_gap, places=6)


if __name__ == "__main__":
    unittest.main()
