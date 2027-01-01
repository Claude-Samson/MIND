"""Unit tests for M3 independent SafetyVerifier and risk metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.safety import (
    DrivableCorridor,
    DynamicSafetyDistanceConfig,
    EgoTrajectory,
    SafetyVerifier,
    StaticObstacle,
    VerifierConfig,
    compute_dynamic_safety_distance,
    compute_ttc_2d,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    CovarianceSemantics,
    JointInteractionHypothesis,
)
from planners.interactive_car.vehicle import (
    ExtendedKinematicBicycle,
    OrientedBox2D,
    PassengerCarParams,
)


class TestSafetyVerifierAndRiskMetrics(unittest.TestCase):
    """Tests for dynamic safety distance, 2D TTC, inter-node collision, and boundaries."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )
        self.model = ExtendedKinematicBicycle(self.params)
        self.verifier = SafetyVerifier(self.params)

    def test_dynamic_safety_distance_and_ttc_2d(self):
        cfg = DynamicSafetyDistanceConfig(d0_m=2.0, reaction_time_s=0.5, ego_brake_mps2=4.0, lead_brake_mps2=5.0)
        d_fast = compute_dynamic_safety_distance(12.0, 6.0, uncertainty_sigma_m=0.5, config=cfg)
        d_slow = compute_dynamic_safety_distance(6.0, 6.0, uncertainty_sigma_m=0.0, config=cfg)
        self.assertGreater(d_fast, d_slow)
        # Exact formula check for v_e=10, v_l=0: 2 + 10*0.5 + 100/8 = 19.5m
        self.assertAlmostEqual(
            compute_dynamic_safety_distance(10.0, 0.0, uncertainty_sigma_m=0.0, config=cfg),
            19.5,
            places=6,
        )

        # Head-on closing at 10 m/s from 22m distance with combined radius 2m -> TTC = 2.0s.
        ttc = compute_ttc_2d(
            np.array([0.0, 0.0]), np.array([10.0, 0.0]),
            np.array([22.0, 0.0]), np.array([0.0, 0.0]),
            combined_radius_m=2.0,
        )
        self.assertAlmostEqual(ttc, 2.0, places=6)

        # Separating -> None.
        self.assertIsNone(
            compute_ttc_2d(
                np.array([0.0, 0.0]), np.array([5.0, 0.0]),
                np.array([20.0, 0.0]), np.array([8.0, 0.0]),
                combined_radius_m=2.0,
            )
        )

    def test_inter_node_collision_caught_by_adaptive_resampling(self):
        # Sparse 2-knot trajectory: t=0 at x=0, t=2 at x=20 (both knots far from obstacle at x=10!).
        ts = np.array([0.0, 2.0])
        states = np.array(
            [
                [0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                [20.0, 0.0, 10.0, 0.0, 0.0, 0.0],
            ]
        )
        traj = EgoTrajectory(timestamps=ts, states=states)
        mid_obs = StaticObstacle(
            obstacle_id="static_blocker",
            box=OrientedBox2D(center_x=10.0, center_y=0.0, heading=0.0, length=2.0, width=2.0),
        )
        report = self.verifier.verify(traj, static_obstacles=[mid_obs])
        self.assertFalse(report.accepted, "Inter-node collision must be rejected")
        self.assertLess(report.min_obstacle_clearance_m, 0.0)
        self.assertGreater(report.num_eval_samples, 20)
        self.assertEqual(report.worst_actor_id, "static_blocker")

    def test_corridor_boundary_checks_all_footprint_corners(self):
        # Ego centerline y=1.2m inside half-width 1.8m, but width=1.9m -> left side reaches 1.2 + 0.95 = 2.15m > 1.8m!
        ts = np.array([0.0, 1.0])
        states = np.array(
            [
                [0.0, 1.2, 5.0, 0.0, 0.0, 0.0],
                [5.0, 1.2, 5.0, 0.0, 0.0, 0.0],
            ]
        )
        corridor = DrivableCorridor(
            centerline=np.array([[0.0, 0.0], [20.0, 0.0]]),
            half_width_left_m=1.8,
            half_width_right_m=1.8,
        )
        rep = self.verifier.verify(EgoTrajectory(ts, states), corridor=corridor)
        self.assertFalse(rep.accepted)
        self.assertAlmostEqual(rep.min_lane_clearance_m, -0.35, places=5)

    def test_dynamic_scenario_verification_passes_safe_and_rejects_collision(self):
        dt = 0.2
        n = 15
        ts = np.arange(1, n + 1, dtype=np.float64) * dt
        x0 = np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.0])
        ego_states = self.model.rollout(x0, np.zeros((n - 1, 2)), dt=dt)
        ego_traj = EgoTrajectory(timestamps=ts, states=ego_states)

        # Safe exo 30m ahead moving at same speed.
        safe_exo_pos = np.stack([30.0 + 6.0 * ts, np.zeros(n)], axis=-1)
        safe_exo_vel = np.tile(np.array([6.0, 0.0]), (n, 1))
        hyp_safe = JointInteractionHypothesis(
            mode_id="safe",
            conditional_probability=1.0,
            actor_trajectories={
                "AV": ActorPredictedTrajectory("AV", ts, ego_states[:, :2]),
                "exo_1": ActorPredictedTrajectory(
                    "exo_1", ts, safe_exo_pos, velocities=safe_exo_vel,
                    covariance=np.broadcast_to(np.eye(2) * 0.04, (n, 2, 2)).copy(),
                    covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
                ),
            },
        )
        rep_safe = self.verifier.verify(ego_traj, hypotheses=[hyp_safe])
        self.assertTrue(rep_safe.accepted, msg=str(rep_safe.failure_reasons))

        # Colliding exo stopped at x=12m directly in ego path.
        bad_exo_pos = np.tile(np.array([12.0, 0.0]), (n, 1))
        bad_exo_vel = np.zeros((n, 2))
        hyp_bad = JointInteractionHypothesis(
            mode_id="collision",
            conditional_probability=1.0,
            actor_trajectories={
                "AV": ActorPredictedTrajectory("AV", ts, ego_states[:, :2]),
                "exo_1": ActorPredictedTrajectory("exo_1", ts, bad_exo_pos, velocities=bad_exo_vel),
            },
        )
        rep_bad = self.verifier.verify(ego_traj, hypotheses=[hyp_bad])
        self.assertFalse(rep_bad.accepted)
        self.assertLess(rep_bad.min_obstacle_clearance_m, 0.0)
        self.assertIsNotNone(rep_bad.min_ttc_s)

    def test_cpp_verifier_matches_python_reference_exact(self):
        from planners.interactive_car.safety import verifier_cpp

        if not verifier_cpp.cpp_verifier_available():
            self.skipTest("C++ safety_verify_core not compiled")

        dt = 0.2
        n = 12
        ts = np.arange(n, dtype=np.float64) * dt
        x0 = np.array([0.0, 0.2, 6.0, 0.05, 0.5, 0.04])
        ego_states = self.model.rollout(x0, np.zeros((n - 1, 2)), dt=dt)
        ego_traj = EgoTrajectory(timestamps=ts, states=ego_states)
        corridor = DrivableCorridor(
            np.array([[-5.0, 0.0], [20.0, 0.5], [50.0, 0.0]], dtype=np.float64),
            half_width_left_m=2.5,
            half_width_right_m=2.5,
        )
        stat = [StaticObstacle("s1", OrientedBox2D(8.0, 3.2, 0.1, 2.0, 1.4))]
        exo_pos = np.stack([18.0 + 3.0 * ts, np.full(n, 0.4)], axis=-1)
        exo_vel = np.tile(np.array([3.0, 0.0]), (n, 1))
        hyp = JointInteractionHypothesis(
            mode_id="m0",
            conditional_probability=1.0,
            actor_trajectories={
                "AV": ActorPredictedTrajectory("AV", ts, ego_states[:, :2]),
                "exo_1": ActorPredictedTrajectory(
                    "exo_1", ts, exo_pos, velocities=exo_vel,
                    shape_length=4.5, shape_width=2.0,
                ),
            },
        )
        rep_cpp = self.verifier.verify(ego_traj, hypotheses=[hyp], static_obstacles=stat, corridor=corridor)
        # Temporarily force Python fallback and verify exact numerical match.
        orig_fn = verifier_cpp.run_cpp_safety_verify
        try:
            verifier_cpp.run_cpp_safety_verify = lambda *a, **kw: None
            rep_py = self.verifier.verify(ego_traj, hypotheses=[hyp], static_obstacles=stat, corridor=corridor)
        finally:
            verifier_cpp.run_cpp_safety_verify = orig_fn

        self.assertEqual(rep_cpp.accepted, rep_py.accepted)
        self.assertEqual(rep_cpp.num_eval_samples, rep_py.num_eval_samples)
        self.assertAlmostEqual(rep_cpp.min_lane_clearance_m, rep_py.min_lane_clearance_m, places=10)
        self.assertAlmostEqual(rep_cpp.min_obstacle_clearance_m, rep_py.min_obstacle_clearance_m, places=10)
        self.assertAlmostEqual(rep_cpp.min_dynamic_safety_margin_m, rep_py.min_dynamic_safety_margin_m, places=10)
        if rep_py.min_ttc_s is not None:
            self.assertIsNotNone(rep_cpp.min_ttc_s)
            self.assertAlmostEqual(rep_cpp.min_ttc_s, rep_py.min_ttc_s, places=10)


if __name__ == "__main__":
    unittest.main()
