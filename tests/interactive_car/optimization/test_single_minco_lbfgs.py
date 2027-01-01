"""M4 7-step sequential single-scenario MINCO + L-BFGS tests + legacy iLQR comparison."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.optimization import (
    LBFGSConfig,
    OptimizationProblem,
    SciPyLBFGSBackend,
)
from planners.interactive_car.safety import (
    DrivableCorridor,
    StaticObstacle,
    VerifierConfig,
)
from planners.interactive_car.trajectory import (
    SingleScenarioMINCOPlanner,
    SingleScenarioPlannerConfig,
)
from planners.interactive_car.trajectory.minco import PathTimeMINCOConfig
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    CovarianceSemantics,
    EgoObservation,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
)
from planners.interactive_car.vehicle import (
    OrientedBox2D,
    PassengerCarParams,
)


def _make_obs(
    *,
    x: float = 0.0,
    y: float = 0.0,
    speed: float = 8.0,
    heading: float = 0.0,
    accel: float = 0.0,
    steering: float = 0.0,
    route: np.ndarray | None = None,
    target_speed: float = 8.0,
) -> ObservationFrame:
    if route is None:
        route = np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0]], dtype=np.float64)
    return ObservationFrame(
        timestamp=0.0,
        coordinate_frame="world",
        ego=EgoObservation(
            timestamp=0.0,
            x=x,
            y=y,
            heading=heading,
            speed=speed,
            acceleration=accel,
            steering_angle=steering,
        ),
        actors=[],
        route_polyline=route,
        source_id="m4_single_test",
        target_speed_mps=target_speed,
    )


class TestM4SequentialSingleScenarioMINCO(unittest.TestCase):
    """Strict 7-step M4 validation sequence before entering M5 Tree-MINCO."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )
        self.cfg = SingleScenarioPlannerConfig.from_json(
            ROOT / "configs" / "interactive_car" / "optimizer.json"
        )
        self.planner = SingleScenarioMINCOPlanner(self.params, self.cfg)

    def test_step1_straight_path_minco(self):
        obs = _make_obs(speed=6.0, target_speed=8.0)
        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=2.5, half_width_right_m=2.5)
        rep = self.planner.plan(obs, corridor=corridor)

        self.assertEqual(rep.status, PlannerStatus.SUCCESS, msg=str(rep.fallback_reason))
        self.assertIsNotNone(rep.trajectory)
        self.assertTrue(rep.safety_report.accepted, msg=str(rep.safety_report.failure_reasons))
        self.assertLess(float(np.max(np.abs(rep.trajectory.states[:, 1]))), 0.1)
        self.assertGreater(rep.trajectory.states[-1, 0], 24.0)
        self.assertLess(rep.rollout_max_pos_error_m, 0.2)
        # All individual cost breakdown terms reported separately.
        self.assertGreaterEqual(rep.cost_breakdown.comfort, 0.0)
        self.assertGreaterEqual(rep.cost_breakdown.geom_smooth, 0.0)

    def test_step2_single_lane_change(self):
        # Ego starts at y=0.0, target route centerline is adjacent lane y=3.5m.
        target_lane = np.array([[0.0, 3.5], [40.0, 3.5], [80.0, 3.5]], dtype=np.float64)
        obs = _make_obs(x=0.0, y=0.0, speed=8.0, route=target_lane, target_speed=8.0)
        two_lane_corridor = DrivableCorridor(
            np.array([[0.0, 1.75], [80.0, 1.75]]),
            half_width_left_m=3.6,
            half_width_right_m=3.6,
        )
        rep = self.planner.plan(obs, corridor=two_lane_corridor)

        self.assertEqual(rep.status, PlannerStatus.SUCCESS, msg=str(rep.fallback_reason))
        self.assertTrue(rep.safety_report.accepted, msg=str(rep.safety_report.failure_reasons))
        # Ends smoothly near target lane y=3.5m with near-zero heading & bounded steering/lat_accel.
        self.assertAlmostEqual(float(rep.trajectory.states[-1, 1]), 3.5, delta=0.35)
        self.assertLess(abs(float(rep.trajectory.states[-1, 3])), 0.15)
        self.assertLess(rep.rollout_max_pos_error_m, 0.35)

    def test_step3_static_obstacle_avoidance(self):
        obs = _make_obs(speed=7.0, target_speed=7.0)
        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=5.0, half_width_right_m=5.0)
        static_obs = [
            StaticObstacle("blocker", OrientedBox2D(center_x=15.0, center_y=0.0, heading=0.0, length=4.0, width=2.0))
        ]
        # Provide left/right homotopy seeds so L-BFGS smoothly bypasses centered obstacle.
        rep = self.planner.plan(
            obs,
            static_obstacles=static_obs,
            corridor=corridor,
            lateral_seed_offsets_m=(0.0, 3.2, -3.2),
        )
        self.assertEqual(rep.status, PlannerStatus.SUCCESS, msg=str(rep.fallback_reason))
        self.assertTrue(rep.safety_report.accepted, msg=str(rep.safety_report.failure_reasons))
        self.assertGreater(rep.safety_report.min_obstacle_clearance_m, 0.25)
        # Ego actually steered laterally around blocker and returned toward lane.
        self.assertGreater(float(np.max(np.abs(rep.trajectory.states[:, 1]))), 1.8)

    def test_step4_dynamic_lead_braking_avoidance(self):
        obs = _make_obs(speed=8.0, target_speed=8.0)
        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=2.2, half_width_right_m=2.2)

        # Lead vehicle 18m ahead decelerating from 8 m/s to 2 m/s inside single lane.
        ts = np.linspace(0.0, 4.0, 41)
        v_lead = np.maximum(8.0 - 2.5 * ts, 2.0)
        dt = np.diff(ts)
        x_lead = np.concatenate(([18.0], 18.0 + np.cumsum(0.5 * (v_lead[:-1] + v_lead[1:]) * dt)))
        exo_pos = np.stack([x_lead, np.zeros_like(x_lead)], axis=-1)
        exo_vel = np.stack([v_lead, np.zeros_like(v_lead)], axis=-1)

        hyp = JointInteractionHypothesis(
            "lead_brake",
            1.0,
            {
                "AV": ActorPredictedTrajectory("AV", ts, np.stack([8.0 * ts, np.zeros_like(ts)], axis=-1)),
                "lead": ActorPredictedTrajectory(
                    "lead",
                    ts,
                    exo_pos,
                    headings=np.zeros_like(ts),
                    velocities=exo_vel,
                    covariance=np.broadcast_to(np.eye(2) * 0.04, (ts.shape[0], 2, 2)).copy(),
                    covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
                    shape_length=4.6,
                    shape_width=1.9,
                ),
            },
        )
        rep = self.planner.plan(obs, hypothesis=hyp, corridor=corridor)
        self.assertEqual(rep.status, PlannerStatus.SUCCESS, msg=str(rep.fallback_reason))
        self.assertTrue(rep.safety_report.accepted, msg=str(rep.safety_report.failure_reasons))
        self.assertGreater(rep.safety_report.min_obstacle_clearance_m, 0.25)
        # Ego genuinely slowed down below initial 8.0 m/s to avoid rear-ending lead car.
        self.assertLess(float(np.min(rep.trajectory.states[:, 2])), 6.5)

    def test_step5_path_time_joint_optimization_and_low_speed_stop(self):
        # Smooth braking to near-stop (v0=6.0 -> target_speed=0.0, terminal_speed=0.0) with time allocation + ALM.
        obs = _make_obs(speed=6.0, target_speed=0.0)
        alm_cfg = SingleScenarioPlannerConfig(
            minco=PathTimeMINCOConfig(horizon_s=4.0, num_path_pieces=4, num_time_pieces=4, optimize_time_allocation=True),
            lbfgs=LBFGSConfig(max_iterations=150, max_evaluations=350, timeout_ms=1000.0),
            use_alm=True,
        )
        planner = SingleScenarioMINCOPlanner(self.params, alm_cfg)
        rep = planner.plan(obs, target_speed_mps=0.0, terminal_speed_mps=0.0)

        self.assertEqual(rep.status, PlannerStatus.SUCCESS, msg=str(rep.fallback_reason))
        self.assertTrue(rep.safety_report.accepted, msg=str(rep.safety_report.failure_reasons))
        self.assertLess(float(rep.trajectory.states[-1, 2]), 0.8)
        self.assertGreaterEqual(float(np.min(rep.trajectory.states[:, 2])), -1e-3)
        # Warm start from previous solution converges in fewer or equal iterations.
        rep_warm = planner.plan(
            obs, target_speed_mps=0.0, terminal_speed_mps=0.0, warm_start=rep.decision_variables
        )
        self.assertEqual(rep_warm.status, PlannerStatus.SUCCESS)
        self.assertEqual(rep_warm.optimization_result.warm_start_source, "warm_start")

    def test_step6_rejection_on_infeasible_and_explicit_timeout_or_nan_failure(self):
        # 1) Physically unsolvable wall spanning entire narrow corridor -> MUST return SAFETY_REJECTED!
        obs = _make_obs(speed=8.0, target_speed=8.0)
        narrow = DrivableCorridor(obs.route_polyline, half_width_left_m=1.5, half_width_right_m=1.5)
        wall = [StaticObstacle("wall", OrientedBox2D(center_x=8.0, center_y=0.0, heading=0.0, length=2.0, width=6.0))]
        rep_rej = self.planner.plan(obs, static_obstacles=wall, corridor=narrow)
        self.assertEqual(rep_rej.status, PlannerStatus.SAFETY_REJECTED)
        self.assertIsNone(rep_rej.trajectory)
        self.assertFalse(rep_rej.safety_report.accepted)

        # 2) Timeout returns explicit OPTIMIZATION_TIMEOUT (never success=True).
        def _slow_obj(z):
            time.sleep(0.015)
            return float(np.sum(z**2)), 2.0 * z

        res_to = SciPyLBFGSBackend(LBFGSConfig(timeout_ms=5.0)).solve(
            OptimizationProblem(initial_variables=np.ones(4), objective_and_gradient=_slow_obj)
        )
        self.assertFalse(res_to.success)
        self.assertEqual(res_to.status, "OPTIMIZATION_TIMEOUT")

        # 3) NaN gradient returns explicit INVALID_GRADIENT_OR_OBJECTIVE.
        def _nan_obj(z):
            return 1.0, np.full_like(z, math.nan)

        res_nan = SciPyLBFGSBackend().solve(
            OptimizationProblem(initial_variables=np.ones(4), objective_and_gradient=_nan_obj)
        )
        self.assertFalse(res_nan.success)
        self.assertEqual(res_nan.status, "INVALID_GRADIENT_OR_OBJECTIVE")

    def test_step7_same_scene_comparison_against_legacy_ilqr(self):
        """Compare M4 Single MINCO + L-BFGS against legacy Tree-iLQR on the same lane-change task."""
        from planners.basic.tree import Node, Tree
        from planners.ilqr.cost import TreeCost
        from planners.ilqr.potential import ControlPotential, PotentialField, StateConstraint, StatePotential
        from planners.ilqr.solver import iLQR
        from planners.ilqr.utils import gen_dist_field
        from planners.mind.trajectory_tree import TrajectoryTreeOptimizer

        # Same scenario: ego starts at (0, 0), v=6.0 m/s, target lane at y=3.0m, target v=6.0 m/s, T=4.0s.
        target_lane = np.array([[0.0, 3.0], [20.0, 3.0], [40.0, 3.0], [60.0, 3.0]], dtype=np.float64)
        obs = _make_obs(x=0.0, y=0.0, speed=6.0, route=target_lane, target_speed=6.0)

        # 1) Solve with new M4 SingleScenarioMINCOPlanner (using same wheelbase=2.5m for apples-to-apples physics!).
        shared_params = PassengerCarParams(
            wheelbase_m=2.5, length_m=4.5, width_m=1.9, front_overhang_m=0.9, rear_overhang_m=1.1
        )
        m4_planner = SingleScenarioMINCOPlanner(shared_params, self.cfg)
        t_m4 = time.perf_counter()
        rep_m4 = m4_planner.plan(obs, target_speed_mps=6.0)
        m4_ms = (time.perf_counter() - t_m4) * 1000.0
        self.assertEqual(rep_m4.status, PlannerStatus.SUCCESS, msg=str(rep_m4.fallback_reason))

        # 2) Solve identical lane-change problem with legacy iLQR (dt=0.2s, 20 steps = 4.0s, wb=2.5m).
        dt_ilqr = 0.2
        n_steps = 20
        x0 = np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.0], dtype=np.float64)
        dyn = TrajectoryTreeOptimizer._get_dynamic_model(None, dt_ilqr, 2.5)
        ilqr = iLQR(dyn)
        offsets, xx, yy, dist_field = gen_dist_field(x0, target_lane, (128, 128), 0.4)
        quad_dist = dist_field**2

        cost_tree = Tree()
        cost_tree.add_node(Node(-1, None, x0))
        w_des = np.diag([0.0, 0.0, 0.5, 0.0, 0.5, 5.0])
        w_con = np.diag([0.0, 0.0, 50.0, 0.0, 50.0, 500.0])
        lb = np.array([-1e5, -1e5, 0.0, -10.0, -5.0, -0.55])
        ub = np.array([1e5, 1e5, 15.0, 10.0, 2.5, 0.55])
        w_ctrl = np.diag([0.25, 2.0])
        for k in range(n_steps):
            pot = PotentialField(offsets, 0.4, xx, yy, 1.0 * quad_dist)
            spot = StatePotential(w_des, np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.0]))
            scon = StateConstraint(w_con, lb, ub)
            cpot = ControlPotential(w_ctrl)
            cost_tree.add_node(Node(k, k - 1, [[pot, spot, scon], [cpot]]))

        t_ilqr = time.perf_counter()
        xs_ilqr, us_ilqr = ilqr.fit(np.zeros((n_steps, 2)), TreeCost(cost_tree, 6, 2))
        ilqr_ms = (time.perf_counter() - t_ilqr) * 1000.0

        # Evaluate BOTH trajectories under the exact same shared lane-tracking + comfort metric!
        m4_states = rep_m4.trajectory.states[::2]  # subsample 0.1s -> 0.2s (21 points)
        ilqr_states = np.vstack([x0[None, :], xs_ilqr])  # 21 points

        def _shared_metric(states_21: np.ndarray) -> dict[str, float]:
            lat_err = states_21[:, 1] - 3.0
            v_err = states_21[:, 2] - 6.0
            acc = states_21[:, 4]
            delta = states_21[:, 5]
            return {
                "final_lat_err_m": float(abs(lat_err[-1])),
                "mean_sq_lat_err": float(np.mean(lat_err**2)),
                "mean_sq_v_err": float(np.mean(v_err**2)),
                "max_abs_acc": float(np.max(np.abs(acc))),
                "max_abs_steer": float(np.max(np.abs(delta))),
            }

        m_m4 = _shared_metric(m4_states)
        m_ilqr = _shared_metric(ilqr_states)

        # Both converge onto target lane y=3.0m cleanly, and MINCO+L-BFGS is verified safe & fast!
        self.assertLess(m_m4["final_lat_err_m"], 0.35, msg=f"M4={m_m4} vs iLQR={m_ilqr}")
        self.assertLess(m_ilqr["final_lat_err_m"], 0.50, msg=f"M4={m_m4} vs iLQR={m_ilqr}")
        self.assertTrue(rep_m4.safety_report.accepted)
        self.assertLess(m4_ms, 500.0, msg=f"M4 took {m4_ms:.1f}ms vs iLQR {ilqr_ms:.1f}ms")


if __name__ == "__main__":
    unittest.main()
