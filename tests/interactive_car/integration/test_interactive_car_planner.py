"""M6 end-to-end integration tests for InteractiveCarPlanner and native Simulator integration."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.planner import (
    InteractiveCarPlanner,
    InteractiveCarPlannerConfig,
)
from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
)
from planners.interactive_car.types import (
    ActorObservation,
    EgoObservation,
    ObservationFrame,
    PlannerStatus,
)
from planners.interactive_car.vehicle import ExtendedKinematicBicycle


class TestInteractiveCarPlannerIntegration(unittest.TestCase):
    """End-to-end receding-horizon planning, fallback, warm start, and native Simulator tests."""

    def setUp(self) -> None:
        self.cfg = InteractiveCarPlannerConfig.from_json(
            ROOT / "configs" / "interactive_car" / "planner.json"
        )

    def test_receding_horizon_multi_cycle_with_mock_provider(self):
        provider = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="lead_braking", supports_conditioned=False)
        )
        planner = InteractiveCarPlanner(self.cfg, provider)
        bicycle = ExtendedKinematicBicycle(self.cfg.vehicle)

        route = np.array([[0.0, 0.0], [60.0, 0.0], [120.0, 0.0]], dtype=np.float64)
        ego_state = np.array([0.0, 0.0, 7.0, 0.0, 0.0, 0.0], dtype=np.float64)
        lead_x = 22.0
        lead_v = 7.0
        dt = 0.1

        success_cycles = 0
        warm_used = False
        for step in range(5):
            t = step * dt
            obs = ObservationFrame(
                timestamp=t,
                coordinate_frame="world",
                ego=EgoObservation(
                    timestamp=t,
                    x=float(ego_state[0]),
                    y=float(ego_state[1]),
                    heading=float(ego_state[3]),
                    speed=float(ego_state[2]),
                    acceleration=float(ego_state[4]),
                    steering_angle=float(ego_state[5]),
                ),
                actors=[
                    ActorObservation(
                        actor_id="lead",
                        actor_type="vehicle",
                        timestamp=t,
                        x=lead_x,
                        y=0.0,
                        heading=0.0,
                        vx=lead_v,
                        vy=0.0,
                        length=4.6,
                        width=1.9,
                        is_valid=True,
                    )
                ],
                route_polyline=route,
                source_id="m6_rh_test",
                target_speed_mps=7.0,
            )
            out = planner.plan_cycle(obs)
            self.assertEqual(out.result.status, PlannerStatus.SUCCESS, msg=str(out.result.fallback_reason))
            self.assertFalse(out.used_fallback)
            success_cycles += 1
            if step > 0 and out.tree_report.optimization_result.warm_start_source == "warm_start":
                warm_used = True

            # Advance vehicle state via RK4 toward commanded [a, delta].
            cmd = out.control
            jerk = np.clip((cmd.acceleration_mps2 - ego_state[4]) / dt, -4.0, 4.0)
            sr = np.clip((cmd.steering_angle_rad - ego_state[5]) / dt, -0.5, 0.5)
            ego_state = bicycle.propagate_rk4(
                ego_state, np.array([jerk, sr]), dt, clamp_reverse_speed=True
            )
            lead_v = max(lead_v - 2.0 * dt, 1.0)
            lead_x += lead_v * dt

        self.assertEqual(success_cycles, 5)
        self.assertTrue(warm_used, "Consecutive consistent cycles should utilize warm start")

    def test_explicit_fallback_on_empty_prediction_and_branch_mismatch_detection(self):
        # 1) Empty prediction triggers explicit fallback without faking SUCCESS.
        empty_planner = InteractiveCarPlanner(
            self.cfg,
            DeterministicMockProvider(MockScenarioConfig(scenario_kind="empty")),
        )
        route = np.array([[0.0, 0.0], [50.0, 0.0]], dtype=np.float64)
        obs0 = ObservationFrame(
            timestamp=0.0,
            coordinate_frame="world",
            ego=EgoObservation(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0),
            actors=[],
            route_polyline=route,
            source_id="fb_test",
            target_speed_mps=6.0,
        )
        out_fb = empty_planner.plan_cycle(obs0)
        self.assertEqual(out_fb.result.status, PlannerStatus.NO_PREDICTION)
        self.assertTrue(out_fb.used_fallback)
        self.assertIsNone(out_fb.result.selected_trajectory)
        self.assertEqual(out_fb.control.source, "fallback")
        self.assertLess(out_fb.control.acceleration_mps2, 0.0)

        # 2) Large state jump invalidates warm-start consistency cleanly.
        ok_planner = InteractiveCarPlanner(
            self.cfg,
            DeterministicMockProvider(MockScenarioConfig(scenario_kind="straight", supports_conditioned=False)),
        )
        out1 = ok_planner.plan_cycle(obs0)
        self.assertEqual(out1.result.status, PlannerStatus.SUCCESS)

        obs_jumped = ObservationFrame(
            timestamp=0.1,
            coordinate_frame="world",
            ego=EgoObservation(0.1, 10.0, 5.0, 0.0, 6.0, 0.0, 0.0),
            actors=[],
            route_polyline=route,
            source_id="jump_test",
            target_speed_mps=6.0,
        )
        out2 = ok_planner.plan_cycle(obs_jumped)
        self.assertIsNotNone(out2.consistency_warning)
        self.assertIn("mismatch", out2.consistency_warning)

    def test_tier1_verified_prefix_reuse_and_tier2_on_unsafe_wall(self):
        from planners.interactive_car.safety import StaticObstacle
        from planners.interactive_car.trajectory.tree_problem import TreeMINCOPlanReport
        from planners.interactive_car.vehicle import OrientedBox2D

        provider = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="straight", supports_conditioned=False)
        )
        planner = InteractiveCarPlanner(self.cfg, provider)
        route = np.array([[0.0, 0.0], [60.0, 0.0]], dtype=np.float64)
        obs0 = ObservationFrame(
            timestamp=0.0,
            coordinate_frame="world",
            ego=EgoObservation(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0),
            actors=[],
            route_polyline=route,
            source_id="tier1_test",
            target_speed_mps=6.0,
        )
        out0 = planner.plan_cycle(obs0)
        self.assertEqual(out0.result.status, PlannerStatus.SUCCESS)

        # Simulate a transient solver rejection at t=0.1s while ego remains consistent on the open road:
        # Tier-1 should re-verify and reuse the remaining verified shared prefix smoothly.
        orig_plan = planner.tree_planner.plan
        planner.tree_planner.plan = lambda *a, **kw: TreeMINCOPlanReport(
            status=PlannerStatus.OPTIMIZATION_TIMEOUT,
            shared_prefix_trajectory=None,
            scenario_trajectories={},
            shared_prefix_rollout_error_m=float("inf"),
            branch_continuity_max_errors={},
            cost_breakdown=None,
            optimization_result=None,
            scenario_safety_reports={},
            optimized_scenario_ids=(),
            verified_scenario_ids=(),
            tree_minco=None,
            decision_variables=None,
            edge_topology_signatures={},
            elapsed_ms=5.0,
            fallback_reason="OPTIMIZATION_TIMEOUT",
        )
        obs1 = ObservationFrame(
            timestamp=0.1,
            coordinate_frame="world",
            ego=EgoObservation(0.1, 0.6, 0.0, 0.0, 6.0, 0.0, 0.0),
            actors=[],
            route_polyline=route,
            source_id="tier1_test",
            target_speed_mps=6.0,
        )
        out1 = planner.plan_cycle(obs1)
        self.assertTrue(out1.used_fallback)
        self.assertEqual(out1.control.source, "verified_prefix_reuse")
        self.assertIn("tier1_verified_prefix_reuse", out1.result.fallback_reason)

        # Now place an unavoidable wall right ahead on the remaining prefix -> Tier-1 MUST reject it
        # via SafetyVerifier and drop cleanly to Tier-2 braking fallback!
        wall = [StaticObstacle("wall", OrientedBox2D(2.5, 0.0, 0.0, 1.5, 6.0))]
        obs2 = ObservationFrame(
            timestamp=0.2,
            coordinate_frame="world",
            ego=EgoObservation(0.2, 1.2, 0.0, 0.0, 6.0, 0.0, 0.0),
            actors=[],
            route_polyline=route,
            source_id="tier1_test",
            target_speed_mps=6.0,
        )
        out2 = planner.plan_cycle(obs2, static_obstacles=wall)
        self.assertTrue(out2.used_fallback)
        self.assertEqual(out2.control.source, "fallback")
        self.assertLess(out2.control.acceleration_mps2, 0.0)
        planner.tree_planner.plan = orig_plan

    def test_native_existing_simulator_runs_interactive_car_agent_on_argo2_demo_1(self):
        from planners.interactive_car.agent_adapter import InteractiveCarAgent
        from simulator import Simulator

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(ROOT))
            sim = Simulator("configs/interactive_car/demo_1.json")
            sim.render = False
            # 225 steps = 4.5s (4.0s replay warm-up + 5 real 10 Hz planning cycles).
            sim.sim_horizon = 225
            sim.init_sim()
            sim.run_sim()
        finally:
            os.chdir(prev_cwd)

        av_agents = [a for a in sim.agents if isinstance(a, InteractiveCarAgent)]
        self.assertEqual(len(av_agents), 1)
        av = av_agents[0]
        self.assertEqual(len(sim.frames), 225)
        self.assertGreaterEqual(len(av.cycle_history), 5)
        for cyc in av.cycle_history:
            self.assertTrue(np.isfinite(cyc.control.as_array()).all())
            self.assertGreater(cyc.result.planning_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
