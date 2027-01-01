"""Unit tests for M3 Interaction-aware AIME (4 core interactions, passing-order merge guard,
ego strategy sensitivity, and irrelevant-covariance suppression)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.aime import (
    AIMEConfig,
    AIMEExplorer,
    BranchPolicyConfig,
    CovarianceGrowthBranchPolicy,
    EgoStrategySensitivityEvaluator,
    InteractionAwareBranchPolicy,
    InteractionBranchConfig,
    InteractionEventType,
    PassingOrder,
    PruningConfig,
    analyze_interaction_topology,
    detect_interaction_events,
    prune_and_merge_hypotheses,
)
from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
)
from planners.interactive_car.types import (
    ActorObservation,
    ActorPredictedTrajectory,
    CovarianceSemantics,
    EgoObservation,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
    PredictionBatch,
)
from planners.interactive_car.vehicle import PassengerCarParams


def _traj(
    actor_id: str,
    pos: np.ndarray,
    *,
    dt: float = 0.1,
    t0: float = 0.0,
    sigmas: np.ndarray | None = None,
) -> ActorPredictedTrajectory:
    n = pos.shape[0]
    ts = t0 + np.arange(1, n + 1, dtype=np.float64) * dt
    vel = np.vstack([np.diff(pos, axis=0) / dt, np.diff(pos, axis=0)[-1:] / dt])
    spd = np.linalg.norm(vel, axis=-1)
    hdg = np.where(spd > 1e-3, np.arctan2(vel[:, 1], vel[:, 0]), 0.0)
    if sigmas is None:
        sigmas = np.full(n, 0.15, dtype=np.float64)
    cov = np.zeros((n, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = sigmas**2
    cov[:, 1, 1] = sigmas**2
    return ActorPredictedTrajectory(
        actor_id=actor_id,
        timestamps=ts,
        positions=pos.astype(np.float64),
        headings=hdg,
        velocities=vel,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
        shape_length=4.6,
        shape_width=1.9,
    )


def _obs(ego_speed: float = 8.0, actors: list[ActorObservation] | None = None) -> ObservationFrame:
    return ObservationFrame(
        timestamp=0.0,
        coordinate_frame="world",
        ego=EgoObservation(
            timestamp=0.0,
            x=0.0,
            y=0.0,
            heading=0.0,
            speed=ego_speed,
            acceleration=0.0,
            steering_angle=0.0,
        ),
        actors=actors or [],
        route_polyline=np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]]),
        source_id="m3_test",
        target_speed_mps=ego_speed,
    )


class TestFourCoreInteractionDetectors(unittest.TestCase):
    """Detect Cut-in, Crossing, Merge/Yield, and Lead Braking purely from raw trajectories."""

    def test_detect_cut_in(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Adjacent exo starts at y=3.2m, cuts into y=0.0m around t=2.0s ahead of ego.
        tau = np.clip(t / 2.5, 0.0, 1.0)
        exo_y = 3.2 * (1.0 - (3.0 * tau**2 - 2.0 * tau**3))
        exo_p = np.stack([8.0 + 7.5 * t, exo_y], axis=-1)

        hyp = JointInteractionHypothesis(
            "raw_cut_in", 1.0, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_p)}
        )
        events = detect_interaction_events(hyp)
        self.assertTrue(any(e.event_type == InteractionEventType.CUT_IN for e in events), msg=str(events))

    def test_detect_crossing_with_three_distinct_passing_orders(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        # Ego goes +x from x=0 to x=32, passing conflict point (16, 0) at t=2.0s.
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)

        # Mode A: Exo crosses x=16 from y=-10 at 10 m/s -> arrives at (16, 0) at t=1.0s (EXO_FIRST).
        exo_a = np.stack([np.full(n, 16.0), -10.0 + 10.0 * t], axis=-1)
        # Mode B: Exo crosses x=16 from y=-20 at 6.5 m/s -> arrives at (16, 0) at t=3.1s (EGO_FIRST).
        exo_b = np.stack([np.full(n, 16.0), -20.0 + 6.5 * t], axis=-1)
        # Mode C: Exo crosses x=16 from y=-16 at 8.0 m/s -> arrives at (16, 0) at t=2.0s (SIMULTANEOUS).
        exo_c = np.stack([np.full(n, 16.0), -16.0 + 8.0 * t], axis=-1)

        ev_a = detect_interaction_events(
            JointInteractionHypothesis("A", 0.4, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_a)})
        )
        ev_b = detect_interaction_events(
            JointInteractionHypothesis("B", 0.4, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_b)})
        )
        ev_c = detect_interaction_events(
            JointInteractionHypothesis("C", 0.2, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_c)})
        )
        self.assertEqual(ev_a[0].event_type, InteractionEventType.CROSSING_CONFLICT)
        self.assertEqual(ev_a[0].passing_order, PassingOrder.EXO_FIRST)
        self.assertEqual(ev_b[0].event_type, InteractionEventType.CROSSING_CONFLICT)
        self.assertEqual(ev_b[0].passing_order, PassingOrder.EGO_FIRST)
        self.assertEqual(ev_c[0].event_type, InteractionEventType.CROSSING_CONFLICT)
        self.assertEqual(ev_c[0].passing_order, PassingOrder.SIMULTANEOUS)

    def test_detect_merge_yield(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Angled ramp merge (~20 deg) converging onto (20, 0): exo slows to yield.
        ang = np.radians(20.0)
        s_exo = np.cumsum(np.maximum(7.0 - 2.2 * t, 1.0) * 0.1)
        exo_x = 12.0 + s_exo * np.cos(ang)
        exo_y = -4.5 + s_exo * np.sin(ang)
        exo_p = np.stack([exo_x, exo_y], axis=-1)

        hyp = JointInteractionHypothesis(
            "raw_merge", 1.0, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_p)}
        )
        events = detect_interaction_events(hyp)
        self.assertTrue(
            any(e.event_type == InteractionEventType.MERGE_YIELD for e in events),
            msg=str(events),
        )

    def test_detect_lead_braking(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Lead vehicle 18m ahead decelerates hard at -3.5 m/s^2 from 8 m/s to stop.
        v_lead = np.maximum(8.0 - 3.5 * t, 0.0)
        x_lead = 18.0 + np.cumsum(v_lead * 0.1)
        exo_p = np.stack([x_lead, np.zeros(n)], axis=-1)

        hyp = JointInteractionHypothesis(
            "raw_lead_brake", 1.0, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_p)}
        )
        events = detect_interaction_events(hyp)
        self.assertTrue(
            any(e.event_type == InteractionEventType.LEAD_BRAKING for e in events),
            msg=str(events),
        )


class TestInteractionTopologyStrategySensitivityAndBranching(unittest.TestCase):
    """Tests for Topology -> Strategy Sensitivity -> Adaptive Branching pipeline."""

    def test_distinct_passing_orders_not_merged_even_when_geometrically_close(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Three crossing modes with nearby conflict geometry but distinct passing orders:
        # A: exo arrives at t=1.4s (EXO_FIRST), B: ego passes first (exo at t=2.6s), C: simultaneous (t=2.0s).
        exo_a = np.stack([np.full(n, 16.0), -11.2 + 8.0 * t], axis=-1)
        exo_b = np.stack([np.full(n, 16.0), -20.8 + 8.0 * t], axis=-1)
        exo_c = np.stack([np.full(n, 16.0), -16.0 + 8.0 * t], axis=-1)

        batch = PredictionBatch(
            request_id="req_3modes",
            parent_context_id=None,
            hypotheses=[
                JointInteractionHypothesis("mode_A", 0.45, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_a)}),
                JointInteractionHypothesis("mode_B", 0.40, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_b)}),
                JointInteractionHypothesis("mode_C", 0.15, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_c)}),
            ],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.1,
            provider_name="test",
            provider_version="0.1",
        )
        res = prune_and_merge_hypotheses(
            batch,
            config=PruningConfig(use_interaction_topology=True, preserve_merged_probability=True),
        )
        self.assertEqual(len(res.retained), 3, "All 3 distinct passing-order modes must remain separate")
        self.assertTrue(res.accounting.is_conserved)
        sigs = {c.interaction_summary.signature for c in res.retained}
        self.assertEqual(len(sigs), 3)

    def test_ego_strategy_sensitivity_detects_divergent_first_stage_controls(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Mode 1: exo yields far away -> ego can accelerate/cruise freely.
        exo_yield = np.stack([np.full(n, 18.0), -15.0 + 1.0 * t], axis=-1)
        # Mode 2: exo crosses directly through (18, 0) at t~2.2s -> ego cruise collides, must brake!
        exo_cross = np.stack([np.full(n, 18.0), -17.6 + 8.0 * t], axis=-1)

        obs = _obs(ego_speed=8.0)
        hyps = [
            JointInteractionHypothesis("yield", 0.6, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_yield)}),
            JointInteractionHypothesis("cross", 0.4, {"AV": _traj("AV", ego_p), "exo_1": _traj("exo_1", exo_cross)}),
        ]
        params = PassengerCarParams.from_json(ROOT / "configs" / "interactive_car" / "vehicle.json")
        sens = EgoStrategySensitivityEvaluator(params).evaluate(obs, hyps)
        self.assertTrue(sens.strategy_sensitive, msg=sens.summary)
        self.assertTrue(sens.first_stage_control_changed, msg=sens.summary)
        self.assertNotEqual(sens.best_action_by_mode["yield"], sens.best_action_by_mode["cross"])

    def test_irrelevant_far_covariance_growth_does_not_trigger_spurious_branch(self):
        n = 40
        t = np.arange(1, n + 1) * 0.1
        ego_p = np.stack([8.0 * t, np.zeros(n)], axis=-1)
        # Far-away irrelevant exo 90m away with huge covariance explosion (0.1m -> 5.0m, 50x growth).
        far_exo_p = np.stack([90.0 + 2.0 * t, np.full(n, 35.0)], axis=-1)
        exploding_sigma = np.linspace(0.1, 5.0, n)

        hyp = JointInteractionHypothesis(
            "far_cov",
            1.0,
            {
                "AV": _traj("AV", ego_p, sigmas=np.full(n, 0.1)),
                "far_exo": _traj("far_exo", far_exo_p, sigmas=exploding_sigma),
            },
        )
        cov_only = CovarianceGrowthBranchPolicy(BranchPolicyConfig(covariance_growth_ratio=9.0))
        inter_policy = InteractionAwareBranchPolicy(InteractionBranchConfig(allow_uncorrelated_cov_branch=False))

        d_cov = cov_only.decide(hyp, depth=1, remaining_steps=40)
        d_inter = inter_policy.decide(hyp, depth=1, remaining_steps=40)

        self.assertTrue(d_cov.should_branch, "Pure covariance policy splits on irrelevant far actor")
        self.assertFalse(d_inter.should_branch, "Interaction-aware policy suppresses spurious far split")
        self.assertIn("no_interaction_or_strategy_sensitivity", d_inter.trigger_reasons)

    def test_end_to_end_interaction_aware_aime_explorer_on_cut_in_scenario(self):
        obs = _obs(
            ego_speed=8.0,
            actors=[
                ActorObservation(
                    actor_id="exo_1",
                    actor_type="vehicle",
                    timestamp=0.0,
                    x=10.0,
                    y=3.2,
                    heading=0.0,
                    vx=7.5,
                    vy=0.0,
                    length=4.6,
                    width=1.9,
                    is_valid=True,
                )
            ],
        )
        provider = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="cut_in", supports_conditioned=True, covariance_growth_rate=0.05)
        )
        params = PassengerCarParams.from_json(ROOT / "configs" / "interactive_car" / "vehicle.json")
        cfg = AIMEConfig.interaction_aware(horizon_s=4.0, sample_period_s=0.1, max_depth=2)
        report = AIMEExplorer(cfg, vehicle_params=params).explore(obs, provider)

        self.assertEqual(report.status, PlannerStatus.SUCCESS)
        self.assertTrue(report.probability_audit.is_conserved, msg=str(report.probability_audit.errors))
        self.assertIn("root", report.strategy_sensitivity)
        # Cut-in interaction triggers adaptive branching even when covariance growth is tiny (0.05)!
        self.assertGreater(report.prediction_calls, 1)
        self.assertEqual(report.max_depth_reached, 2)
        self.assertTrue(any(n.safety_critical for n in report.tree.nodes.values()))
        self.assertTrue(
            any(
                any("interaction_event:" in r or "ego_" in r for r in d.trigger_reasons)
                for d in report.branch_decisions.values()
            )
        )


if __name__ == "__main__":
    unittest.main()
