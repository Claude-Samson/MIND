"""Unit and M0-fixture parity tests for M2 decoupled AIME."""

from __future__ import annotations

import json
import math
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
    PruningConfig,
    compute_relative_angle_topology,
    prune_and_merge_hypotheses,
)
from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
)
from planners.interactive_car.prediction.adapters import (
    LegacyFixturePredictionProvider,
)
from planners.interactive_car.scenario import (
    TerminalReason,
    scenario_tree_from_json,
    scenario_tree_to_json,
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


def _make_obs(
    actors: list[ActorObservation] | None = None,
    ts: float = 0.0,
) -> ObservationFrame:
    return ObservationFrame(
        timestamp=ts,
        coordinate_frame="world",
        ego=EgoObservation(
            timestamp=ts,
            x=0.0,
            y=0.0,
            heading=0.0,
            speed=8.0,
            acceleration=0.0,
            steering_angle=0.0,
        ),
        actors=[] if actors is None else actors,
        route_polyline=np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]], dtype=np.float64),
        source_id="aime_unit_test",
        target_speed_mps=8.0,
    )


def _make_actor(
    actor_id: str = "exo_1",
    x: float = 15.0,
    y: float = 3.5,
    vx: float = 6.0,
    vy: float = 0.0,
) -> ActorObservation:
    return ActorObservation(
        actor_id=actor_id,
        actor_type="vehicle",
        timestamp=0.0,
        x=x,
        y=y,
        heading=0.0,
        vx=vx,
        vy=vy,
        length=4.5,
        width=1.9,
        is_valid=True,
    )


def _make_traj(
    actor_id: str,
    positions: np.ndarray,
    *,
    t0: float = 0.0,
    dt: float = 0.1,
    sigmas: np.ndarray | None = None,
) -> ActorPredictedTrajectory:
    n = positions.shape[0]
    ts = t0 + np.arange(1, n + 1, dtype=np.float64) * dt
    if sigmas is None:
        sigmas = np.full(n, 0.1, dtype=np.float64)
    cov = np.zeros((n, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = sigmas**2
    cov[:, 1, 1] = sigmas**2
    return ActorPredictedTrajectory(
        actor_id=actor_id,
        timestamps=ts,
        positions=positions.astype(np.float64),
        covariance=cov,
        covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
    )


class TestAIMEProbabilityAndPruning(unittest.TestCase):
    """Correctness tests for LEG-03 (merge mass), LEG-04 (lane prune), and order guards."""

    def test_merge_aggregates_probability_mass_fixing_leg03(self):
        n = 20
        ego_pos = np.stack([np.linspace(1.0, 20.0, n), np.zeros(n)], axis=-1)
        exo_pos = np.stack([np.linspace(15.0, 34.0, n), np.full(n, 3.5)], axis=-1)

        h0 = JointInteractionHypothesis(
            mode_id="m0",
            conditional_probability=0.6,
            actor_trajectories={"AV": _make_traj("AV", ego_pos), "exo_1": _make_traj("exo_1", exo_pos)},
        )
        h1 = JointInteractionHypothesis(
            mode_id="m1",
            conditional_probability=0.4,
            actor_trajectories={"AV": _make_traj("AV", ego_pos), "exo_1": _make_traj("exo_1", exo_pos + 0.05)},
        )
        batch = PredictionBatch(
            request_id="r1",
            parent_context_id=None,
            hypotheses=[h0, h1],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.1,
            provider_name="test",
            provider_version="0.1",
        )

        # Strict mode aggregates merged mass: 0.6 + 0.4 = 1.0!
        strict_res = prune_and_merge_hypotheses(batch, config=PruningConfig(preserve_merged_probability=True))
        self.assertEqual(len(strict_res.retained), 1)
        self.assertAlmostEqual(strict_res.retained[0].conditional_probability, 1.0, places=6)
        self.assertAlmostEqual(strict_res.retained[0].merged_probability_mass, 0.4, places=6)
        self.assertEqual(strict_res.retained[0].merged_from, ["m0", "m1"])
        self.assertAlmostEqual(strict_res.dropped_merge_mass, 0.0, places=6)
        self.assertTrue(strict_res.accounting.is_conserved)

        # Legacy diagnostic mode reproduces dropped merge mass (0.4) transparently!
        legacy_res = prune_and_merge_hypotheses(batch, config=PruningConfig(preserve_merged_probability=False))
        self.assertEqual(len(legacy_res.retained), 1)
        self.assertAlmostEqual(legacy_res.retained[0].conditional_probability, 0.6, places=6)
        self.assertAlmostEqual(legacy_res.dropped_merge_mass, 0.4, places=6)
        self.assertAlmostEqual(legacy_res.pruned_probability_mass, 0.4, places=6)
        self.assertTrue(legacy_res.accounting.is_conserved)

    def test_conflicting_passing_order_modes_are_not_merged(self):
        n = 20
        ego_pos = np.stack([np.linspace(1.0, 20.0, n), np.zeros(n)], axis=-1)
        exo_pos = np.stack([np.linspace(10.0, 25.0, n), np.full(n, 3.0)], axis=-1)

        h_ego_first = JointInteractionHypothesis(
            mode_id="ego_first_mode",
            conditional_probability=0.55,
            actor_trajectories={"AV": _make_traj("AV", ego_pos), "exo_1": _make_traj("exo_1", exo_pos)},
            interaction_tags={"crossing", "ego_first"},
        )
        h_exo_first = JointInteractionHypothesis(
            mode_id="exo_first_mode",
            conditional_probability=0.45,
            actor_trajectories={"AV": _make_traj("AV", ego_pos), "exo_1": _make_traj("exo_1", exo_pos)},
            interaction_tags={"crossing", "exo_first"},
        )
        batch = PredictionBatch(
            request_id="r_order",
            parent_context_id=None,
            hypotheses=[h_ego_first, h_exo_first],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.1,
            provider_name="test",
            provider_version="0.1",
        )

        res = prune_and_merge_hypotheses(batch, config=PruningConfig(require_same_order_tags_for_merge=True))
        self.assertEqual(len(res.retained), 2, "Modes with distinct passing order must not be merged")
        self.assertTrue(res.accounting.is_conserved)

    def test_target_lane_pruning_protects_safety_critical_fixing_leg04(self):
        n = 20
        route = np.array([[0.0, 0.0], [50.0, 0.0]], dtype=np.float64)
        # Nominal stays on lane; evasive defensive swerve ends 15m off lane (> 10m threshold).
        nominal_ego = np.stack([np.linspace(1.0, 20.0, n), np.zeros(n)], axis=-1)
        evasive_ego = np.stack([np.linspace(1.0, 20.0, n), np.linspace(0.0, 15.0, n)], axis=-1)
        exo_close = np.stack([np.linspace(10.0, 20.0, n), np.linspace(2.0, 14.0, n)], axis=-1)

        h_nom = JointInteractionHypothesis(
            mode_id="nominal",
            conditional_probability=0.98,
            actor_trajectories={"AV": _make_traj("AV", nominal_ego), "exo_1": _make_traj("exo_1", exo_close)},
        )
        h_evasive = JointInteractionHypothesis(
            mode_id="defensive_evasive",
            conditional_probability=0.02,
            actor_trajectories={"AV": _make_traj("AV", evasive_ego), "exo_1": _make_traj("exo_1", exo_close)},
            interaction_tags={"safety_critical", "cut_in"},
        )
        batch = PredictionBatch(
            request_id="r_lane",
            parent_context_id=None,
            hypotheses=[h_nom, h_evasive],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.1,
            provider_name="test",
            provider_version="0.1",
        )

        # Strict soft_signal keeps evasive branch and attaches distance/relevance metadata.
        soft_res = prune_and_merge_hypotheses(
            batch, route_polyline=route, config=PruningConfig(target_lane_pruning_mode="soft_signal")
        )
        kept_ids = {c.hypothesis.mode_id for c in soft_res.retained}
        self.assertEqual(kept_ids, {"nominal", "defensive_evasive"})

        # Even under hard_prune, protect_safety_critical=True refuses to delete safety-critical branch!
        hard_protected = prune_and_merge_hypotheses(
            batch,
            route_polyline=route,
            config=PruningConfig(target_lane_pruning_mode="hard_prune", protect_safety_critical=True),
        )
        self.assertIn("defensive_evasive", {c.hypothesis.mode_id for c in hard_protected.retained})

        # Per-node budget cap (max_children_per_node=1) prioritizes safety_critical ahead of pure prob!
        budget_res = prune_and_merge_hypotheses(
            batch,
            route_polyline=route,
            config=PruningConfig(max_children_per_node=1, protect_safety_critical=True),
        )
        self.assertEqual(len(budget_res.retained), 1)
        self.assertEqual(budget_res.retained[0].hypothesis.mode_id, "defensive_evasive")
        self.assertTrue(budget_res.accounting.is_conserved)

    def test_unnormalized_batch_preserves_residual_mass(self):
        n = 10
        ego_pos = np.stack([np.linspace(1.0, 10.0, n), np.zeros(n)], axis=-1)
        h0 = JointInteractionHypothesis("m0", 0.5, {"AV": _make_traj("AV", ego_pos)}, {"ego_first"})
        h1 = JointInteractionHypothesis("m1", 0.3, {"AV": _make_traj("AV", ego_pos)}, {"exo_first"})
        batch = PredictionBatch(
            request_id="r_unnorm",
            parent_context_id=None,
            hypotheses=[h0, h1],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.1,
            provider_name="test",
            provider_version="0.1",
            probability_normalized=False,
        )
        res = prune_and_merge_hypotheses(batch)
        self.assertAlmostEqual(res.residual_probability_mass, 0.2, places=6)
        self.assertTrue(res.accounting.is_conserved)

    def test_zero_distance_topology_produces_no_nan(self):
        n = 10
        same_pos = np.stack([np.linspace(0.0, 9.0, n), np.zeros(n)], axis=-1)
        h = JointInteractionHypothesis(
            mode_id="overlap",
            conditional_probability=1.0,
            actor_trajectories={"AV": _make_traj("AV", same_pos), "exo_1": _make_traj("exo_1", same_pos)},
        )
        topo = compute_relative_angle_topology(h)
        self.assertTrue(math.isfinite(topo.cumulative_angle_changes["exo_1"]))
        self.assertEqual(topo.overall_min_clearance_m, 0.0)


class TestAIMEBranchPolicyAndExplorer(unittest.TestCase):
    """Tests for configurable branch policy, recursive branching, budgets, and edge cases."""

    def test_configurable_covariance_growth_policy_fixing_leg05(self):
        n = 30
        pos = np.stack([np.linspace(1.0, 30.0, n), np.zeros(n)], axis=-1)
        # Linear sigma from 0.1 to 3.0 -> ratio vs index 1 (~0.2) exceeds 5 at step 10, exceeds 9 at step 18.
        sigmas = np.linspace(0.1, 3.0, n)
        h = JointInteractionHypothesis("m0", 1.0, {"AV": _make_traj("AV", pos, sigmas=sigmas)})

        p_low = CovarianceGrowthBranchPolicy(
            BranchPolicyConfig(covariance_growth_ratio=5.0, check_step_stride=1)
        )
        p_high = CovarianceGrowthBranchPolicy(
            BranchPolicyConfig(covariance_growth_ratio=9.0, check_step_stride=2)
        )
        d_low = p_low.decide(h, depth=1, remaining_steps=30)
        d_high = p_high.decide(h, depth=1, remaining_steps=30)

        self.assertTrue(d_low.should_branch)
        self.assertTrue(d_high.should_branch)
        self.assertLess(d_low.branch_step_index, d_high.branch_step_index)
        self.assertEqual(d_high.branch_step_index % 2, 0)
        self.assertIn("AV", d_low.affected_actor_ids)
        self.assertTrue(any("covariance_growth_ratio" in r for r in d_low.trigger_reasons))

    def test_recursive_conditioned_branching_and_max_depth_terminal_fixing_leg02(self):
        obs = _make_obs(actors=[_make_actor("exo_1", x=12.0, y=3.5)])
        # Fast covariance growth guarantees multi-level branching before 5.0s horizon.
        provider = DeterministicMockProvider(
            MockScenarioConfig(
                scenario_kind="cut_in",
                supports_conditioned=True,
                initial_sigma_m=0.1,
                covariance_growth_rate=1.8,
            )
        )
        cfg = AIMEConfig.strict(
            horizon_s=5.0,
            sample_period_s=0.1,
            max_depth=2,
            max_total_nodes=32,
            max_leaf_nodes=16,
            branch_policy=BranchPolicyConfig(
                covariance_growth_ratio=3.0,
                check_step_stride=2,
                horizon_steps=50,
            ),
        )
        report = AIMEExplorer(cfg).explore(obs, provider)

        self.assertEqual(report.status, PlannerStatus.SUCCESS)
        self.assertEqual(report.max_depth_reached, 2)
        self.assertGreater(report.prediction_calls, 1)
        self.assertEqual(report.tree.get_active_leaves(), [])
        self.assertTrue(report.probability_audit.is_conserved, msg=str(report.probability_audit.errors))

        # Depth-2 leaves stopped by max_depth MUST be collected as valid terminal leaves (fixes LEG-02!).
        leaves = report.tree.get_terminal_leaves()
        self.assertGreater(len(leaves), 0)
        self.assertTrue(
            any(l.terminal_reason == TerminalReason.MAX_DEPTH for l in leaves),
            msg=f"Expected MAX_DEPTH terminal leaves, got {[l.terminal_reason for l in leaves]}",
        )

        # Deterministic JSON serialization round-trip on the explored tree.
        j1 = scenario_tree_to_json(report.tree, include_trajectories=True)
        restored = scenario_tree_from_json(j1)
        self.assertEqual(j1, scenario_tree_to_json(restored, include_trajectories=True))

    def test_one_shot_provider_does_not_fake_recursion(self):
        obs = _make_obs(actors=[_make_actor("exo_1")])
        provider = DeterministicMockProvider(
            MockScenarioConfig(
                scenario_kind="crossing",
                supports_conditioned=False,
                covariance_growth_rate=2.0,
            )
        )
        report = AIMEExplorer(AIMEConfig.strict(horizon_s=4.0, sample_period_s=0.1, max_depth=4)).explore(
            obs, provider
        )
        self.assertEqual(report.status, PlannerStatus.SUCCESS)
        self.assertEqual(report.prediction_calls, 1)
        self.assertEqual(report.max_depth_reached, 1)
        self.assertTrue(report.probability_audit.is_conserved)
        for leaf in report.tree.get_terminal_leaves():
            self.assertEqual(leaf.terminal_reason, TerminalReason.ONE_SHOT_PROVIDER)
            # Full horizon segment preserved rather than truncated for impossible re-prediction.
            self.assertEqual(leaf.hypothesis.num_steps, 40)

    def test_zero_exo_empty_prediction_all_pruned_and_budgets(self):
        # 1) Zero external actors -> valid ego-only tree.
        ego_only_obs = _make_obs(actors=[])
        p_straight = DeterministicMockProvider(MockScenarioConfig(scenario_kind="straight", supports_conditioned=False))
        r_ego = AIMEExplorer(AIMEConfig.strict(horizon_s=3.0, sample_period_s=0.1)).explore(ego_only_obs, p_straight)
        self.assertEqual(r_ego.status, PlannerStatus.SUCCESS)
        self.assertGreaterEqual(r_ego.terminal_leaf_count, 1)
        self.assertTrue(r_ego.probability_audit.is_conserved)

        # 2) Empty prediction -> explicit NO_PREDICTION (no crash).
        p_empty = DeterministicMockProvider(MockScenarioConfig(scenario_kind="empty"))
        r_empty = AIMEExplorer(AIMEConfig.strict()).explore(_make_obs([_make_actor()]), p_empty)
        self.assertEqual(r_empty.status, PlannerStatus.NO_PREDICTION)
        self.assertEqual(r_empty.terminal_leaf_count, 0)
        self.assertEqual(r_empty.tree.root.terminal_reason, TerminalReason.EMPTY_PREDICTION)
        self.assertTrue(r_empty.probability_audit.is_conserved)

        # 3) All modes pruned -> explicit NO_FEASIBLE_SCENARIO with conserved probability mass.
        strict_prune = PruningConfig(
            min_mode_probability=0.99,
            min_joint_probability=0.99,
            protect_safety_critical=False,
        )
        r_pruned = AIMEExplorer(AIMEConfig.strict(pruning=strict_prune)).explore(
            _make_obs([_make_actor()]), p_straight
        )
        self.assertEqual(r_pruned.status, PlannerStatus.NO_FEASIBLE_SCENARIO)
        self.assertEqual(r_pruned.terminal_leaf_count, 0)
        self.assertEqual(r_pruned.tree.root.terminal_reason, TerminalReason.NO_VALID_CHILDREN)
        self.assertTrue(r_pruned.probability_audit.is_conserved)
        self.assertAlmostEqual(r_pruned.probability_audit.pruned_joint_mass, 1.0, places=6)

        # 4) Node/call budgets enforce deterministic termination.
        p_cond = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="cut_in", supports_conditioned=True, covariance_growth_rate=2.0)
        )
        budget_cfg = AIMEConfig.strict(
            horizon_s=5.0,
            sample_period_s=0.1,
            max_depth=4,
            max_total_nodes=5,
            max_leaf_nodes=4,
            max_prediction_calls=2,
            branch_policy=BranchPolicyConfig(covariance_growth_ratio=2.5, check_step_stride=2, horizon_steps=50),
        )
        r_budget = AIMEExplorer(budget_cfg).explore(_make_obs([_make_actor()]), p_cond)
        self.assertEqual(r_budget.status, PlannerStatus.SUCCESS)
        self.assertLessEqual(r_budget.total_nodes, 5)
        self.assertLessEqual(r_budget.prediction_calls, 2)
        self.assertTrue(r_budget.probability_audit.is_conserved)
        self.assertEqual(r_budget.tree.get_active_leaves(), [])


class TestM0SamePredictionBatchParity(unittest.TestCase):
    """Compare new strict AIME and legacy-parity AIME against frozen M0 fixtures using identical PredictionBatch."""

    def test_all_8_m0_fixtures_same_prediction_batch_comparison(self):
        fixtures_dir = ROOT / "baselines" / "legacy_mind" / "fixtures"
        pred_files = sorted(fixtures_dir.glob("*_prediction.npz"))
        self.assertEqual(len(pred_files), 8)

        parity_explorer = AIMEExplorer(AIMEConfig.legacy_parity(preserve_merged_probability=False))
        strict_explorer = AIMEExplorer(AIMEConfig.strict(horizon_s=5.0, sample_period_s=0.1))

        exact_root_mode_matches = 0
        exact_branch_step_matches = 0
        total_legacy_trees_checked = 0

        for pred_npz in pred_files:
            provider = LegacyFixturePredictionProvider(pred_npz)
            obs = provider.observation

            rep_parity = parity_explorer.explore(obs, provider)
            rep_strict = strict_explorer.explore(obs, provider)

            self.assertEqual(rep_parity.status, PlannerStatus.SUCCESS, msg=pred_npz.name)
            self.assertEqual(rep_strict.status, PlannerStatus.SUCCESS, msg=pred_npz.name)
            self.assertTrue(rep_parity.probability_audit.is_conserved, msg=pred_npz.name)
            self.assertTrue(rep_strict.probability_audit.is_conserved, msg=pred_npz.name)

            # Strict mode never drops merged probability mass (unlike legacy parity).
            strict_root_prune = rep_strict.pruning_reports["root"]
            parity_root_prune = rep_parity.pruning_reports["root"]
            self.assertAlmostEqual(strict_root_prune.dropped_merge_mass, 0.0, places=6)
            self.assertGreaterEqual(
                rep_strict.probability_audit.leaf_joint_mass + 1e-6,
                rep_parity.probability_audit.leaf_joint_mass,
                msg=f"{pred_npz.name}: strict mode should retain at least as much mass as legacy parity",
            )

            # Load legacy M0 frozen scenario tree for direct root comparison.
            scen_json_path = pred_npz.with_name(pred_npz.name.replace("_prediction.npz", "_scenario_tree.json"))
            with open(scen_json_path, "r", encoding="utf-8") as f:
                legacy_meta = json.load(f)

            legacy_root_modes = {
                int(t["node_entries"][0]["key"].split("_")[-1]): int(t["node_entries"][0]["trajs_shape"][1])
                for t in legacy_meta["trees"]
            }
            parity_root_modes = {
                int(child.hypothesis.mode_id.split("_")[-1]): rep_parity.branch_decisions[child.node_id].branch_step_index
                for child in rep_parity.tree.get_children("root")
            }

            if set(legacy_root_modes.keys()) == set(parity_root_modes.keys()):
                exact_root_mode_matches += 1

            for mode_idx, legacy_dur in legacy_root_modes.items():
                total_legacy_trees_checked += 1
                if mode_idx in parity_root_modes:
                    # Parity branch step matches legacy root segment length closely.
                    if abs(parity_root_modes[mode_idx] - legacy_dur) <= 4:
                        exact_branch_step_matches += 1

            # Verify every strict leaf has an explicit terminal reason and passes JSON round-trip.
            for leaf in rep_strict.tree.get_leaf_nodes():
                self.assertIsNotNone(leaf.terminal_reason)
            restored = scenario_tree_from_json(scenario_tree_to_json(rep_strict.tree, include_trajectories=False))
            self.assertTrue(restored.audit_probability_conservation().is_conserved)

        # Expect strong parity agreement across all 8 frozen frames (root mode set & branch step).
        self.assertGreaterEqual(
            exact_root_mode_matches,
            6,
            msg=f"Only {exact_root_mode_matches}/8 frames matched legacy root modes exactly",
        )
        self.assertGreaterEqual(
            exact_branch_step_matches / max(total_legacy_trees_checked, 1),
            0.75,
            msg=f"Branch step parity too low: {exact_branch_step_matches}/{total_legacy_trees_checked}",
        )


if __name__ == "__main__":
    unittest.main()
