"""Unit tests for M1 ScenarioTree probability conservation, terminals, and serialization."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.scenario import (
    ChildExpansionSpec,
    NodeStatus,
    ScenarioTree,
    ScenarioTreeInvariantError,
    TerminalReason,
    scenario_tree_from_json,
    scenario_tree_to_json,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    CovarianceSemantics,
    JointInteractionHypothesis,
)


def _dummy_hypothesis(mode_id: str, prob: float, t0: float = 0.0, steps: int = 5) -> JointInteractionHypothesis:
    ts = t0 + np.arange(1, steps + 1, dtype=np.float64) * 0.2
    pos = np.stack([ts * 5.0, np.zeros_like(ts)], axis=-1)
    cov = np.broadcast_to(np.eye(2) * 0.04, (steps, 2, 2)).copy()
    traj = ActorPredictedTrajectory(
        actor_id="AV",
        timestamps=ts,
        positions=pos,
        covariance=cov,
        covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
    )
    return JointInteractionHypothesis(
        mode_id=mode_id,
        conditional_probability=prob,
        actor_trajectories={"AV": traj},
        interaction_tags={"test"},
    )


class TestScenarioTreeCore(unittest.TestCase):
    """Probability conservation, terminal semantics, and serialization round-trip."""

    def test_multilevel_conservation_with_merge_prune_and_residual(self):
        tree = ScenarioTree(root_id="root", root_timestamp=0.0, coordinate_frame="world")
        self.assertEqual(tree.root.joint_probability, 1.0)
        self.assertEqual(tree.root.status, NodeStatus.ACTIVE)

        # Level 1: two children where c1 merged two modes (0.45 + 0.15 = 0.60),
        # c2 is safety-critical (0.30), 0.07 pruned, 0.03 residual -> sum = 1.00.
        c1, c2 = tree.expand_node(
            "root",
            [
                ChildExpansionSpec(
                    node_id="n_1_0",
                    hypothesis_id="m0",
                    conditional_probability=0.60,
                    branch_time_s=1.0,
                    timestamp=1.0,
                    segment_start_s=0.0,
                    segment_end_s=1.0,
                    topology_signature="ego_first",
                    merged_from=["m0", "m3"],
                    merged_probability_mass=0.15,
                    hypothesis=_dummy_hypothesis("m0", 0.60, t0=0.0),
                ),
                ChildExpansionSpec(
                    node_id="n_1_1",
                    hypothesis_id="m1",
                    conditional_probability=0.30,
                    branch_time_s=1.0,
                    timestamp=1.0,
                    segment_start_s=0.0,
                    segment_end_s=1.0,
                    topology_signature="exo_first",
                    safety_critical=True,
                    hypothesis=_dummy_hypothesis("m1", 0.30, t0=0.0),
                ),
            ],
            pruned_mass=0.07,
            residual_mass=0.03,
        )
        self.assertEqual(tree.root.status, NodeStatus.EXPANDED)
        self.assertAlmostEqual(c1.joint_probability, 0.60, places=6)
        self.assertAlmostEqual(c2.joint_probability, 0.30, places=6)
        self.assertEqual(c1.merged_from, ["m0", "m3"])
        self.assertAlmostEqual(c1.merged_probability_mass, 0.15, places=6)
        self.assertEqual([n.node_id for n in tree.get_safety_critical_nodes()], ["n_1_1"])

        # Mark c2 terminal due to HORIZON_REACHED; expand c1 to level 2 with pruning.
        tree.mark_terminal("n_1_1", TerminalReason.HORIZON_REACHED)
        c1_a, c1_b = tree.expand_node(
            "n_1_0",
            [
                ChildExpansionSpec(
                    node_id="n_2_0",
                    hypothesis_id="m0_a",
                    conditional_probability=0.70,
                    branch_time_s=2.0,
                    timestamp=2.0,
                    segment_start_s=1.0,
                    segment_end_s=2.0,
                    topology_signature="ego_first->clear",
                    hypothesis=_dummy_hypothesis("m0_a", 0.70, t0=1.0),
                ),
                ChildExpansionSpec(
                    node_id="n_2_1",
                    hypothesis_id="m0_b",
                    conditional_probability=0.20,
                    branch_time_s=2.0,
                    timestamp=2.0,
                    segment_start_s=1.0,
                    segment_end_s=2.0,
                    topology_signature="ego_first->yield",
                    safety_critical=True,
                    hypothesis=_dummy_hypothesis("m0_b", 0.20, t0=1.0),
                ),
            ],
            pruned_mass=0.10,
            residual_mass=0.0,
        )
        # Mark level-2 leaves terminal with MAX_DEPTH (fixes legacy LEG-02!).
        tree.mark_terminal("n_2_0", TerminalReason.MAX_DEPTH)
        tree.mark_terminal("n_2_1", TerminalReason.NODE_BUDGET)

        self.assertAlmostEqual(c1_a.joint_probability, 0.60 * 0.70, places=6)  # 0.42
        self.assertAlmostEqual(c1_b.joint_probability, 0.60 * 0.20, places=6)  # 0.12

        # All terminal leaves (HORIZON_REACHED, MAX_DEPTH, NODE_BUDGET) are collected!
        terminal_ids = {n.node_id for n in tree.get_terminal_leaves()}
        self.assertEqual(terminal_ids, {"n_1_1", "n_2_0", "n_2_1"})
        self.assertEqual(tree.get_active_leaves(), [])

        audit = tree.audit_probability_conservation()
        self.assertTrue(audit.is_conserved, msg=str(audit.errors))
        # Leaf mass: 0.30 + 0.42 + 0.12 = 0.84
        # Pruned mass: 1.0*0.07 + 0.60*0.10 = 0.13
        # Residual mass: 1.0*0.03 = 0.03 -> Total = 1.00
        self.assertAlmostEqual(audit.leaf_joint_mass, 0.84, places=6)
        self.assertAlmostEqual(audit.pruned_joint_mass, 0.13, places=6)
        self.assertAlmostEqual(audit.residual_joint_mass, 0.03, places=6)
        self.assertAlmostEqual(audit.total_accounted_mass, 1.0, places=6)

        path = [n.node_id for n in tree.get_path_to_root("n_2_1")]
        self.assertEqual(path, ["root", "n_1_0", "n_2_1"])

    def test_dropped_probability_mass_rejected_leg03_prevention(self):
        tree = ScenarioTree()
        # Dropping 0.40 merged probability mass without accounting must fail.
        with self.assertRaises(ScenarioTreeInvariantError):
            tree.expand_node(
                "root",
                [
                    ChildExpansionSpec(
                        node_id="n_1_0",
                        hypothesis_id="m0",
                        conditional_probability=0.60,
                        branch_time_s=1.0,
                        timestamp=1.0,
                        segment_start_s=0.0,
                        segment_end_s=1.0,
                    )
                ],
                pruned_mass=0.0,
                residual_mass=0.0,
            )
        # Tree remains clean and unmodified on rejected expansion.
        self.assertEqual(tree.size(), 1)
        self.assertEqual(tree.root.status, NodeStatus.ACTIVE)

    def test_all_children_pruned_conserves_probability_mass(self):
        tree = ScenarioTree()
        created = tree.expand_node(
            "root",
            [],
            pruned_mass=0.85,
            residual_mass=0.15,
            empty_reason=TerminalReason.NO_VALID_CHILDREN,
        )
        self.assertEqual(created, [])
        self.assertEqual(tree.root.status, NodeStatus.TERMINAL)
        self.assertEqual(tree.root.terminal_reason, TerminalReason.NO_VALID_CHILDREN)
        self.assertEqual(tree.get_terminal_leaves(include_empty=False), [])
        self.assertEqual(len(tree.get_terminal_leaves(include_empty=True)), 1)

        audit = tree.audit_probability_conservation()
        self.assertTrue(audit.is_conserved, msg=str(audit.errors))
        self.assertAlmostEqual(audit.leaf_joint_mass, 0.0, places=6)
        self.assertAlmostEqual(audit.pruned_joint_mass, 0.85, places=6)
        self.assertAlmostEqual(audit.residual_joint_mass, 0.15, places=6)
        self.assertAlmostEqual(audit.total_accounted_mass, 1.0, places=6)

    def test_invalid_status_transitions_rejected(self):
        tree = ScenarioTree()
        tree.mark_terminal("root", TerminalReason.EMPTY_PREDICTION)
        with self.assertRaises(ScenarioTreeInvariantError):
            tree.expand_node("root", [], pruned_mass=1.0)
        with self.assertRaises(ScenarioTreeInvariantError):
            tree.mark_terminal("root", TerminalReason.MAX_DEPTH)

    def test_deterministic_json_round_trip_and_tamper_detection(self):
        tree = ScenarioTree(root_id="root", root_timestamp=4.0, metadata={"demo": "demo_1"})
        tree.expand_node(
            "root",
            [
                ChildExpansionSpec(
                    node_id="c0",
                    hypothesis_id="mode_0",
                    conditional_probability=0.75,
                    branch_time_s=5.0,
                    timestamp=5.0,
                    segment_start_s=4.0,
                    segment_end_s=5.0,
                    topology_signature="keep_lane",
                    merged_from=["mode_0", "mode_2"],
                    merged_probability_mass=0.20,
                    hypothesis=_dummy_hypothesis("mode_0", 0.75, t0=4.0),
                ),
                ChildExpansionSpec(
                    node_id="c1",
                    hypothesis_id="mode_1",
                    conditional_probability=0.20,
                    branch_time_s=5.0,
                    timestamp=5.0,
                    segment_start_s=4.0,
                    segment_end_s=5.0,
                    topology_signature="cut_in",
                    safety_critical=True,
                    hypothesis=_dummy_hypothesis("mode_1", 0.20, t0=4.0),
                ),
            ],
            pruned_mass=0.05,
        )
        tree.mark_terminal("c0", TerminalReason.ONE_SHOT_PROVIDER)
        tree.mark_terminal("c1", TerminalReason.ONE_SHOT_PROVIDER)

        json1 = scenario_tree_to_json(tree, include_trajectories=True)
        restored = scenario_tree_from_json(json1)
        json2 = scenario_tree_to_json(restored, include_trajectories=True)
        self.assertEqual(json1, json2)

        audit = restored.audit_probability_conservation()
        self.assertTrue(audit.is_conserved)
        np.testing.assert_allclose(
            restored.get_node("c1").hypothesis.actor_trajectories["AV"].positions,
            tree.get_node("c1").hypothesis.actor_trajectories["AV"].positions,
        )

        # Tampering with probability breaks conservation and fails deserialization.
        tampered = json1.replace('"conditional_probability": 0.2', '"conditional_probability": 0.05')
        with self.assertRaises(ScenarioTreeInvariantError):
            scenario_tree_from_json(tampered)


if __name__ == "__main__":
    unittest.main()
