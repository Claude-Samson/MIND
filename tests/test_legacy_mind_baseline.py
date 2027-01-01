"""Regression and baseline validation tests for M0 legacy MIND baseline.

Uses only the Python standard library ``unittest`` plus the project's existing
runtime dependencies.  No original planner source file is modified.
"""

import json
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIXTURES = ROOT / "baselines" / "legacy_mind" / "fixtures"

CORE_DIFF_PATHS = [
    "planners/mind",
    "planners/ilqr",
    "planners/basic",
    "agent.py",
    "simulator.py",
    "configs/demo_1.json",
    "configs/demo_2.json",
    "configs/demo_3.json",
    "configs/demo_4.json",
    "run_sim.py",
    "requirements.txt",
]

# Baseline blob SHA anchors from PASSENGER_CAR_INTERACTIVE_PLANNING_DESIGN.md 1.8.
BASELINE_BLOB_SHAS = {
    "planners/mind/planner.py": "7d55d9887b089ff1269c8677ca7da030731b698c",
    "planners/mind/scenario_tree.py": "23d8ac895f10cd85428e97a423287409c18f0865",
    "planners/mind/trajectory_tree.py": "e754d4067373a85e0bb49b953f725fe3d96c16ee",
    "planners/ilqr/solver.py": "6637157109a554bf96c7cebda59e61d1c1a88490",
    "planners/ilqr/dynamics.py": "effc2fd0a3e9e74d7a28129eb38cd89080bae887",
    "planners/ilqr/cost.py": "8063f564e0cf9c0861a8b92252ff4ca0c8356694",
    "planners/basic/tree.py": "069cbc701ead410c2937a200d4425798fa56a96d",
    "agent.py": "67d817eaaea3924ac7fda547c7ef74eaa92c5a43",
    "simulator.py": "86d6487b4d12bab86bf3946d8a068443824683c1",
    "configs/demo_1.json": "185d350dec18bd3ba515e87a6d1556a7e83ccbd5",
    "requirements.txt": "af1b58ef18f8805fd9dfb336c1b872f6a9cdeaa8",
}


def _run_git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=str(ROOT), text=True, stderr=subprocess.PIPE
    )


class TestBaselineSourceFreeze(unittest.TestCase):
    """Test 1: original planner / simulator / config sources are untouched."""

    def test_git_diff_main_is_empty_for_core_paths(self):
        out = _run_git("diff", "main", "--", *CORE_DIFF_PATHS)
        self.assertEqual(out.strip(), "", msg="core legacy source differs from main")

    def test_baseline_blob_shas_match_design_anchors(self):
        for rel, expected in BASELINE_BLOB_SHAS.items():
            actual = _run_git("hash-object", rel).strip()
            self.assertEqual(actual, expected, msg=f"blob SHA changed for {rel}")


class TestLegacyMindDefectReproductions(unittest.TestCase):
    """Test 2: deterministic reproductions of documented legacy defects."""

    def test_leg01_leg07_empty_scenario_trees_raise_typeerror(self):
        from planners.mind.planner import MINDPlanner

        class _EmptyScenTreeGen:
            def reset(self):
                pass

            def set_target_lane(self, *args, **kwargs):
                pass

            def branch_aime(self, lcl_smp, agent_obs):
                return []

        planner = MINDPlanner.__new__(MINDPlanner)
        planner.scen_tree_gen = _EmptyScenTreeGen()
        planner.traj_tree_opt = None
        planner.state = np.zeros(4, dtype=np.float64)
        planner.ctrl = np.zeros(2, dtype=np.float64)
        planner.gt_tgt_lane = np.zeros((2, 2), dtype=np.float64)
        planner.agent_obs = {}

        lcl_smp = types.SimpleNamespace(
            target_lane=np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]),
            target_lane_info=[np.zeros(3) for _ in range(6)],
            target_velocity=5.0,
        )

        # len([]) < 0 is always False, so the planner falls through to
        # traj_trees[best_traj_idx] with best_traj_idx=None.
        with self.assertRaises(TypeError) as ctx:
            planner.plan(lcl_smp)
        self.assertIn("NoneType", str(ctx.exception))

    def test_leg02_max_depth_terminate_flag_not_collected_by_end_set(self):
        from planners.basic.tree import Node
        from planners.mind.scenario_tree import ScenarioData, ScenarioTreeGenerator

        gen = ScenarioTreeGenerator(
            torch.device("cpu"), None,
            config=types.SimpleNamespace(max_depth=0),
        )
        gen.reset()
        leaf = Node(
            "depth_limited",
            None,
            ScenarioData(None, None, branch_flag=False, end_flag=False,
                         terminate_flag=False),
        )
        gen.tree.add_node(leaf)
        self.assertEqual(leaf.depth, 0)
        gen.decide_branch()

        self.assertTrue(leaf.data.terminate_flag)
        self.assertFalse(leaf.data.end_flag)
        self.assertEqual(gen.get_end_set(), [])

    def test_leg03_prune_merge_drops_merged_mode_probability_mass(self):
        from planners.mind.scenario_tree import ScenarioTreeGenerator

        gen = ScenarioTreeGenerator(
            torch.device("cpu"), None,
            config=types.SimpleNamespace(tar_dist_thres=10.0),
        )
        gen.branch_depth = 1
        gen.target_lane = None
        gen.ego_idx = 0

        n_actors = 2
        horizon = 60
        data = {
            "ORIG": [torch.zeros(2)],
            "ROT": [torch.eye(2)],
            "TRAJS": [{
                "TRAJS_CTRS": torch.zeros(n_actors, 2),
                "TRAJS_VECS": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
                "TRAJS_TYPE": torch.zeros(n_actors, 50, 7),
                "TRAJS_TID": ["AV", "exo_1"],
                "TRAJS_CAT": ["av", "exo"],
            }],
            "TRAJS_POS_HIST": [torch.zeros(n_actors, 50, 2)],
            "TRAJS_ANG_HIST": [torch.zeros(n_actors, 50)],
            "TRAJS_VEL_HIST": [torch.zeros(n_actors, 50, 2)],
            "TRAJS_COV_HIST": [torch.full((n_actors, 50, 1), 1e-5)],
            "SCEN_ID": ["root"],
            "SCEN_PROB": [1.0],
            "CUR_T": [0],
            "END_T": [50],
            "TGT_PTS": [torch.zeros(11, 2)],
        }

        # Two modes with identical topology and probabilities 0.6 / 0.4.
        reg = torch.zeros(n_actors, 2, horizon, 5)
        reg[1, :, :, 0] = 1.0  # exo stays at a constant relative position
        reg[:, :, :, 2:] = 0.1  # finite covariance sigma
        vel = torch.zeros(n_actors, 2, horizon, 2)
        out = (
            [torch.tensor([[0.6, 0.4]])],
            [reg],
            [(vel, None, None)],
        )

        selected = gen.prune_merge(data, out)
        self.assertEqual(len(selected), 1, "similar modes should be merged into one")
        kept_prob = float(selected[0]["SCEN_PROB"])
        self.assertAlmostEqual(kept_prob, 0.6, places=5)
        # Probability mass of the merged-away mode (0.4) is lost, not conserved.
        self.assertLess(kept_prob, 0.999)


class TestFrozenBaselineFixtures(unittest.TestCase):
    """Test 3: frozen fixtures load, are complete, finite and structurally valid."""

    @classmethod
    def setUpClass(cls):
        summary_path = FIXTURES / "summary.json"
        if not summary_path.exists():
            raise AssertionError(f"missing frozen fixture summary: {summary_path}")
        with open(summary_path, "r", encoding="utf-8") as f:
            cls.summary = json.load(f)

    def _load_npz(self, path):
        self.assertTrue(path.exists(), msg=f"missing {path}")
        z = np.load(path, allow_pickle=False)
        for key in z.files:
            arr = z[key]
            if np.issubdtype(arr.dtype, np.number):
                self.assertTrue(np.isfinite(arr).all(),
                                msg=f"non-finite values in {path.name}:{key}")
        return z

    def test_summary_covers_all_demos_and_frame_budget(self):
        demos = self.summary.get("demos", {})
        for name in ("demo_1", "demo_2", "demo_3", "demo_4"):
            self.assertIn(name, demos, msg=f"missing demo {name} in fixture summary")
            frames = demos[name].get("selected_frames", [])
            self.assertGreaterEqual(len(frames), 2)
            self.assertLessEqual(len(frames), 3)
        total_frames = sum(len(demos[n]["selected_frames"]) for n in
                           ("demo_1", "demo_2", "demo_3", "demo_4"))
        self.assertGreaterEqual(total_frames, 8)
        self.assertLessEqual(total_frames, 12)
        roles = {
            f.get("role")
            for n in ("demo_1", "demo_2", "demo_3", "demo_4")
            for f in demos[n]["selected_frames"]
        }
        self.assertIn("enable_initial", roles)
        self.assertTrue("interaction_dense" in roles or "mid_late" in roles)

    def test_all_frozen_frame_files_load_and_validate(self):
        demos = self.summary["demos"]
        for demo_name in ("demo_1", "demo_2", "demo_3", "demo_4"):
            for frame in demos[demo_name]["selected_frames"]:
                files = frame["files"]
                self._validate_prediction(demo_name, frame, files)
                self._validate_scenario_tree(demo_name, frame, files)
                self._validate_traj_tree(demo_name, frame, files)

    def _validate_prediction(self, demo_name, frame, files):
        npz_path = FIXTURES / files["prediction_npz"]
        json_path = FIXTURES / files["prediction_json"]
        self.assertTrue(json_path.exists(), msg=f"missing {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        z = self._load_npz(npz_path)
        required = {
            "cls", "reg", "vel", "orig", "rot", "trajs_ctrs", "trajs_vecs",
            "ego_state", "ego_ctrl", "target_lane", "gt_target_lane",
        }
        self.assertTrue(required.issubset(set(z.files)),
                        msg=f"{npz_path.name} missing {required - set(z.files)}")
        cls = z["cls"]
        reg = z["reg"]
        vel = z["vel"]
        n_actors = int(meta["actor_count"])
        num_modes = int(meta["num_modes"])
        pred_len = int(meta["pred_len"])
        self.assertEqual(len(meta["actor_ids"]), n_actors)
        self.assertEqual(cls.ndim, 2)
        self.assertEqual(cls.shape[0], 1)
        self.assertEqual(cls.shape[1], num_modes)
        self.assertAlmostEqual(float(cls.sum()), 1.0, places=4)
        self.assertEqual(reg.shape, (n_actors, num_modes, pred_len, 5))
        self.assertEqual(vel.shape, (n_actors, num_modes, pred_len, 2))
        self.assertEqual(z["orig"].shape, (2,))
        self.assertEqual(z["rot"].shape, (2, 2))
        self.assertEqual(z["trajs_ctrs"].shape, (n_actors, 2))
        self.assertEqual(z["trajs_vecs"].shape, (n_actors, 2))
        self.assertEqual(z["ego_state"].shape, (4,))
        self.assertEqual(z["ego_ctrl"].shape, (2,))
        self.assertEqual(z["target_lane"].ndim, 2)
        self.assertEqual(z["target_lane"].shape[1], 2)
        for key in required:
            if z[key].dtype.kind == "f":
                self.assertEqual(z[key].dtype, np.float32,
                                 msg=f"{npz_path.name}:{key} not float32")

    def _validate_scenario_tree(self, demo_name, frame, files):
        npz_path = FIXTURES / files["scenario_tree_npz"]
        json_path = FIXTURES / files["scenario_tree_json"]
        self.assertTrue(json_path.exists(), msg=f"missing {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        z = self._load_npz(npz_path)
        required = {
            "scen_tree_offsets", "scen_node_keys", "scen_node_parent_local",
            "scen_node_depth", "scen_node_prob", "scen_node_duration",
            "scen_node_actor_count", "scen_node_is_leaf",
        }
        self.assertTrue(required.issubset(set(z.files)),
                        msg=f"{npz_path.name} missing {required - set(z.files)}")
        offsets = z["scen_tree_offsets"]
        num_trees = int(meta["num_trees"])
        self.assertEqual(len(offsets), num_trees + 1)
        self.assertEqual(int(offsets[0]), 0)
        self.assertEqual(int(offsets[-1]), int(meta["total_nodes"]))
        self.assertTrue(np.all(np.diff(offsets) >= 0))
        n_nodes = int(meta["total_nodes"])
        for key in ("scen_node_keys", "scen_node_parent_local", "scen_node_depth",
                    "scen_node_prob", "scen_node_duration", "scen_node_actor_count",
                    "scen_node_is_leaf"):
            self.assertEqual(len(z[key]), n_nodes, msg=f"{npz_path.name}:{key}")
        self.assertTrue(np.all(z["scen_node_prob"] >= 0.0))
        self.assertTrue(np.all(z["scen_node_depth"] >= 0))

        self.assertEqual(len(meta["trees"]), num_trees)
        for ti, tree in enumerate(meta["trees"]):
            start = int(offsets[ti])
            end = int(offsets[ti + 1])
            local_n = end - start
            self.assertEqual(int(tree["num_nodes"]), local_n)
            entries = tree["node_entries"]
            self.assertEqual(len(entries), local_n)
            roots = 0
            leaves_from_children = 0
            children_union = set()
            for local_idx, entry in enumerate(entries):
                self.assertEqual(int(entry["global_index"]), start + local_idx)
                parent = int(entry["parent_local_index"])
                if parent == -1:
                    roots += 1
                else:
                    self.assertGreaterEqual(parent, 0)
                    self.assertLess(parent, local_idx)
                children = entry["children_keys"]
                if not children:
                    leaves_from_children += 1
                for c in children:
                    children_union.add(c)
                for arr_name, arr_key in entry["arrays"].items():
                    self.assertIn(arr_key, z.files,
                                  msg=f"{npz_path.name} missing {arr_key}")
                    arr = z[arr_key]
                    if arr_name == "trajs":
                        self.assertEqual(list(arr.shape), entry["trajs_shape"])
                        self.assertEqual(arr.ndim, 3)
                        self.assertEqual(arr.shape[2], 2)
                        self.assertEqual(int(arr.shape[1]),
                                         int(z["scen_node_duration"][start + local_idx]))
                    elif arr_name == "covs":
                        self.assertEqual(list(arr.shape), entry["covs_shape"])
                    elif arr_name == "tgt_pts":
                        self.assertEqual(list(arr.shape), entry["tgt_pts_shape"])
            self.assertEqual(roots, 1, msg=f"{npz_path.name} tree {ti} root count")
            self.assertEqual(int(tree["num_leaves"]), leaves_from_children)
            # Normalized leaf probability mass should sum to ~1 per scenario tree.
            leaf_prob_sum = float(tree["leaf_prob_sum"])
            self.assertAlmostEqual(leaf_prob_sum, 1.0, places=4)
            # Verify leaf flags in npz agree with JSON structure.
            for local_idx, entry in enumerate(entries):
                expected_leaf = 1 if not entry["children_keys"] else 0
                self.assertEqual(int(z["scen_node_is_leaf"][start + local_idx]),
                                 expected_leaf)

    def _validate_traj_tree(self, demo_name, frame, files):
        npz_path = FIXTURES / files["traj_tree_npz"]
        json_path = FIXTURES / files["traj_tree_json"]
        self.assertTrue(json_path.exists(), msg=f"missing {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        z = self._load_npz(npz_path)
        required = {
            "traj_node_keys", "traj_node_parent_keys", "traj_node_parent_idx",
            "traj_node_depth", "traj_node_state", "traj_node_ctrl",
        }
        self.assertTrue(required.issubset(set(z.files)),
                        msg=f"{npz_path.name} missing {required - set(z.files)}")
        n_nodes = int(meta["num_nodes"])
        self.assertEqual(len(meta["nodes"]), n_nodes)
        self.assertEqual(z["traj_node_keys"].shape, (n_nodes,))
        self.assertEqual(z["traj_node_parent_keys"].shape, (n_nodes,))
        self.assertEqual(z["traj_node_parent_idx"].shape, (n_nodes,))
        self.assertEqual(z["traj_node_depth"].shape, (n_nodes,))
        self.assertEqual(z["traj_node_state"].shape, (n_nodes, 6))
        self.assertEqual(z["traj_node_ctrl"].shape, (n_nodes, 2))
        if n_nodes > 0:
            roots = 0
            for i, pidx in enumerate(z["traj_node_parent_idx"]):
                pidx = int(pidx)
                if pidx == -1:
                    roots += 1
                else:
                    self.assertGreaterEqual(pidx, 0)
                    self.assertLess(pidx, i)
            self.assertEqual(roots, 1)
        self.assertIsNotNone(meta.get("selected_traj_idx"))
        if meta.get("first_step_control") is not None:
            self.assertEqual(len(meta["first_step_control"]), 2)


if __name__ == "__main__":
    unittest.main()
