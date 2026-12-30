"""Non-invasive M0 legacy MIND baseline capture.

The original ``planners/mind`` and ``planners/ilqr`` sources are never edited.
Instead, this script instantiates the existing ``Simulator`` / ``MINDAgent`` /
``MINDPlanner`` objects and wraps selected instance methods at runtime to record:

1. prediction inputs/outputs and fixed single-frame snapshots;
2. AIME scenario-tree structure and statistics;
3. Tree-iLQR trajectory-tree structure and timings;
4. closed-loop execution, control and safety-distance statistics.
"""

import argparse
import copy
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DEMOS = ["demo_1", "demo_2", "demo_3", "demo_4"]
CHECKPOINT_EVERY = 10
COLLISION_DIST_THRESHOLDS = (2.0, 1.0)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _to_numpy_float32(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32, copy=True)
    return np.asarray(x, dtype=np.float32).copy()


def _scalar(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    if isinstance(x, np.ndarray):
        return float(x.reshape(-1)[0])
    return float(x)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _finite_or_none(arr):
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.size == 0:
        return None
    return bool(np.isfinite(a).all())


def _percentile_stats(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None,
                "mean": None, "min": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
    }


def _git(*args):
    try:
        out = subprocess.check_output(["git", *args], cwd=str(ROOT), text=True,
                                      stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def _environment_info():
    import av2
    import shapely
    import theano
    info = {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "av2": getattr(av2, "__version__", "unknown"),
        "shapely": shapely.__version__,
        "theano": theano.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_main_commit": _git("rev-parse", "main"),
        "git_branch": _git("branch", "--show-current"),
    }
    return info


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _scenario_node_data_arrays(node):
    """Return (prob, trajs, covs, tgt_pts) for a scenario-tree node."""
    d = node.data
    if not isinstance(d, (list, tuple)) or len(d) == 0:
        return None, None, None, None
    prob = _scalar(d[0])
    trajs = covs = tgt_pts = None
    if len(d) >= 2 and d[1] is not None:
        trajs = np.asarray(d[1], dtype=np.float32)
    if len(d) >= 3 and d[2] is not None:
        covs = np.asarray(d[2], dtype=np.float32)
    if len(d) >= 4 and d[3] is not None:
        tgt_pts = np.asarray(d[3], dtype=np.float32)
    return prob, trajs, covs, tgt_pts


def _scenario_tree_stats(tree):
    nodes = list(tree.nodes.values())
    leaves = tree.get_leaf_nodes()
    leaf_keys = {n.key for n in leaves}
    probs = []
    leaf_probs = []
    durations = []
    for n in nodes:
        prob, trajs, covs, tgt_pts = _scenario_node_data_arrays(n)
        if prob is not None:
            probs.append(prob)
            if n.key in leaf_keys:
                leaf_probs.append(prob)
        if trajs is not None and trajs.ndim >= 2:
            durations.append(int(trajs.shape[1]))
    max_depth = max((int(n.depth) for n in nodes), default=0)
    root = tree.get_root()
    root_prob = None
    if root.data is not None:
        try:
            root_prob = _scalar(root.data[0])
        except Exception:
            root_prob = None
    return {
        "num_nodes": int(len(nodes)),
        "max_depth": int(max_depth),
        "num_leaves": int(len(leaves)),
        "root_prob": root_prob,
        "leaf_prob_sum": float(sum(leaf_probs)) if leaf_probs else 0.0,
        "node_prob_sum": float(sum(probs)) if probs else 0.0,
        "segment_lengths": sorted(set(durations)),
        "min_segment_length": int(min(durations)) if durations else None,
        "max_segment_length": int(max(durations)) if durations else None,
    }


def serialize_scenario_trees(scen_trees, plan_index):
    """Serialize a list of scenario trees into (json_meta, npz_arrays)."""
    arrays = {}
    offsets = [0]
    node_keys = []
    parent_local = []
    depths = []
    probs = []
    durations = []
    actor_counts = []
    is_leaf = []
    trees_meta = []

    for ti, tree in enumerate(scen_trees):
        nodes = list(tree.nodes.values())
        key_to_local = {n.key: idx for idx, n in enumerate(nodes)}
        leaf_keys = {n.key for n in tree.get_leaf_nodes()}
        stats = _scenario_tree_stats(tree)
        node_entries = []
        for local_idx, node in enumerate(nodes):
            gidx = len(node_keys)
            prob, trajs, covs, tgt_pts = _scenario_node_data_arrays(node)
            node_keys.append(str(node.key))
            if node.parent_key is None:
                parent_local.append(-1)
            else:
                parent_local.append(int(key_to_local.get(node.parent_key, -1)))
            depths.append(int(node.depth))
            probs.append(float(prob) if prob is not None else 0.0)
            if trajs is not None and trajs.ndim >= 2:
                durations.append(int(trajs.shape[1]))
                actor_counts.append(int(trajs.shape[0]))
            else:
                durations.append(0)
                actor_counts.append(0)
            is_leaf.append(1 if node.key in leaf_keys else 0)

            array_names = {}
            if trajs is not None:
                k = f"node_{gidx}_trajs"
                arrays[k] = trajs.astype(np.float32, copy=False)
                array_names["trajs"] = k
            if covs is not None:
                k = f"node_{gidx}_covs"
                arrays[k] = covs.astype(np.float32, copy=False)
                array_names["covs"] = k
            if tgt_pts is not None:
                k = f"node_{gidx}_tgt_pts"
                arrays[k] = tgt_pts.astype(np.float32, copy=False)
                array_names["tgt_pts"] = k

            node_entries.append({
                "global_index": gidx,
                "key": str(node.key),
                "parent_key": None if node.parent_key is None else str(node.parent_key),
                "parent_local_index": parent_local[-1],
                "depth": int(node.depth),
                "children_keys": [str(c) for c in node.children_keys],
                "prob": float(prob) if prob is not None else None,
                "is_leaf": bool(node.key in leaf_keys),
                "trajs_shape": list(trajs.shape) if trajs is not None else None,
                "covs_shape": list(covs.shape) if covs is not None else None,
                "tgt_pts_shape": list(tgt_pts.shape) if tgt_pts is not None else None,
                "arrays": array_names,
            })
        offsets.append(len(node_keys))
        trees_meta.append({
            "tree_index": ti,
            "num_nodes": stats["num_nodes"],
            "max_depth": stats["max_depth"],
            "num_leaves": stats["num_leaves"],
            "root_prob": stats["root_prob"],
            "leaf_prob_sum": stats["leaf_prob_sum"],
            "node_prob_sum": stats["node_prob_sum"],
            "segment_lengths": stats["segment_lengths"],
            "min_segment_length": stats["min_segment_length"],
            "max_segment_length": stats["max_segment_length"],
            "node_entries": node_entries,
        })

    arrays.update({
        "scen_tree_offsets": np.asarray(offsets, dtype=np.int32),
        "scen_node_keys": np.asarray(node_keys, dtype="U128"),
        "scen_node_parent_local": np.asarray(parent_local, dtype=np.int32),
        "scen_node_depth": np.asarray(depths, dtype=np.int32),
        "scen_node_prob": np.asarray(probs, dtype=np.float32),
        "scen_node_duration": np.asarray(durations, dtype=np.int32),
        "scen_node_actor_count": np.asarray(actor_counts, dtype=np.int32),
        "scen_node_is_leaf": np.asarray(is_leaf, dtype=np.int8),
    })

    meta = {
        "plan_index": int(plan_index),
        "num_trees": int(len(scen_trees)),
        "total_nodes": int(len(node_keys)),
        "trees": trees_meta,
    }
    return meta, arrays


def serialize_traj_tree(traj_tree, plan_index, selected_traj_idx,
                        candidate_traj_node_counts, first_step_control):
    nodes = list(traj_tree.nodes.values())
    keys = []
    parent_keys = []
    parent_idx = []
    depths = []
    states = []
    ctrls = []
    node_entries = []
    key_to_idx = {}
    for node in nodes:
        key = int(node.key) if isinstance(node.key, (int, np.integer)) else node.key
        pkey = int(node.parent_key) if isinstance(node.parent_key, (int, np.integer)) else node.parent_key
        if pkey is None:
            pidx = -1
        else:
            pidx = int(key_to_idx.get(pkey, -2))
        keys.append(int(key) if isinstance(key, (int, np.integer)) else -999999)
        parent_keys.append(int(pkey) if isinstance(pkey, (int, np.integer)) else -999999)
        parent_idx.append(pidx)
        key_to_idx[key] = len(keys) - 1
        depths.append(int(node.depth))
        d = node.data
        state = np.zeros(6, dtype=np.float32)
        ctrl = np.zeros(2, dtype=np.float32)
        if isinstance(d, (list, tuple)) and len(d) >= 2:
            state = np.asarray(d[0], dtype=np.float32).reshape(-1)[:6]
            ctrl = np.asarray(d[1], dtype=np.float32).reshape(-1)[:2]
        states.append(state)
        ctrls.append(ctrl)
        node_entries.append({
            "key": key if isinstance(key, (int, str)) else str(key),
            "parent_key": pkey if isinstance(pkey, (int, str)) or pkey is None else str(pkey),
            "parent_local_index": int(pidx),
            "depth": int(node.depth),
            "children_keys": [
                int(c) if isinstance(c, (int, np.integer)) else str(c)
                for c in node.children_keys
            ],
        })
    arrays = {
        "traj_node_keys": np.asarray(keys, dtype=np.int32),
        "traj_node_parent_keys": np.asarray(parent_keys, dtype=np.int32),
        "traj_node_parent_idx": np.asarray(parent_idx, dtype=np.int32),
        "traj_node_depth": np.asarray(depths, dtype=np.int32),
        "traj_node_state": np.asarray(states, dtype=np.float32),
        "traj_node_ctrl": np.asarray(ctrls, dtype=np.float32),
    }
    max_depth = max((int(n.depth) for n in nodes), default=0)
    root = traj_tree.get_root()
    meta = {
        "plan_index": int(plan_index),
        "selected_traj_idx": None if selected_traj_idx is None else int(selected_traj_idx),
        "num_nodes": int(len(nodes)),
        "max_depth": int(max_depth),
        "num_leaves": int(len(traj_tree.get_leaf_nodes())),
        "root_key": int(root.key) if isinstance(root.key, (int, np.integer)) else str(root.key),
        "candidate_traj_node_counts": [int(c) for c in candidate_traj_node_counts],
        "first_step_control": None if first_step_control is None
        else [float(v) for v in first_step_control],
        "nodes": node_entries,
    }
    return meta, arrays


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(obj), f, ensure_ascii=False, indent=2, sort_keys=True)


def write_frame_files(base_dir, frame, demo_name):
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    plan_index = frame["plan_index"]
    base = f"{demo_name}_frame_{plan_index:03d}"
    files = {}

    pred = frame["root_prediction"]
    pred_npz = base_dir / f"{base}_prediction.npz"
    pred_json = base_dir / f"{base}_prediction.json"
    save_npz(pred_npz, pred["arrays"])
    pred_meta = dict(pred["meta"])
    pred_meta["plan_index"] = int(plan_index)
    pred_meta["role"] = frame.get("role")
    pred_meta["sim_time"] = frame["record"].get("sim_time")
    save_json(pred_json, pred_meta)
    files["prediction_npz"] = pred_npz.name
    files["prediction_json"] = pred_json.name

    scen = frame["scenario_tree"]
    scen_npz = base_dir / f"{base}_scenario_tree.npz"
    scen_json = base_dir / f"{base}_scenario_tree.json"
    save_npz(scen_npz, scen["arrays"])
    scen_meta = dict(scen["meta"])
    scen_meta["role"] = frame.get("role")
    scen_meta["sim_time"] = frame["record"].get("sim_time")
    save_json(scen_json, scen_meta)
    files["scenario_tree_npz"] = scen_npz.name
    files["scenario_tree_json"] = scen_json.name

    traj = frame["traj_tree"]
    traj_npz = base_dir / f"{base}_traj_tree.npz"
    traj_json = base_dir / f"{base}_traj_tree.json"
    save_npz(traj_npz, traj["arrays"])
    traj_meta = dict(traj["meta"])
    traj_meta["role"] = frame.get("role")
    traj_meta["sim_time"] = frame["record"].get("sim_time")
    save_json(traj_json, traj_meta)
    files["traj_tree_npz"] = traj_npz.name
    files["traj_tree_json"] = traj_json.name
    return files


# ---------------------------------------------------------------------------
# Capture session for one demo
# ---------------------------------------------------------------------------

class DemoCapture:
    def __init__(self, demo_name, config_path, max_steps, output_dir, freeze_dir=None):
        self.demo_name = demo_name
        self.config_path = str(config_path)
        self.max_steps = int(max_steps)
        self.output_dir = Path(output_dir)
        self.freeze_dir = Path(freeze_dir) if freeze_dir else None

        self.sim = None
        self.agent = None
        self.planner = None
        self.scen_tree_gen = None

        self.plan_records = []
        self.ego_steps = []
        self.fail_reasons = []
        self.root_pred_by_plan = {}
        self.retained_trees = {}       # plan_index -> (scen_trees, traj_tree)
        self.snapshots = {}            # plan_index -> dict
        self.last_trees = None
        self.last_plan_index = None
        self.densest_nonfirst_idx = None
        self.densest_nonfirst_count = -1

        self.current_plan_index = None
        self.current_lcl_smp = None
        self.current_pred_calls = []
        self.current_aime_time = None
        self.current_ilqr_time = 0.0
        self.current_traj_node_counts = []
        self.current_costs = []
        self.current_scen_trees = None
        self.current_root_snapshot = None
        self.current_ego_state = None
        self.current_ego_ctrl = None
        self.current_sim_time = None

        self.run_start_wall = None
        self.run_end_wall = None
        self.plan_call_count = 0
        self.plan_success_count = 0
        self.plan_failure_count = 0
        self.agent_plan_exceptions = []

    # -- wrapping -----------------------------------------------------------

    def setup(self):
        from simulator import Simulator
        from agent import MINDAgent

        self.sim = Simulator(self.config_path)
        # Disable expensive 3D rendering while keeping full physics + 10 Hz planning.
        self.sim.render = False
        self.sim.sim_horizon = self.max_steps
        self.sim.init_sim()

        for agt in self.sim.agents:
            if isinstance(agt, MINDAgent):
                self.agent = agt
                break
        if self.agent is None:
            raise RuntimeError(f"{self.demo_name}: MINDAgent not found")
        self.planner = self.agent.planner
        self.scen_tree_gen = self.planner.scen_tree_gen

        self._wrap_all()

    def _wrap_all(self):
        self._wrap_planner()
        self._wrap_scen_tree_gen()
        self._wrap_agent()

    def _wrap_planner(self):
        planner = self.planner
        orig_plan = planner.plan
        orig_get_traj_tree = planner.get_traj_tree
        orig_eval = planner.evaluate_traj_tree

        def wrapped_plan(lcl_smp):
            plan_index = len(self.plan_records)
            self.current_plan_index = plan_index
            self.current_lcl_smp = lcl_smp
            self.current_pred_calls = []
            self.current_aime_time = None
            self.current_ilqr_time = 0.0
            self.current_traj_node_counts = []
            self.current_costs = []
            self.current_scen_trees = None
            self.current_root_snapshot = None
            self.current_ego_state = _to_numpy_float32(lcl_smp.ego_agent.state)
            self.current_ego_ctrl = _to_numpy_float32(planner.ctrl)
            self.current_sim_time = float(getattr(lcl_smp.ego_agent, "timestep", 0.0))

            t0 = time.perf_counter()
            error = None
            result = None
            try:
                result = orig_plan(lcl_smp)
            except Exception as exc:  # noqa: BLE001 - record and re-raise
                error = exc
            elapsed = time.perf_counter() - t0

            if error is not None:
                record = self._make_plan_record(
                    plan_index=plan_index,
                    lcl_smp=lcl_smp,
                    result=None,
                    plan_time=elapsed,
                    is_success=False,
                    failure_reason=f"{type(error).__name__}: {error}",
                )
                self.plan_records.append(record)
                raise error

            is_success, ret_ctrl, trees = result
            record = self._make_plan_record(
                plan_index=plan_index,
                lcl_smp=lcl_smp,
                result=result,
                plan_time=elapsed,
                is_success=bool(is_success),
                failure_reason=None if is_success else "planner_returned_false",
            )
            self.plan_records.append(record)

            # Retain snapshot/tree data only for representative candidates.
            if self.current_root_snapshot is not None:
                self.root_pred_by_plan[plan_index] = self.current_root_snapshot
            self._maybe_retain_snapshot(plan_index, record, trees)
            return result

        def wrapped_get_traj_tree(scen_tree, lcl_smp):
            t0 = time.perf_counter()
            traj_tree, debug = orig_get_traj_tree(scen_tree, lcl_smp)
            dt = time.perf_counter() - t0
            self.current_ilqr_time += dt
            self.current_traj_node_counts.append(len(traj_tree.nodes))
            return traj_tree, debug

        def wrapped_eval(lcl_smp, traj_tree):
            cost = orig_eval(lcl_smp, traj_tree)
            self.current_costs.append(float(cost))
            return cost

        planner.plan = wrapped_plan
        planner.get_traj_tree = wrapped_get_traj_tree
        planner.evaluate_traj_tree = wrapped_eval

    def _wrap_scen_tree_gen(self):
        gen = self.scen_tree_gen
        orig_branch = gen.branch_aime
        orig_predict = gen.predict_scenes

        def wrapped_branch(lcl_smp, agent_obs):
            t0 = time.perf_counter()
            try:
                res = orig_branch(lcl_smp, agent_obs)
            finally:
                self.current_aime_time = time.perf_counter() - t0
            self.current_scen_trees = res
            return res

        def wrapped_predict(data):
            out = orig_predict(data)
            call_idx = len(self.current_pred_calls)
            summary = self._summarize_prediction_call(data, out)
            summary["plan_index"] = self.current_plan_index
            summary["call_index"] = call_idx
            self.current_pred_calls.append(summary)
            if call_idx == 0:
                self.current_root_snapshot = self._capture_prediction_snapshot(data, out)
            return out

        gen.branch_aime = wrapped_branch
        gen.predict_scenes = wrapped_predict

    def _wrap_agent(self):
        agent = self.agent
        orig_agent_plan = agent.plan
        orig_update_state = agent.update_state

        def wrapped_agent_plan():
            self.plan_call_count += 1
            try:
                is_success, res = orig_agent_plan()
            except Exception as exc:  # noqa: BLE001 - keep simulator alive to record failure
                reason = f"{type(exc).__name__}: {exc}"
                self.agent_plan_exceptions.append({
                    "plan_index": self.current_plan_index,
                    "reason": reason,
                    "traceback": traceback.format_exc(),
                })
                self.plan_failure_count += 1
                self.fail_reasons.append(reason)
                return False, None
            if is_success:
                self.plan_success_count += 1
            else:
                self.plan_failure_count += 1
                self.fail_reasons.append("planner_returned_false")
            return is_success, res

        def wrapped_update_state(dt):
            res = orig_update_state(dt)
            self.ego_steps.append({
                "sim_time": float(getattr(agent, "timestep", 0.0)),
                "state": np.asarray(agent.state, dtype=np.float64).copy(),
                "ctrl": np.asarray(agent.ctrl, dtype=np.float64).copy(),
                "is_enable": bool(getattr(agent, "is_enable", False)),
            })
            return res

        agent.plan = wrapped_agent_plan
        agent.update_state = wrapped_update_state

    # -- capture helpers ----------------------------------------------------

    def _summarize_prediction_call(self, data, out):
        batch_size = len(data["ORIG"])
        inputs = []
        for i in range(batch_size):
            trajs = data["TRAJS"][i]
            tid = list(trajs["TRAJS_TID"])
            cat = list(trajs["TRAJS_CAT"])
            orig = _to_numpy_float32(data["ORIG"][i]).tolist()
            rot = _to_numpy_float32(data["ROT"][i]).tolist()
            inputs.append({
                "actor_count": len(tid),
                "track_ids": [str(t) for t in tid],
                "categories": [str(c) for c in cat],
                "orig": orig,
                "rot": rot,
            })
        outputs = []
        for i in range(batch_size):
            cls = out[0][i]
            reg = out[1][i]
            vel = out[2][i][0]
            outputs.append({
                "cls_shape": list(cls.shape),
                "cls": _to_numpy_float32(cls).reshape(-1).tolist(),
                "reg_shape": list(reg.shape),
                "vel_shape": list(vel.shape),
                "cls_finite": bool(torch.isfinite(cls).all().item()),
                "reg_finite": bool(torch.isfinite(reg).all().item()),
                "vel_finite": bool(torch.isfinite(vel).all().item()),
            })
        return {
            "batch_size": int(batch_size),
            "inputs": inputs,
            "outputs": outputs,
        }

    def _capture_prediction_snapshot(self, data, out):
        trajs = data["TRAJS"][0]
        tid = [str(t) for t in trajs["TRAJS_TID"]]
        cat = [str(c) for c in trajs["TRAJS_CAT"]]
        arrays = {
            "cls": _to_numpy_float32(out[0][0]),
            "reg": _to_numpy_float32(out[1][0]),
            "vel": _to_numpy_float32(out[2][0][0]),
            "orig": _to_numpy_float32(data["ORIG"][0]),
            "rot": _to_numpy_float32(data["ROT"][0]),
            "trajs_ctrs": _to_numpy_float32(trajs["TRAJS_CTRS"]),
            "trajs_vecs": _to_numpy_float32(trajs["TRAJS_VECS"]),
            "ego_state": _to_numpy_float32(self.current_ego_state),
            "ego_ctrl": _to_numpy_float32(self.current_ego_ctrl),
        }
        target_lane = getattr(self.scen_tree_gen, "target_lane", None)
        gt_target_lane = getattr(self.planner, "gt_tgt_lane", None)
        arrays["target_lane"] = _to_numpy_float32(target_lane) \
            if target_lane is not None else np.zeros((0, 2), dtype=np.float32)
        arrays["gt_target_lane"] = _to_numpy_float32(gt_target_lane) \
            if gt_target_lane is not None else np.zeros((0, 2), dtype=np.float32)
        meta = {
            "plan_index": int(self.current_plan_index) if self.current_plan_index is not None else -1,
            "pred_call_index": 0,
            "batch_size": 1,
            "actor_count": len(tid),
            "actor_ids": tid,
            "actor_categories": cat,
            "num_modes": int(arrays["cls"].shape[-1]),
            "pred_len": int(arrays["reg"].shape[2]) if arrays["reg"].ndim >= 3 else None,
            "sim_time": self.current_sim_time,
            "device": str(self.planner.device),
            "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                       for k, v in arrays.items()},
        }
        return {"arrays": arrays, "meta": meta}

    def _make_plan_record(self, plan_index, lcl_smp, result, plan_time,
                          is_success, failure_reason):
        scen_trees = self.current_scen_trees or []
        tree_stats = [_scenario_tree_stats(t) for t in scen_trees]
        selected_idx = None
        if self.current_costs:
            selected_idx = int(np.argmin(np.asarray(self.current_costs)))
        first_ctrl = None
        traj_tree = None
        if result is not None and result[2] is not None:
            ret_ctrl = result[1]
            if ret_ctrl is not None:
                first_ctrl = np.asarray(ret_ctrl, dtype=np.float32).reshape(-1).tolist()
            try:
                traj_tree = result[2][1][0]
            except Exception:
                traj_tree = None
        traj_node_count = len(traj_tree.nodes) if traj_tree is not None else None
        return {
            "plan_index": int(plan_index),
            "sim_time": self.current_sim_time,
            "is_success": bool(is_success),
            "failure_reason": failure_reason,
            "aime_time_s": self.current_aime_time,
            "ilqr_time_s": float(self.current_ilqr_time),
            "plan_time_s": float(plan_time),
            "prediction_call_count": len(self.current_pred_calls),
            "prediction_calls": self.current_pred_calls,
            "scen_tree_count": len(scen_trees),
            "scen_tree_stats": tree_stats,
            "traj_tree_node_count": int(traj_node_count) if traj_node_count is not None else None,
            "candidate_traj_node_counts": [int(c) for c in self.current_traj_node_counts],
            "selected_traj_idx": selected_idx,
            "first_step_control": first_ctrl,
            "ego_state": self.current_ego_state.tolist() if self.current_ego_state is not None else None,
            "ego_ctrl": self.current_ego_ctrl.tolist() if self.current_ego_ctrl is not None else None,
        }

    def _maybe_retain_snapshot(self, plan_index, record, trees):
        # Determine actor count for root call.
        root_actor_count = None
        if self.current_pred_calls:
            inputs = self.current_pred_calls[0].get("inputs", [])
            if inputs:
                root_actor_count = int(inputs[0].get("actor_count", 0))
        is_new_dense = False
        if plan_index > 0 and root_actor_count is not None:
            if root_actor_count > self.densest_nonfirst_count:
                self.densest_nonfirst_count = root_actor_count
                self.densest_nonfirst_idx = plan_index
                is_new_dense = True

        keep = (plan_index == 0 or plan_index % CHECKPOINT_EVERY == 0
                or is_new_dense)
        if keep and self.current_root_snapshot is not None:
            scen_trees = self.current_scen_trees or []
            traj_tree = None
            if trees is not None and len(trees) > 1 and len(trees[1]) > 0:
                traj_tree = trees[1][0]
            self._store_snapshot(plan_index, record, self.current_root_snapshot,
                                 scen_trees, traj_tree, role_hint=None)
        # Always keep the latest plan as candidate for "mid/late" frame.
        if self.current_root_snapshot is not None:
            self.last_trees = (plan_index, self.current_root_snapshot,
                               self.current_scen_trees or [],
                               trees[1][0] if trees is not None and len(trees) > 1
                               and len(trees[1]) > 0 else None,
                               record)
            self.last_plan_index = plan_index

    def _store_snapshot(self, plan_index, record, root_snapshot,
                        scen_trees, traj_tree, role_hint=None):
        if plan_index in self.snapshots:
            return
        scen_meta, scen_arrays = serialize_scenario_trees(scen_trees, plan_index)
        if traj_tree is not None:
            traj_meta, traj_arrays = serialize_traj_tree(
                traj_tree,
                plan_index,
                record.get("selected_traj_idx"),
                record.get("candidate_traj_node_counts", []),
                record.get("first_step_control"),
            )
        else:
            traj_meta, traj_arrays = {
                "plan_index": int(plan_index),
                "selected_traj_idx": record.get("selected_traj_idx"),
                "num_nodes": 0,
                "max_depth": 0,
                "num_leaves": 0,
                "root_key": None,
                "candidate_traj_node_counts": record.get("candidate_traj_node_counts", []),
                "first_step_control": record.get("first_step_control"),
                "nodes": [],
            }, {
                "traj_node_keys": np.zeros((0,), dtype=np.int32),
                "traj_node_parent_keys": np.zeros((0,), dtype=np.int32),
                "traj_node_parent_idx": np.zeros((0,), dtype=np.int32),
                "traj_node_depth": np.zeros((0,), dtype=np.int32),
                "traj_node_state": np.zeros((0, 6), dtype=np.float32),
                "traj_node_ctrl": np.zeros((0, 2), dtype=np.float32),
            }
        self.snapshots[plan_index] = {
            "plan_index": int(plan_index),
            "record": record,
            "root_prediction": root_snapshot,
            "scenario_tree": {"meta": scen_meta, "arrays": scen_arrays},
            "traj_tree": {"meta": traj_meta, "arrays": traj_arrays},
            "role_hint": role_hint,
        }

    # -- run ----------------------------------------------------------------

    def run(self):
        self.setup()
        self.run_start_wall = time.perf_counter()
        try:
            self.sim.run_sim()
        finally:
            self.run_end_wall = time.perf_counter()
            self._finalize_last_snapshot()
        return self.build_summary()

    def _finalize_last_snapshot(self):
        if self.last_plan_index is None:
            return
        if self.last_plan_index in self.snapshots:
            return
        plan_index, root_snapshot, scen_trees, traj_tree, record = self.last_trees
        self._store_snapshot(plan_index, record, root_snapshot, scen_trees, traj_tree)

    # -- selection and output ----------------------------------------------

    def select_frames(self, max_frames=2):
        if not self.snapshots:
            return []
        all_indices = sorted(self.snapshots.keys())
        total_plans = len(self.plan_records)
        chosen = []

        def add(idx, role):
            if idx is None or idx in chosen or idx not in self.snapshots:
                return False
            chosen.append(idx)
            self.snapshots[idx]["role"] = role
            return True

        add(0 if 0 in self.snapshots else all_indices[0], "enable_initial")
        target = int(round(2.0 / 3.0 * max(total_plans - 1, 0)))
        # Keep total frozen frames at 8 (2 per demo) to respect the <=5 MB
        # fixture budget. Across the four demos we alternate between a dense
        # interaction frame and a mid/late frame as the second representative.
        demo_num = 0
        try:
            demo_num = int(str(self.demo_name).split("_")[-1])
        except Exception:
            demo_num = 0
        prefer_dense = (demo_num % 2 == 1)
        if len(chosen) < max_frames and prefer_dense:
            if self.densest_nonfirst_idx in self.snapshots:
                add(self.densest_nonfirst_idx, "interaction_dense")
        if len(chosen) < max_frames:
            candidates = [i for i in all_indices if i not in chosen]
            if candidates:
                mid = min(candidates, key=lambda i: (abs(i - target), i))
                add(mid, "mid_late")
        if len(chosen) < max_frames:
            candidates = [i for i in all_indices if i not in chosen]
            if candidates:
                mid = min(candidates, key=lambda i: (abs(i - target), i))
                add(mid, "interaction_dense" if prefer_dense else "mid_late")
        return [self.snapshots[i] for i in chosen]

    def _write_frame_files(self, base_dir, frame, demo_name):
        return write_frame_files(base_dir, frame, demo_name)

    def build_summary(self):
        total_runtime = (self.run_end_wall - self.run_start_wall
                         if self.run_start_wall and self.run_end_wall else None)
        frames = self.select_frames(max_frames=2)
        selected_meta = []
        for frame in frames:
            selected_meta.append({
                "plan_index": int(frame["plan_index"]),
                "role": frame.get("role"),
                "sim_time": frame["record"].get("sim_time"),
                "actor_count": frame["root_prediction"]["meta"].get("actor_count"),
                "actor_ids": frame["root_prediction"]["meta"].get("actor_ids"),
                "scenario_tree_num_trees": frame["scenario_tree"]["meta"].get("num_trees"),
                "scenario_tree_total_nodes": frame["scenario_tree"]["meta"].get("total_nodes"),
                "traj_tree_num_nodes": frame["traj_tree"]["meta"].get("num_nodes"),
                "selected_traj_idx": frame["traj_tree"]["meta"].get("selected_traj_idx"),
            })
        summary = self._summarize_demo(frames, selected_meta, total_runtime)
        return summary, frames

    def _summarize_demo(self, frames, selected_meta, total_runtime):
        sim = self.sim
        records = self.plan_records
        plan_times = [r["plan_time_s"] for r in records if r.get("plan_time_s") is not None]
        aime_times = [r["aime_time_s"] for r in records if r.get("aime_time_s") is not None]
        ilqr_times = [r["ilqr_time_s"] for r in records if r.get("ilqr_time_s") is not None]
        timing = {
            "aime_s": _percentile_stats(aime_times),
            "ilqr_s": _percentile_stats(ilqr_times),
            "plan_total_s": _percentile_stats(plan_times),
        }

        # Scenario tree aggregate statistics.
        tree_counts = []
        tree_nodes = []
        tree_depths = []
        tree_leaves = []
        tree_leaf_prob_sums = []
        tree_segments = []
        for r in records:
            tree_counts.append(r.get("scen_tree_count", 0))
            for st in r.get("scen_tree_stats", []):
                tree_nodes.append(st["num_nodes"])
                tree_depths.append(st["max_depth"])
                tree_leaves.append(st["num_leaves"])
                tree_leaf_prob_sums.append(st["leaf_prob_sum"])
                tree_segments.extend(st.get("segment_lengths", []))
        scen_summary = {
            "candidate_tree_count_mean": float(np.mean(tree_counts)) if tree_counts else None,
            "candidate_tree_count_max": int(np.max(tree_counts)) if tree_counts else None,
            "tree_node_count_mean": float(np.mean(tree_nodes)) if tree_nodes else None,
            "tree_node_count_max": int(np.max(tree_nodes)) if tree_nodes else None,
            "tree_depth_max": int(np.max(tree_depths)) if tree_depths else None,
            "tree_leaf_count_max": int(np.max(tree_leaves)) if tree_leaves else None,
            "leaf_prob_sum_min": float(np.min(tree_leaf_prob_sums)) if tree_leaf_prob_sums else None,
            "leaf_prob_sum_max": float(np.max(tree_leaf_prob_sums)) if tree_leaf_prob_sums else None,
            "leaf_prob_sum_mean": float(np.mean(tree_leaf_prob_sums)) if tree_leaf_prob_sums else None,
            "segment_lengths": sorted(set(int(s) for s in tree_segments)),
        }

        # Prediction call summary.
        pred_calls = [r.get("prediction_call_count", 0) for r in records]
        root_actor_counts = []
        for r in records:
            calls = r.get("prediction_calls") or []
            if calls and calls[0].get("inputs"):
                root_actor_counts.append(int(calls[0]["inputs"][0].get("actor_count", 0)))
        pred_summary = {
            "total_predict_scenes_calls": int(sum(pred_calls)),
            "root_predictions": int(len(root_actor_counts)),
            "prediction_calls_per_plan_mean": float(np.mean(pred_calls)) if pred_calls else None,
            "root_actor_count_min": int(np.min(root_actor_counts)) if root_actor_counts else None,
            "root_actor_count_max": int(np.max(root_actor_counts)) if root_actor_counts else None,
            "root_actor_count_mean": float(np.mean(root_actor_counts)) if root_actor_counts else None,
        }

        # Closed-loop state / control / safety metrics from simulator frames.
        frames_data = sim.frames if sim is not None else []
        actual_sim_steps = len(frames_data)
        ego_positions = []
        ego_speeds = []
        exo_agent_ids = set()
        min_distance = None
        min_distance_info = None
        coll_counts = {thr: 0 for thr in COLLISION_DIST_THRESHOLDS}
        coll_frames = {thr: set() for thr in COLLISION_DIST_THRESHOLDS}
        for fi, frame in enumerate(frames_data):
            agents = frame.get("agents", [])
            ego = None
            exos = []
            for a in agents:
                if a.id == "AV":
                    ego = a
                else:
                    exos.append(a)
                    exo_agent_ids.add(str(a.id))
            if ego is not None:
                pos = np.asarray(ego.state[:2], dtype=np.float64)
                ego_positions.append(pos)
                ego_speeds.append(float(ego.state[2]))
                for exo in exos:
                    d = float(np.linalg.norm(pos - np.asarray(exo.state[:2], dtype=np.float64)))
                    if min_distance is None or d < min_distance:
                        min_distance = d
                        min_distance_info = {
                            "sim_step": fi,
                            "sim_time": float(fi * sim.sim_step),
                            "exo_id": str(exo.id),
                        }
                    for thr in COLLISION_DIST_THRESHOLDS:
                        if d < thr:
                            coll_counts[thr] += 1
                            coll_frames[thr].add(fi)
        mileage = None
        if len(ego_positions) >= 2:
            diffs = np.diff(np.asarray(ego_positions), axis=0)
            mileage = float(np.sum(np.linalg.norm(diffs, axis=1)))
        elif len(ego_positions) == 1:
            mileage = 0.0

        # Control ranges from recorded ego steps (enabled planning period).
        enabled_steps = [s for s in self.ego_steps if s["is_enable"]]
        ctrl_source = enabled_steps if enabled_steps else self.ego_steps
        ctrl_acc = [float(s["ctrl"][0]) for s in ctrl_source]
        ctrl_steer = [float(s["ctrl"][1]) for s in ctrl_source]
        state_speed = [float(s["state"][2]) for s in ctrl_source]
        all_speed = [float(s["state"][2]) for s in self.ego_steps]

        early_termination = actual_sim_steps < self.max_steps
        if early_termination:
            reason = self.fail_reasons[0] if self.fail_reasons else "unknown_early_termination"
            reason_detail = self.fail_reasons
        else:
            reason = "max_steps_reached"
            reason_detail = []

        summary = {
            "demo": self.demo_name,
            "config": self.config_path,
            "seq_id": sim.seq_id if sim is not None else None,
            "device": str(self.planner.device) if self.planner is not None else None,
            "use_cuda_config": bool(self.planner.planner_cfg.get("use_cuda", False))
            if self.planner is not None else None,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "max_steps_requested": self.max_steps,
            "actual_sim_steps": int(actual_sim_steps),
            "plan_calls": int(self.plan_call_count),
            "planner_plan_records": int(len(records)),
            "success_count": int(self.plan_success_count),
            "failure_count": int(self.plan_failure_count),
            "failure_reasons": list(self.fail_reasons),
            "early_termination": bool(early_termination),
            "early_termination_reason": reason,
            "early_termination_reason_detail": reason_detail,
            "agent_plan_exceptions": self.agent_plan_exceptions,
            "total_runtime_s": float(total_runtime) if total_runtime is not None else None,
            "timing": timing,
            "scenario_tree": scen_summary,
            "prediction": pred_summary,
            "ego": {
                "mileage_m": mileage,
                "speed_min_mps": float(min(all_speed)) if all_speed else None,
                "speed_max_mps": float(max(all_speed)) if all_speed else None,
                "enabled_speed_min_mps": float(min(state_speed)) if state_speed else None,
                "enabled_speed_max_mps": float(max(state_speed)) if state_speed else None,
                "accel_min_mps2": float(min(ctrl_acc)) if ctrl_acc else None,
                "accel_max_mps2": float(max(ctrl_acc)) if ctrl_acc else None,
                "steering_min_rad": float(min(ctrl_steer)) if ctrl_steer else None,
                "steering_max_rad": float(max(ctrl_steer)) if ctrl_steer else None,
                "enabled_step_count": int(len(enabled_steps)),
                "recorded_step_count": int(len(self.ego_steps)),
            },
            "safety": {
                "valid_external_participant_count": int(len(exo_agent_ids)),
                "valid_external_participant_ids": sorted(exo_agent_ids),
                "min_center_distance_m": float(min_distance) if min_distance is not None else None,
                "min_center_distance_info": min_distance_info,
                "collision_distance_thresholds_m": list(COLLISION_DIST_THRESHOLDS),
                "collision_pair_steps_lt_2m": int(coll_counts[2.0]),
                "collision_frames_lt_2m": int(len(coll_frames[2.0])),
                "collision_pair_steps_lt_1m": int(coll_counts[1.0]),
                "collision_frames_lt_1m": int(len(coll_frames[1.0])),
            },
            "selected_frames": selected_meta,
        }
        return summary


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def _clean_dir_files(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for p in path.iterdir():
        if p.is_file() and p.suffix in (".json", ".npz"):
            p.unlink()


def _freeze_fixtures(freeze_dir, demo_results, environment):
    freeze_dir = Path(freeze_dir)
    _clean_dir_files(freeze_dir)
    summary = {
        "meta": {
            "phase": "M0",
            "description": "Frozen legacy MIND (Prediction / AIME ScenarioTree / Tree-iLQR / closed-loop) baseline.",
            "generated_by": "baselines/legacy_mind/capture_baseline.py",
            "git_commit": environment.get("git_commit"),
            "git_main_commit": environment.get("git_main_commit"),
            "git_branch": environment.get("git_branch"),
            "fixture_version": 1,
            "total_selected_frames": int(sum(len(v[0]["selected_frames"])
                                             for v in demo_results.values())),
        },
        "environment": environment,
        "demos": {},
        "fixtures_manifest": [],
    }
    for demo_name in DEFAULT_DEMOS:
        if demo_name not in demo_results:
            continue
        summary_demo, frames = demo_results[demo_name]
        entry = copy.deepcopy(summary_demo)
        # Replace selected frame metadata with file references.
        entry["selected_frames"] = []
        for frame in frames:
            files = write_frame_files(freeze_dir, frame, demo_name)
            plan_index = frame["plan_index"]
            frame_meta = {
                "plan_index": int(plan_index),
                "role": frame.get("role"),
                "sim_time": frame["record"].get("sim_time"),
                "files": files,
                "prediction_meta": {
                    "actor_count": frame["root_prediction"]["meta"].get("actor_count"),
                    "actor_ids": frame["root_prediction"]["meta"].get("actor_ids"),
                    "num_modes": frame["root_prediction"]["meta"].get("num_modes"),
                    "pred_len": frame["root_prediction"]["meta"].get("pred_len"),
                },
                "scenario_tree_meta": {
                    "num_trees": frame["scenario_tree"]["meta"].get("num_trees"),
                    "total_nodes": frame["scenario_tree"]["meta"].get("total_nodes"),
                    "trees": [
                        {k: t.get(k) for k in ("tree_index", "num_nodes", "max_depth",
                                               "num_leaves", "root_prob",
                                               "leaf_prob_sum", "segment_lengths")}
                        for t in frame["scenario_tree"]["meta"].get("trees", [])
                    ],
                },
                "traj_tree_meta": {
                    "num_nodes": frame["traj_tree"]["meta"].get("num_nodes"),
                    "max_depth": frame["traj_tree"]["meta"].get("max_depth"),
                    "num_leaves": frame["traj_tree"]["meta"].get("num_leaves"),
                    "selected_traj_idx": frame["traj_tree"]["meta"].get("selected_traj_idx"),
                    "first_step_control": frame["traj_tree"]["meta"].get("first_step_control"),
                },
            }
            entry["selected_frames"].append(frame_meta)
            for key, fname in files.items():
                p = freeze_dir / fname
                summary["fixtures_manifest"].append({
                    "path": fname,
                    "demo": demo_name,
                    "plan_index": int(plan_index),
                    "role": frame.get("role"),
                    "kind": key,
                    "size_bytes": int(p.stat().st_size) if p.exists() else None,
                })
        summary["demos"][demo_name] = entry
    save_json(freeze_dir / "summary.json", summary)
    total_size = sum(p.stat().st_size for p in freeze_dir.iterdir() if p.is_file())
    summary["meta"]["fixtures_total_bytes"] = int(total_size)
    save_json(freeze_dir / "summary.json", summary)
    return summary


def run_demo(demo_name, max_steps, output_dir, freeze_dir=None):
    config_path = ROOT / "configs" / f"{demo_name}.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    cap = DemoCapture(demo_name, config_path, max_steps, output_dir, freeze_dir)
    summary, frames = cap.run()

    # Write per-demo output files.
    demo_out = Path(output_dir) / demo_name
    demo_out.mkdir(parents=True, exist_ok=True)
    save_json(demo_out / f"{demo_name}_summary.json", summary)
    save_json(demo_out / f"{demo_name}_plan_records.json", cap.plan_records)
    frames_dir = demo_out / "frames"
    for frame in frames:
        cap._write_frame_files(frames_dir, frame, demo_name)

    return summary, frames, cap


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capture legacy MIND M0 baseline")
    parser.add_argument("--demos", nargs="+", default=DEFAULT_DEMOS,
                        help="Demo configs to run (default: demo_1 demo_2 demo_3 demo_4)")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Maximum simulator steps (20 ms each; default 500)")
    parser.add_argument("--output-dir", default="outputs/m0_baseline",
                        help="Directory for full run outputs")
    parser.add_argument("--freeze-fixtures-dir", default=None,
                        help="Optional directory to freeze lightweight summaries and single-frame snapshots")
    args = parser.parse_args(argv)

    os.chdir(str(ROOT))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze_dir = Path(args.freeze_fixtures_dir) if args.freeze_fixtures_dir else None

    environment = _environment_info()
    demo_results = {}
    aggregate = {
        "meta": {
            "phase": "M0",
            "command": " ".join(sys.argv),
            "max_steps": int(args.max_steps),
            "demos": list(args.demos),
            "generated_by": "baselines/legacy_mind/capture_baseline.py",
        },
        "environment": environment,
        "demos": {},
    }

    for demo_name in args.demos:
        print(f"=== Running {demo_name} (max_steps={args.max_steps}) ===", flush=True)
        summary, frames, cap = run_demo(
            demo_name, args.max_steps, output_dir,
            freeze_dir=freeze_dir if (freeze_dir is not None and len(args.demos) == len(DEFAULT_DEMOS)
                                      and set(args.demos) == set(DEFAULT_DEMOS)) else None,
        )
        demo_results[demo_name] = (summary, frames)
        aggregate["demos"][demo_name] = summary
        save_json(output_dir / f"{demo_name}_summary.json", summary)
        save_json(output_dir / f"{demo_name}_plan_records.json", cap.plan_records)
        print(json.dumps({
            "demo": demo_name,
            "actual_sim_steps": summary["actual_sim_steps"],
            "plan_calls": summary["plan_calls"],
            "success_count": summary["success_count"],
            "failure_count": summary["failure_count"],
            "early_termination_reason": summary["early_termination_reason"],
            "plan_total_p50": summary["timing"]["plan_total_s"]["p50"],
            "plan_total_p95": summary["timing"]["plan_total_s"]["p95"],
            "plan_total_p99": summary["timing"]["plan_total_s"]["p99"],
            "plan_total_max": summary["timing"]["plan_total_s"]["max"],
            "selected_frames": [f["plan_index"] for f in summary["selected_frames"]],
        }, ensure_ascii=False, indent=2), flush=True)
        # Release demo objects before running the next one.
        del cap
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if freeze_dir is not None:
        frozen = _freeze_fixtures(freeze_dir, demo_results, environment)
        aggregate["fixtures_meta"] = frozen["meta"]

    save_json(output_dir / "summary.json", aggregate)
    print(f"Done. Outputs in {output_dir}" + (f"; fixtures in {freeze_dir}" if freeze_dir else ""),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
