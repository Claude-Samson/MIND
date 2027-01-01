"""Thin bridge wrapping the legacy MIND prediction network as a PredictionProvider.

This is the ONLY prediction adapter allowed to import ``planners.mind`` / ``torch`` /
``av2``. All core modules under ``planners/interactive_car/`` remain strictly
decoupled and depend only on the ``PredictionProvider`` protocol.
"""

from __future__ import annotations

from importlib import import_module
import json
import math
import time
from typing import Any

import numpy as np
import torch

from av2.datasets.motion_forecasting.data_schema import ObjectState, ObjectType, Track, TrackCategory

from planners.interactive_car.prediction.adapters.argo2_observation import (
    resolve_actor_dimensions,
)
from planners.interactive_car.prediction.adapters.legacy_fixture_adapter import (
    _decode_world_covariance,
)
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    ConfidenceSemantics,
    ContractValidationError,
    CovarianceSemantics,
    HorizonStatus,
    JointInteractionHypothesis,
    PredictionBatch,
    PredictionRequest,
)
from planners.mind.scenario_tree import ScenarioTreeGenerator
from planners.mind.utils import (
    collate_fn,
    from_numpy,
    get_agent_trajectories,
    get_origin_rotation,
    get_rpe,
    gpu,
    update_lane_graph_from_argo,
)


class LegacyMINDPredictionProvider:
    """One-shot ``PredictionProvider`` backed by the frozen legacy MIND neural network."""

    def __init__(
        self,
        legacy_planner_config_path: str,
        *,
        obs_len: int = 50,
        plan_len: int = 50,
        sample_period_s: float = 0.1,
    ) -> None:
        with open(legacy_planner_config_path, "r", encoding="utf-8") as f:
            self._planner_cfg = json.load(f)

        self.obs_len = int(obs_len)
        self.plan_len = int(plan_len)
        self.sample_period_s = float(sample_period_s)

        if self._planner_cfg.get("use_cuda", False) and torch.cuda.is_available():
            self.device = torch.device("cuda", 0)
        else:
            self.device = torch.device("cpu")

        net_cfg_mod = import_module(self._planner_cfg["network_config"]).NetCfg()
        net_cfg = net_cfg_mod.get_net_cfg()
        net_file, net_name = net_cfg["network"].split(":")
        self.network = getattr(import_module(net_file), net_name)(net_cfg, self.device)
        ckpt = torch.load(
            self._planner_cfg["ckpt_path"], map_location=lambda storage, loc: storage
        )
        self.network.load_state_dict(ckpt["state_dict"])
        self.network = self.network.to(self.device)
        self.network.eval()

        scen_tree_cfg = import_module(self._planner_cfg["planning_config"]).ScenTreeCfg()
        self._scen_gen = ScenarioTreeGenerator(
            self.device, self.network, self.obs_len, self.plan_len, scen_tree_cfg
        )
        self._agent_obs: dict[str, Track] = {}
        # Fast numeric rolling history buffers mirroring self._agent_obs (eliminates Python ObjectState loops).
        # Maps actor_id -> [pos(deque/list), ang, vel, obs_flag, type_idx]
        self._fast_hist: dict[str, list[Any]] = {}
        self._latest_lcl_smp: Any = None
        # Static map & target-lane caches (invariant across cycles of a scenario; zero loss of accuracy).
        self._cached_map_id: int | None = None
        self._world_lane_graph_gpu: dict[str, Any] | None = None
        self._world_lane_ctrs_gpu: torch.Tensor | None = None
        self._world_lane_vecs_gpu: torch.Tensor | None = None
        self._cached_tgt_lane_id: int | None = None

    @property
    def supports_conditioned_prediction(self) -> bool:
        return False

    def reset(self) -> None:
        self._agent_obs = {}
        self._fast_hist = {}
        self._latest_lcl_smp = None
        self._cached_map_id = None
        self._world_lane_graph_gpu = None
        self._world_lane_ctrs_gpu = None
        self._world_lane_vecs_gpu = None
        self._cached_tgt_lane_id = None
        self._scen_gen.reset()

    @staticmethod
    def _to_object_state(agent: Any) -> ObjectState:
        return ObjectState(
            True,
            agent.timestep,
            (agent.state[0], agent.state[1]),
            agent.state[3],
            (
                agent.state[2] * np.cos(agent.state[3]),
                agent.state[2] * np.sin(agent.state[3]),
            ),
        )

    @staticmethod
    def _object_type_index(obj_type: Any) -> int:
        if obj_type == ObjectType.VEHICLE:
            return 0
        if obj_type == ObjectType.PEDESTRIAN:
            return 1
        if obj_type == ObjectType.MOTORCYCLIST:
            return 2
        if obj_type == ObjectType.CYCLIST:
            return 3
        if obj_type == ObjectType.BUS:
            return 4
        if obj_type == ObjectType.UNKNOWN:
            return 5
        return 6

    def update_simulator_observation(self, lcl_smp: Any) -> None:
        """Mirror legacy ``MINDPlanner.update_observation()`` with fast numeric ring buffers."""
        self._latest_lcl_smp = lcl_smp
        ego = lcl_smp.ego_agent
        ego_st = ego.state
        ego_vx = float(ego_st[2] * math.cos(float(ego_st[3])))
        ego_vy = float(ego_st[2] * math.sin(float(ego_st[3])))
        ego_entry = (float(ego_st[0]), float(ego_st[1]), float(ego_st[3]), ego_vx, ego_vy, 1)
        if "AV" not in self._fast_hist:
            self._fast_hist["AV"] = [[ego_entry], self._object_type_index(ego.type)]
        else:
            self._fast_hist["AV"][0].append(ego_entry)

        updated_ids = {"AV"}
        for agent in lcl_smp.exo_agents:
            aid = agent.id
            st = agent.state
            vx = float(st[2] * math.cos(float(st[3])))
            vy = float(st[2] * math.sin(float(st[3])))
            entry = (float(st[0]), float(st[1]), float(st[3]), vx, vy, 1)
            if aid not in self._fast_hist:
                self._fast_hist[aid] = [[entry], self._object_type_index(agent.type)]
            else:
                self._fast_hist[aid][0].append(entry)
            updated_ids.add(aid)

        for aid, buf in self._fast_hist.items():
            hist = buf[0]
            if aid not in updated_ids:
                last = hist[-1]
                hist.append((last[0], last[1], last[2], last[3], last[4], 0))
            if len(hist) > self.obs_len:
                hist.pop(0)

    def _fast_get_agent_trajectories(self) -> tuple[Any, ...]:
        """Vectorized NumPy equivalent of ``planners.mind.utils.get_agent_trajectories``."""
        obs_len = self.obs_len
        arange = np.arange(obs_len, dtype=np.intp)
        ordered_ids = ["AV"] + [k for k in self._fast_hist.keys() if k != "AV"]

        pos_list: list[np.ndarray] = []
        ang_list: list[np.ndarray] = []
        vel_list: list[np.ndarray] = []
        type_list: list[np.ndarray] = []
        flag_list: list[np.ndarray] = []
        trajs_tid: list[Any] = []
        trajs_cat: list[str] = []

        for k, aid in enumerate(ordered_ids):
            hist, t_idx = self._fast_hist[aid]
            if not hist or hist[-1][5] == 0:
                continue
            L = len(hist)
            arr = np.asarray(hist, dtype=np.float64)  # [L, 6]
            offset = obs_len - L

            obs_mask = np.zeros(obs_len, dtype=bool)
            obs_mask[offset:] = arr[:, 5] > 0.5
            valid_idx = np.flatnonzero(obs_mask)
            if valid_idx.size == 0:
                continue

            pos_raw = np.zeros((obs_len, 2), dtype=np.float32)
            ang_raw = np.zeros(obs_len, dtype=np.float32)
            vel_pad = np.zeros((obs_len, 2), dtype=np.float32)
            pos_raw[offset:] = arr[:, 0:2]
            ang_raw[offset:] = arr[:, 2]
            vel_pad[obs_mask] = arr[arr[:, 5] > 0.5, 3:5]

            # Exact nearest-neighbor forward+backward fill matching common.data.padding_traj_nn.
            fwd = np.maximum.accumulate(np.where(obs_mask, arange, -1))
            nn_idx = np.where(fwd >= 0, fwd, valid_idx[0])
            pos_pad = pos_raw[nn_idx]
            ang_pad = ang_raw[nn_idx]

            t_arr = np.zeros((obs_len, 7), dtype=np.int16)
            t_arr[obs_mask, t_idx] = 1
            f_arr = obs_mask.astype(np.int16)

            pos_list.append(pos_pad)
            ang_list.append(ang_pad)
            vel_list.append(vel_pad)
            type_list.append(t_arr)
            flag_list.append(f_arr)
            trajs_tid.append(aid)
            trajs_cat.append("av" if k == 0 else "exo")

        trajs_pos = torch.from_numpy(np.stack(pos_list, axis=0)).to(self.device)
        trajs_ang = torch.from_numpy(np.stack(ang_list, axis=0)).to(self.device)
        trajs_vel = torch.from_numpy(np.stack(vel_list, axis=0)).to(self.device)
        trajs_type = torch.from_numpy(np.stack(type_list, axis=0)).to(self.device)
        has_flags = torch.from_numpy(np.stack(flag_list, axis=0)).to(self.device)
        return trajs_pos, trajs_ang, trajs_vel, trajs_type, has_flags, trajs_tid, trajs_cat

    @staticmethod
    def _resample_target_lane(lcl_smp: Any) -> tuple[np.ndarray, list[np.ndarray]]:
        resample_lane = []
        resample_info = [[] for _ in range(6)]
        for i in range(len(lcl_smp.target_lane) - 1):
            seg = lcl_smp.target_lane[i : i + 2]
            seg_len = float(np.linalg.norm(seg[0] - seg[1]))
            n_samp = max(1, int(np.ceil(seg_len / 1.0)))
            for j in range(n_samp):
                alpha = j / n_samp
                resample_lane.append(seg[0] + alpha * (seg[1] - seg[0]))
                for k, info in enumerate(lcl_smp.target_lane_info):
                    resample_info[k].append(info[i])
        resample_lane.append(lcl_smp.target_lane[-1])
        for k, info in enumerate(lcl_smp.target_lane_info):
            resample_info[k].append(info[-1])
        return np.asarray(resample_lane), [np.asarray(x) for x in resample_info]

    def _ensure_static_caches(self, lcl_smp: Any) -> None:
        """Build static world-frame lane graph & resampled target lane ONCE per scenario map."""
        map_obj = getattr(lcl_smp, "map_data", None)
        if map_obj is not None and id(map_obj) != self._cached_map_id:
            world_graph_np = update_lane_graph_from_argo(
                map_obj,
                np.zeros(2, dtype=np.float64),
                np.eye(2, dtype=np.float64),
            )
            world_graph_gpu = gpu(from_numpy(world_graph_np), self.device)
            self._world_lane_ctrs_gpu = world_graph_gpu["lane_ctrs"].clone()
            self._world_lane_vecs_gpu = world_graph_gpu["lane_vecs"].clone()
            self._world_lane_graph_gpu = world_graph_gpu
            self._cached_map_id = id(map_obj)

        tgt_obj = getattr(lcl_smp, "target_lane", None)
        if tgt_obj is not None and id(tgt_obj) != self._cached_tgt_lane_id:
            lane, lane_info = self._resample_target_lane(lcl_smp)
            self._scen_gen.set_target_lane(lane, lane_info)
            self._cached_tgt_lane_id = id(tgt_obj)

    def _fast_process_data(self, lcl_smp: Any) -> dict[str, Any]:
        """Exact mathematically equivalent GPU-cached replacement for ``ScenarioTreeGenerator.process_data``."""
        self._ensure_static_caches(lcl_smp)
        if self._world_lane_graph_gpu is None:
            return self._scen_gen.process_data(lcl_smp, self._agent_obs)

        trajs_pos, trajs_ang, trajs_vel, trajs_type, has_flags, trajs_tid, trajs_cat = (
            self._fast_get_agent_trajectories()
        )
        cur_vel = lcl_smp.ego_agent.state[2]
        orig_seq, rot_seq, theta_seq = get_origin_rotation(trajs_pos[0], trajs_ang[0], self.device)

        # Transform cached world-frame lane centers & vectors into current ego frame on GPU (exact!).
        lane_graph = dict(self._world_lane_graph_gpu)
        lane_ctrs = torch.matmul(self._world_lane_ctrs_gpu - orig_seq, rot_seq)
        lane_vecs = torch.matmul(self._world_lane_vecs_gpu, rot_seq)
        lane_graph["lane_ctrs"] = lane_ctrs
        lane_graph["lane_vecs"] = lane_vecs

        # Scene-frame normalization
        trajs_pos = torch.matmul(trajs_pos - orig_seq, rot_seq)
        trajs_ang = trajs_ang - theta_seq
        trajs_vel = torch.matmul(trajs_vel, rot_seq)

        # Batched actor-centric normalization on GPU (eliminates per-actor Python loop).
        idx_last = self.obs_len - 1
        orig_act = trajs_pos[:, idx_last, :]      # [N, 2]
        theta_act = trajs_ang[:, idx_last]        # [N]
        c_act = torch.cos(theta_act)
        s_act = torch.sin(theta_act)
        # rot_act[n] = [[c, -s], [s, c]]
        rot_act = torch.stack(
            [
                torch.stack([c_act, -s_act], dim=-1),
                torch.stack([s_act, c_act], dim=-1),
            ],
            dim=-2,
        )  # [N, 2, 2]
        trajs_pos = torch.matmul(trajs_pos - orig_act.unsqueeze(1), rot_act)
        trajs_ang = trajs_ang - theta_act.unsqueeze(1)
        trajs_vel = torch.matmul(trajs_vel, rot_act)
        trajs_ctrs = orig_act
        trajs_vecs = torch.stack([c_act, s_act], dim=-1)

        trajs = {
            "TRAJS_POS_OBS": trajs_pos,
            "TRAJS_ANG_OBS": torch.stack([torch.cos(trajs_ang), torch.sin(trajs_ang)], dim=-1),
            "TRAJS_VEL_OBS": trajs_vel,
            "TRAJS_TYPE": trajs_type,
            "PAD_OBS": has_flags,
            "TRAJS_CTRS": trajs_ctrs,
            "TRAJS_VECS": trajs_vecs,
            "TRAJS_TID": trajs_tid,
            "TRAJS_CAT": trajs_cat,
        }

        tgt_pts, tgt_nodes, tgt_anch = self._scen_gen.get_high_level_command(orig_seq, rot_seq, cur_vel)

        rpes: dict[str, Any] = {}
        scene_ctrs = torch.cat([trajs_ctrs, lane_ctrs], dim=0)
        scene_vecs = torch.cat([trajs_vecs, lane_vecs], dim=0)
        rpes["scene"], rpes["scene_mask"] = get_rpe(scene_ctrs, scene_vecs)

        tgt_ctr, tgt_vec = tgt_anch
        tgt_ctrs = torch.cat([tgt_ctr.unsqueeze(0), trajs_ctrs[0].unsqueeze(0)])
        tgt_vecs = torch.cat([tgt_vec.unsqueeze(0), trajs_vecs[0].unsqueeze(0)])
        tgt_rpe, _ = get_rpe(tgt_ctrs, tgt_vecs)

        data = {
            "ORIG": orig_seq,
            "ROT": rot_seq,
            "TRAJS": trajs,
            "LANE_GRAPH": lane_graph,
            "TGT_PTS": tgt_pts,
            "TGT_NODES": tgt_nodes,
            "TGT_ANCH": tgt_anch,
            "RPE": rpes,
            "TGT_RPE": tgt_rpe,
        }
        return gpu(collate_fn([data]), self.device)

    def predict(self, request: PredictionRequest) -> PredictionBatch:
        if request.is_conditioned:
            raise ContractValidationError(
                "LegacyMINDPredictionProvider is one-shot and does not support conditioned prediction"
            )
        if self._latest_lcl_smp is None or "AV" not in self._fast_hist:
            return PredictionBatch(
                request_id=request.request_id,
                parent_context_id=None,
                hypotheses=[],
                supports_conditioned_prediction=False,
                prediction_latency_ms=0.0,
                provider_name="legacy_mind_network",
                provider_version="m0_frozen",
                coordinate_frame=request.coordinate_frame,
                horizon_status=HorizonStatus.EMPTY,
                is_empty_prediction=True,
                warnings=("no_simulator_observation_buffered",),
            )

        t0 = time.perf_counter()
        lcl_smp = self._latest_lcl_smp
        self._scen_gen.reset()

        with torch.inference_mode():
            data = self._fast_process_data(lcl_smp)
            out = self._scen_gen.predict_scenes(data)

        cls = out[0][0].detach().cpu().numpy().astype(np.float64).reshape(-1)
        reg = out[1][0].detach().cpu().numpy().astype(np.float64)        # [N, K, T, 5]
        vel = out[2][0][0].detach().cpu().numpy().astype(np.float64)     # [N, K, T, 2]
        orig = data["ORIG"][0].detach().cpu().numpy().astype(np.float64)
        rot = data["ROT"][0].detach().cpu().numpy().astype(np.float64)
        trajs_ctrs = data["TRAJS"][0]["TRAJS_CTRS"].detach().cpu().numpy().astype(np.float64)
        trajs_vecs = data["TRAJS"][0]["TRAJS_VECS"].detach().cpu().numpy().astype(np.float64)
        actor_ids = [str(tid) for tid in data["TRAJS"][0]["TRAJS_TID"]]

        # Filter actor IDs to those present in request.observation (avoids stale buffered tracks failing contract).
        obs_actor_ids = request.observation.all_actor_ids
        n_actors, _, pred_len, _ = reg.shape
        trajs_theta = np.arctan2(trajs_vecs[:, 1], trajs_vecs[:, 0])
        actor_rots = np.stack(
            [
                np.cos(trajs_theta), -np.sin(trajs_theta),
                np.sin(trajs_theta), np.cos(trajs_theta),
            ],
            axis=1,
        ).reshape(n_actors, 2, 2)

        t_now = request.observation.timestamp
        timestamps = t_now + np.arange(1, pred_len + 1, dtype=np.float64) * self.sample_period_s

        # Normalize probabilities cleanly against tiny float32 softmax drift.
        probs = np.maximum(cls, 0.0)
        p_sum = float(np.sum(probs))
        if p_sum > 0.0:
            probs = probs / p_sum

        # Vectorized batch world-coordinate & covariance decode across all [N, K, T] at once.
        kept_indices = [i for i in range(n_actors) if actor_ids[i] in obs_actor_ids]
        actor_dims: dict[str, tuple[float | None, float | None]] = {
            request.observation.ego.actor_id: (
                request.observation.ego.length,
                request.observation.ego.width,
            )
        }
        for act in request.observation.actors:
            if act.length is not None and act.width is not None:
                actor_dims[act.actor_id] = (act.length, act.width)
            else:
                actor_dims[act.actor_id] = resolve_actor_dimensions(act.actor_type)

        mode_order = np.argsort(-probs)
        if kept_indices:
            k_idx = np.asarray(kept_indices, dtype=np.intp)
            reg_k = reg[k_idx]           # [Nk, K, T, 5]
            vel_k = vel[k_idx]           # [Nk, K, T, 2]
            r_act_k = actor_rots[k_idx]  # [Nk, 2, 2]
            ctrs_k = trajs_ctrs[k_idx]   # [Nk, 2]
            total_rot_k = np.einsum("ab,nbc->nac", rot, r_act_k)  # [Nk, 2, 2]

            # World positions & velocities for all [Nk, K, T] in two vectorized einsums.
            pos_scene_all = np.einsum("nktb,nab->nkta", reg_k[..., :2], r_act_k) + ctrs_k[:, None, None, :]
            pos_world_all = np.einsum("nktb,ab->nkta", pos_scene_all, rot) + orig[None, None, None, :]
            vel_world_all = np.einsum("nktb,nab->nkta", vel_k, total_rot_k)
            hdg_world_all = np.arctan2(vel_world_all[..., 1], vel_world_all[..., 0])

            # Vectorized world 2x2 PSD covariance decode for all [Nk, K, T].
            sx = np.exp(np.clip(reg_k[..., 2], -10.0, 6.0))
            sy = np.exp(np.clip(reg_k[..., 3], -10.0, 6.0))
            rho = np.clip(reg_k[..., 4], -0.99, 0.99)
            c00 = sx * sx
            c11 = sy * sy
            c01 = rho * sx * sy
            cov_local = np.empty(sx.shape + (2, 2), dtype=np.float64)
            cov_local[..., 0, 0] = c00
            cov_local[..., 0, 1] = c01
            cov_local[..., 1, 0] = c01
            cov_local[..., 1, 1] = c11
            cov_world_all = np.einsum("nab,nktbc,ndc->nktad", total_rot_k, cov_local, total_rot_k)
            cov_world_all = 0.5 * (cov_world_all + np.swapaxes(cov_world_all, -1, -2))
            cov_world_all[..., 0, 0] += 1e-6
            cov_world_all[..., 1, 1] += 1e-6

        hypotheses: list[JointInteractionHypothesis] = []
        for mode_idx in mode_order:
            m = int(mode_idx)
            actor_trajs: dict[str, ActorPredictedTrajectory] = {}
            for local_i, orig_i in enumerate(kept_indices):
                aid = actor_ids[orig_i]
                s_len, s_wid = actor_dims.get(aid, (None, None))
                actor_trajs[aid] = ActorPredictedTrajectory(
                    actor_id=aid,
                    timestamps=timestamps.copy(),
                    positions=pos_world_all[local_i, m],
                    headings=hdg_world_all[local_i, m],
                    velocities=vel_world_all[local_i, m],
                    covariance=cov_world_all[local_i, m],
                    covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
                    shape_length=s_len,
                    shape_width=s_wid,
                )
            hypotheses.append(
                JointInteractionHypothesis(
                    mode_id=f"legacy_mode_{m}",
                    conditional_probability=float(probs[m]),
                    actor_trajectories=actor_trajs,
                    interaction_tags={"legacy_mind_network"},
                    topology_hint={"legacy_mode_index": m},
                    confidence_semantics=ConfidenceSemantics.NORMALIZED_CONDITIONAL,
                    source_id="legacy_mind_network",
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        horizon_status = (
            HorizonStatus.SHORT_HORIZON
            if float(pred_len * self.sample_period_s) + 1e-3 < request.horizon_s
            else HorizonStatus.COMPLETE
        )
        return PredictionBatch(
            request_id=request.request_id,
            parent_context_id=None,
            hypotheses=hypotheses,
            supports_conditioned_prediction=False,
            prediction_latency_ms=elapsed_ms,
            provider_name="legacy_mind_network",
            provider_version="m0_frozen",
            coordinate_frame=request.coordinate_frame,
            horizon_status=horizon_status,
            is_empty_prediction=False,
        )
