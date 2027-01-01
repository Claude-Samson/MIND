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

from av2.datasets.motion_forecasting.data_schema import ObjectState, Track, TrackCategory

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
        self._latest_lcl_smp: Any = None

    @property
    def supports_conditioned_prediction(self) -> bool:
        return False

    def reset(self) -> None:
        self._agent_obs = {}
        self._latest_lcl_smp = None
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

    def update_simulator_observation(self, lcl_smp: Any) -> None:
        """Mirror legacy ``MINDPlanner.update_observation()`` rolling history buffer."""
        self._latest_lcl_smp = lcl_smp
        if "AV" not in self._agent_obs:
            self._agent_obs["AV"] = Track(
                "AV",
                [self._to_object_state(lcl_smp.ego_agent)],
                lcl_smp.ego_agent.type,
                TrackCategory.FOCAL_TRACK,
            )
        else:
            self._agent_obs["AV"].object_states.append(
                self._to_object_state(lcl_smp.ego_agent)
            )

        updated_ids = {"AV"}
        for agent in lcl_smp.exo_agents:
            if agent.id not in self._agent_obs:
                self._agent_obs[agent.id] = Track(
                    agent.id,
                    [self._to_object_state(agent)],
                    agent.type,
                    TrackCategory.TRACK_FRAGMENT,
                )
            else:
                self._agent_obs[agent.id].object_states.append(
                    self._to_object_state(agent)
                )
            updated_ids.add(agent.id)

        for track in self._agent_obs.values():
            if track.track_id not in updated_ids:
                last = track.object_states[-1]
                track.object_states.append(
                    ObjectState(False, last.timestep, last.position, last.heading, last.velocity)
                )
            if len(track.object_states) > self.obs_len:
                track.object_states.pop(0)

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

    def predict(self, request: PredictionRequest) -> PredictionBatch:
        if request.is_conditioned:
            raise ContractValidationError(
                "LegacyMINDPredictionProvider is one-shot and does not support conditioned prediction"
            )
        if self._latest_lcl_smp is None or "AV" not in self._agent_obs:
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
        lane, lane_info = self._resample_target_lane(lcl_smp)
        self._scen_gen.set_target_lane(lane, lane_info)

        with torch.inference_mode():
            data = self._scen_gen.process_data(lcl_smp, self._agent_obs)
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
