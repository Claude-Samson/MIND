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

        with torch.no_grad():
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

        mode_order = np.argsort(-probs)
        hypotheses: list[JointInteractionHypothesis] = []
        for mode_idx in mode_order:
            m = int(mode_idx)
            actor_trajs: dict[str, ActorPredictedTrajectory] = {}
            for i in range(n_actors):
                aid = actor_ids[i]
                if aid not in obs_actor_ids:
                    continue
                r_act = actor_rots[i]
                total_rot = rot @ r_act
                pos_scene = reg[i, m, :, :2] @ r_act.T + trajs_ctrs[i]
                pos_world = pos_scene @ rot.T + orig
                vel_world = (vel[i, m] @ r_act.T) @ rot.T
                hdg_world = np.arctan2(vel_world[:, 1], vel_world[:, 0])
                cov_world = _decode_world_covariance(reg[i, m, :, 2:], total_rot)
                actor_trajs[aid] = ActorPredictedTrajectory(
                    actor_id=aid,
                    timestamps=timestamps.copy(),
                    positions=pos_world,
                    headings=hdg_world,
                    velocities=vel_world,
                    covariance=cov_world,
                    covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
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
