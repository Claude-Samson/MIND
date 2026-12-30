"""Read-only adapter converting M0 frozen legacy MIND prediction fixtures into PredictionBatch.

Decodes the exact actor-local -> scene -> world coordinate transforms used by
legacy ``ScenarioTreeGenerator.prune_merge()`` in pure NumPy without importing
``planners.mind`` or ``torch``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from planners.interactive_car.types import (
    ActorObservation,
    ActorPredictedTrajectory,
    ConfidenceSemantics,
    ContractValidationError,
    CovarianceSemantics,
    EgoObservation,
    HorizonStatus,
    JointInteractionHypothesis,
    ObservationFrame,
    PredictionBatch,
    PredictionRequest,
)


def _decode_world_covariance(
    sigma_rho: np.ndarray,
    total_rot: np.ndarray,
) -> np.ndarray:
    """Convert actor-local ``(sigma_x, sigma_y, rho)`` into world 2x2 covariance."""
    sx = np.maximum(np.asarray(sigma_rho[..., 0], dtype=np.float64), 0.0)
    sy = np.maximum(np.asarray(sigma_rho[..., 1], dtype=np.float64), 0.0)
    rho = np.clip(np.asarray(sigma_rho[..., 2], dtype=np.float64), -0.999, 0.999)
    sxy = rho * sx * sy

    local_cov = np.zeros((sx.shape[0], 2, 2), dtype=np.float64)
    local_cov[:, 0, 0] = sx * sx
    local_cov[:, 0, 1] = sxy
    local_cov[:, 1, 0] = sxy
    local_cov[:, 1, 1] = sy * sy

    # Sigma_world = R @ Sigma_local @ R^T
    world_cov = np.einsum("ij,njk,lk->nil", total_rot, local_cov, total_rot)
    # Enforce exact floating-point symmetry.
    return 0.5 * (world_cov + np.swapaxes(world_cov, -1, -2))


def load_m0_prediction_fixture(
    prediction_npz_path: str | Path,
    *,
    sample_period_s: float = 0.1,
    coordinate_frame: str = "world",
) -> tuple[ObservationFrame, PredictionRequest, PredictionBatch]:
    """Load an M0 ``*_prediction.npz`` + ``*_prediction.json`` pair into M1 contracts."""
    npz_path = Path(prediction_npz_path)
    json_path = npz_path.with_suffix(".json")
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)
    if not json_path.exists():
        raise FileNotFoundError(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    with np.load(npz_path, allow_pickle=False) as z:
        cls = np.asarray(z["cls"], dtype=np.float64)            # [1, K]
        reg = np.asarray(z["reg"], dtype=np.float64)            # [N, K, T, 5]
        vel = np.asarray(z["vel"], dtype=np.float64)            # [N, K, T, 2]
        orig = np.asarray(z["orig"], dtype=np.float64)          # [2]
        rot = np.asarray(z["rot"], dtype=np.float64)            # [2, 2]
        trajs_ctrs = np.asarray(z["trajs_ctrs"], dtype=np.float64)  # [N, 2]
        trajs_vecs = np.asarray(z["trajs_vecs"], dtype=np.float64)  # [N, 2]
        ego_state = np.asarray(z["ego_state"], dtype=np.float64)    # [4]
        ego_ctrl = np.asarray(z["ego_ctrl"], dtype=np.float64)      # [2]
        target_lane = np.asarray(z["target_lane"], dtype=np.float64)

    actor_ids: list[str] = [str(a) for a in meta["actor_ids"]]
    actor_cats: list[str] = [str(c) for c in meta["actor_categories"]]
    n_actors, num_modes, pred_len, _ = reg.shape
    if len(actor_ids) != n_actors:
        raise ContractValidationError(
            f"Fixture actor_ids length {len(actor_ids)} != reg shape[0] {n_actors}"
        )

    sim_time = float(meta.get("sim_time", 0.0))
    theta_global = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    trajs_theta = np.arctan2(trajs_vecs[:, 1], trajs_vecs[:, 0])
    actor_rots = np.stack(
        [
            np.cos(trajs_theta), -np.sin(trajs_theta),
            np.sin(trajs_theta), np.cos(trajs_theta),
        ],
        axis=1,
    ).reshape(n_actors, 2, 2)

    # Actor initial world anchors: p_world = p_scene @ rot.T + orig
    world_ctrs = trajs_ctrs @ rot.T + orig
    world_headings = trajs_theta + theta_global

    ego_id = actor_ids[0]
    ego = EgoObservation(
        timestamp=sim_time,
        x=float(ego_state[0]),
        y=float(ego_state[1]),
        heading=float(ego_state[3]),
        speed=float(ego_state[2]),
        acceleration=float(ego_ctrl[0]),
        steering_angle=float(ego_ctrl[1]),
        actor_id=ego_id,
    )

    # Reconstruct external actor observations from fixture anchors & initial predicted velocity.
    probs = cls.reshape(-1)
    top_mode = int(np.argmax(probs))
    exos: list[ActorObservation] = []
    for i in range(1, n_actors):
        total_rot = rot @ actor_rots[i]
        v0_world = vel[i, top_mode, 0] @ total_rot.T
        exos.append(
            ActorObservation(
                actor_id=actor_ids[i],
                actor_type=actor_cats[i] if i < len(actor_cats) else "exo",
                timestamp=sim_time,
                x=float(world_ctrs[i, 0]),
                y=float(world_ctrs[i, 1]),
                heading=float(world_headings[i]),
                vx=float(v0_world[0]),
                vy=float(v0_world[1]),
                length=None,
                width=None,
                is_valid=True,
                is_occluded=False,
            )
        )

    obs = ObservationFrame(
        timestamp=sim_time,
        coordinate_frame=coordinate_frame,
        ego=ego,
        actors=exos,
        route_polyline=target_lane if target_lane.size > 0 else np.zeros((0, 2), dtype=np.float64),
        source_id=npz_path.stem,
    )

    horizon_s = float(pred_len * sample_period_s)
    request_id = f"m0_fixture:{npz_path.stem}"
    request = PredictionRequest(
        observation=obs,
        branch_context_id=None,
        conditioned_history=None,
        horizon_s=horizon_s,
        sample_period_s=sample_period_s,
        coordinate_frame=coordinate_frame,
        request_id=request_id,
    )

    timestamps = sim_time + np.arange(1, pred_len + 1, dtype=np.float64) * sample_period_s
    hypotheses: list[JointInteractionHypothesis] = []
    # Sort modes descending by probability to match legacy prune_merge ordering.
    mode_order = np.argsort(-probs)
    for mode_idx in mode_order:
        m = int(mode_idx)
        actor_trajs: dict[str, ActorPredictedTrajectory] = {}
        for i in range(n_actors):
            r_act = actor_rots[i]
            total_rot = rot @ r_act
            # Exact legacy MIND transform:
            # pos_scene = pos_act @ r_act.T + trajs_ctrs[i]
            # pos_world = pos_scene @ rot.T + orig
            pos_scene = reg[i, m, :, :2] @ r_act.T + trajs_ctrs[i]
            pos_world = pos_scene @ rot.T + orig
            vel_world = (vel[i, m] @ r_act.T) @ rot.T
            hdg_world = np.arctan2(vel_world[:, 1], vel_world[:, 0])
            cov_world = _decode_world_covariance(reg[i, m, :, 2:], total_rot)
            actor_trajs[actor_ids[i]] = ActorPredictedTrajectory(
                actor_id=actor_ids[i],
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
                interaction_tags={"legacy_mind_fixture"},
                topology_hint={"legacy_mode_index": m, "fixture": npz_path.name},
                confidence_semantics=ConfidenceSemantics.NORMALIZED_CONDITIONAL,
                source_id=npz_path.name,
            )
        )

    batch = PredictionBatch(
        request_id=request_id,
        parent_context_id=None,
        hypotheses=hypotheses,
        supports_conditioned_prediction=False,
        prediction_latency_ms=0.0,
        provider_name="legacy_mind_m0_fixture",
        provider_version="m0",
        coordinate_frame=coordinate_frame,
        horizon_status=HorizonStatus.COMPLETE,
        is_empty_prediction=False,
    )
    return obs, request, batch


class LegacyFixturePredictionProvider:
    """One-shot PredictionProvider replaying a frozen M0 prediction fixture."""

    def __init__(self, prediction_npz_path: str | Path, *, sample_period_s: float = 0.1) -> None:
        self._path = Path(prediction_npz_path)
        self.observation, self.default_request, self._batch = load_m0_prediction_fixture(
            self._path, sample_period_s=sample_period_s
        )

    @property
    def supports_conditioned_prediction(self) -> bool:
        return False

    def predict(self, request: PredictionRequest) -> PredictionBatch:
        if request.is_conditioned:
            raise ContractValidationError(
                "LegacyFixturePredictionProvider replays a frozen root snapshot and "
                "does not support conditioned prediction"
            )
        return PredictionBatch(
            request_id=request.request_id,
            parent_context_id=None,
            hypotheses=list(self._batch.hypotheses),
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.0,
            provider_name=self._batch.provider_name,
            provider_version=self._batch.provider_version,
            coordinate_frame=self._batch.coordinate_frame,
            probability_normalized=self._batch.probability_normalized,
            raw_probability_sum=self._batch.raw_probability_sum,
            horizon_status=self._batch.horizon_status,
            is_empty_prediction=self._batch.is_empty_prediction,
        )
