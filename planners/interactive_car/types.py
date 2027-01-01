"""Core data contracts for passenger-car interactive planning.

All quantities use SI units (seconds, meters, m/s, rad) in an explicitly
declared local Cartesian coordinate frame. This module has zero dependency on
``planners.mind``, ``planners.ilqr``, ``torch``, or ``av2``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np


class ContractValidationError(ValueError):
    """Raised when an input/output data contract violates structural invariants."""


class PlannerStatus(str, Enum):
    """Explicit planning cycle outcome; failures never masquerade as success."""

    SUCCESS = "SUCCESS"
    NO_PREDICTION = "NO_PREDICTION"
    NO_FEASIBLE_SCENARIO = "NO_FEASIBLE_SCENARIO"
    OPTIMIZATION_FAILED = "OPTIMIZATION_FAILED"
    OPTIMIZATION_TIMEOUT = "OPTIMIZATION_TIMEOUT"
    SAFETY_REJECTED = "SAFETY_REJECTED"
    INVALID_INPUT = "INVALID_INPUT"


class ConfidenceSemantics(str, Enum):
    """Semantics of hypothesis confidence/probability values."""

    NORMALIZED_CONDITIONAL = "normalized_conditional"
    UNNORMALIZED_SCORES = "unnormalized_scores"
    LIKELIHOOD_RATIO = "likelihood_ratio"


class CovarianceSemantics(str, Enum):
    """Coordinate frame and meaning of 2x2 position covariance tensors."""

    NONE = "none"
    WORLD_XY_2X2 = "world_xy_2x2"
    ACTOR_LOCAL_XY_2X2 = "actor_local_xy_2x2"
    ISOTROPIC_XY_2X2 = "isotropic_xy_2x2"


class HorizonStatus(str, Enum):
    """Explicit indicator of whether a prediction satisfies the requested horizon."""

    COMPLETE = "complete"
    SHORT_HORIZON = "short_horizon"
    EMPTY = "empty"


def _require_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ContractValidationError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ContractValidationError(f"{name} must be finite, got {value}")
    return val


def _require_positive_float(name: str, value: float) -> float:
    val = _require_finite_float(name, value)
    if val <= 0.0:
        raise ContractValidationError(f"{name} must be > 0, got {val}")
    return val


def _require_non_empty_str(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{name} must be a non-empty string")
    return value


def _to_finite_array(name: str, value: Any, *, ndim: int, last_dim: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != ndim:
        raise ContractValidationError(
            f"{name} must have ndim={ndim}, got shape {arr.shape}"
        )
    if last_dim is not None and arr.shape[-1] != last_dim:
        raise ContractValidationError(
            f"{name} must have last dim {last_dim}, got shape {arr.shape}"
        )
    if arr.size > 0 and not np.isfinite(arr).all():
        raise ContractValidationError(f"{name} contains NaN or Inf values")
    return arr


@dataclass(frozen=True)
class EgoObservation:
    """Ego passenger-car state observation at a single timestamp."""

    timestamp: float
    x: float
    y: float
    heading: float
    speed: float
    acceleration: float
    steering_angle: float
    actor_id: str = "AV"
    length: float = 4.6
    width: float = 1.9

    def __post_init__(self) -> None:
        _require_non_empty_str("ego.actor_id", self.actor_id)
        _require_finite_float("ego.timestamp", self.timestamp)
        _require_finite_float("ego.x", self.x)
        _require_finite_float("ego.y", self.y)
        _require_finite_float("ego.heading", self.heading)
        _require_finite_float("ego.speed", self.speed)
        _require_finite_float("ego.acceleration", self.acceleration)
        _require_finite_float("ego.steering_angle", self.steering_angle)
        _require_positive_float("ego.length", self.length)
        _require_positive_float("ego.width", self.width)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        return np.array(
            [self.speed * math.cos(self.heading), self.speed * math.sin(self.heading)],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ActorObservation:
    """External traffic participant observation.

    Invalid or occluded actors MUST be represented with ``is_valid=False``
    rather than fabricated zero-velocity valid observations.
    """

    actor_id: str
    actor_type: str
    timestamp: float
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float | None
    width: float | None
    is_valid: bool
    is_occluded: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str("actor.actor_id", self.actor_id)
        _require_non_empty_str("actor.actor_type", self.actor_type)
        _require_finite_float("actor.timestamp", self.timestamp)
        if not isinstance(self.is_valid, bool):
            raise ContractValidationError("actor.is_valid must be bool")
        if not isinstance(self.is_occluded, bool):
            raise ContractValidationError("actor.is_occluded must be bool")
        if self.is_valid:
            _require_finite_float(f"actor[{self.actor_id}].x", self.x)
            _require_finite_float(f"actor[{self.actor_id}].y", self.y)
            _require_finite_float(f"actor[{self.actor_id}].heading", self.heading)
            _require_finite_float(f"actor[{self.actor_id}].vx", self.vx)
            _require_finite_float(f"actor[{self.actor_id}].vy", self.vy)
        if self.length is not None:
            _require_positive_float(f"actor[{self.actor_id}].length", self.length)
        if self.width is not None:
            _require_positive_float(f"actor[{self.actor_id}].width", self.width)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class ObservationFrame:
    """Unified planner observation frame decoupled from dataset schemas."""

    timestamp: float
    coordinate_frame: str
    ego: EgoObservation
    actors: list[ActorObservation]
    route_polyline: np.ndarray
    drivable_area: Any | None = None
    source_id: str = ""
    target_speed_mps: float | None = None

    def __post_init__(self) -> None:
        self.timestamp = _require_finite_float("observation.timestamp", self.timestamp)
        _require_non_empty_str("observation.coordinate_frame", self.coordinate_frame)
        if not isinstance(self.ego, EgoObservation):
            raise ContractValidationError("observation.ego must be EgoObservation")
        if abs(self.ego.timestamp - self.timestamp) > 1e-3:
            raise ContractValidationError(
                f"ego.timestamp ({self.ego.timestamp}) disagrees with "
                f"observation.timestamp ({self.timestamp})"
            )
        seen_ids: set[str] = set()
        for actor in self.actors:
            if not isinstance(actor, ActorObservation):
                raise ContractValidationError("observation.actors elements must be ActorObservation")
            if actor.actor_id == self.ego.actor_id:
                raise ContractValidationError(
                    f"External actor_id '{actor.actor_id}' collides with ego.actor_id"
                )
            if actor.actor_id in seen_ids:
                raise ContractValidationError(f"Duplicate actor_id '{actor.actor_id}' in observation")
            seen_ids.add(actor.actor_id)
        poly = _to_finite_array("observation.route_polyline", self.route_polyline, ndim=2, last_dim=2)
        self.route_polyline = poly
        if self.target_speed_mps is not None:
            val = _require_finite_float("observation.target_speed_mps", self.target_speed_mps)
            if val < 0.0:
                raise ContractValidationError(f"observation.target_speed_mps must be >= 0, got {val}")
            self.target_speed_mps = val

    @property
    def valid_actors(self) -> list[ActorObservation]:
        return [actor for actor in self.actors if actor.is_valid]

    @property
    def all_actor_ids(self) -> set[str]:
        return {self.ego.actor_id} | {actor.actor_id for actor in self.actors}

    @property
    def valid_actor_ids(self) -> set[str]:
        return {self.ego.actor_id} | {actor.actor_id for actor in self.actors if actor.is_valid}


@dataclass
class ConditionedActorHistory:
    """Conditioned rollout history for an actor up to a scenario branch point."""

    actor_id: str
    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray | None = None
    headings: np.ndarray | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("conditioned_history.actor_id", self.actor_id)
        ts = _to_finite_array(f"conditioned[{self.actor_id}].timestamps", self.timestamps, ndim=1)
        if ts.shape[0] == 0:
            raise ContractValidationError(f"conditioned[{self.actor_id}].timestamps cannot be empty")
        if ts.shape[0] > 1 and not np.all(np.diff(ts) > 0.0):
            raise ContractValidationError(
                f"conditioned[{self.actor_id}].timestamps must be strictly increasing"
            )
        pos = _to_finite_array(f"conditioned[{self.actor_id}].positions", self.positions, ndim=2, last_dim=2)
        if pos.shape[0] != ts.shape[0]:
            raise ContractValidationError(
                f"conditioned[{self.actor_id}] positions length {pos.shape[0]} != timestamps length {ts.shape[0]}"
            )
        self.timestamps = ts
        self.positions = pos
        if self.velocities is not None:
            vel = _to_finite_array(
                f"conditioned[{self.actor_id}].velocities", self.velocities, ndim=2, last_dim=2
            )
            if vel.shape[0] != ts.shape[0]:
                raise ContractValidationError(
                    f"conditioned[{self.actor_id}] velocities length mismatch"
                )
            self.velocities = vel
        if self.headings is not None:
            hdg = _to_finite_array(f"conditioned[{self.actor_id}].headings", self.headings, ndim=1)
            if hdg.shape[0] != ts.shape[0]:
                raise ContractValidationError(
                    f"conditioned[{self.actor_id}] headings length mismatch"
                )
            self.headings = hdg


@dataclass(frozen=True)
class PredictionRequest:
    """Request passed from AIME/planner to any PredictionProvider."""

    observation: ObservationFrame
    branch_context_id: str | None
    conditioned_history: Mapping[str, ConditionedActorHistory] | Any | None
    horizon_s: float
    sample_period_s: float
    coordinate_frame: str
    request_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.observation, ObservationFrame):
            raise ContractValidationError("request.observation must be ObservationFrame")
        _require_positive_float("request.horizon_s", self.horizon_s)
        _require_positive_float("request.sample_period_s", self.sample_period_s)
        if self.sample_period_s > self.horizon_s + 1e-9:
            raise ContractValidationError(
                f"request.sample_period_s ({self.sample_period_s}) exceeds horizon_s ({self.horizon_s})"
            )
        _require_non_empty_str("request.coordinate_frame", self.coordinate_frame)
        if self.coordinate_frame != self.observation.coordinate_frame:
            raise ContractValidationError(
                f"request.coordinate_frame ('{self.coordinate_frame}') != "
                f"observation.coordinate_frame ('{self.observation.coordinate_frame}')"
            )
        _require_non_empty_str("request.request_id", self.request_id)
        if self.branch_context_id is not None:
            _require_non_empty_str("request.branch_context_id", self.branch_context_id)

    @property
    def is_conditioned(self) -> bool:
        return self.branch_context_id is not None or self.conditioned_history is not None

    @property
    def expected_steps(self) -> int:
        return max(1, int(round(self.horizon_s / self.sample_period_s)))


@dataclass
class ActorPredictedTrajectory:
    """Predicted trajectory of a single actor inside a joint interaction mode."""

    actor_id: str
    timestamps: np.ndarray
    positions: np.ndarray
    headings: np.ndarray | None = None
    velocities: np.ndarray | None = None
    covariance: np.ndarray | None = None
    covariance_semantics: CovarianceSemantics = CovarianceSemantics.NONE
    occupancy: Any | None = None
    shape_length: float | None = None
    shape_width: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("trajectory.actor_id", self.actor_id)
        ts = _to_finite_array(f"trajectory[{self.actor_id}].timestamps", self.timestamps, ndim=1)
        if ts.shape[0] == 0:
            raise ContractValidationError(f"trajectory[{self.actor_id}].timestamps cannot be empty")
        if ts.shape[0] > 1 and not np.all(np.diff(ts) > 0.0):
            raise ContractValidationError(
                f"trajectory[{self.actor_id}].timestamps must be strictly increasing"
            )
        pos = _to_finite_array(f"trajectory[{self.actor_id}].positions", self.positions, ndim=2, last_dim=2)
        if pos.shape[0] != ts.shape[0]:
            raise ContractValidationError(
                f"trajectory[{self.actor_id}] positions length {pos.shape[0]} != timestamps length {ts.shape[0]}"
            )
        self.timestamps = ts
        self.positions = pos

        if self.headings is not None:
            hdg = _to_finite_array(f"trajectory[{self.actor_id}].headings", self.headings, ndim=1)
            if hdg.shape[0] != ts.shape[0]:
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}] headings length {hdg.shape[0]} != {ts.shape[0]}"
                )
            self.headings = hdg

        if self.velocities is not None:
            vel = _to_finite_array(
                f"trajectory[{self.actor_id}].velocities", self.velocities, ndim=2, last_dim=2
            )
            if vel.shape[0] != ts.shape[0]:
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}] velocities length {vel.shape[0]} != {ts.shape[0]}"
                )
            self.velocities = vel

        if isinstance(self.covariance_semantics, str):
            self.covariance_semantics = CovarianceSemantics(self.covariance_semantics)

        if self.covariance is not None:
            cov = _to_finite_array(f"trajectory[{self.actor_id}].covariance", self.covariance, ndim=3, last_dim=2)
            if cov.shape != (ts.shape[0], 2, 2):
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}].covariance must have shape ({ts.shape[0]}, 2, 2), got {cov.shape}"
                )
            if self.covariance_semantics == CovarianceSemantics.NONE:
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}] provided covariance without declaring covariance_semantics"
                )
            a00 = cov[:, 0, 0]
            a01 = cov[:, 0, 1]
            a10 = cov[:, 1, 0]
            a11 = cov[:, 1, 1]
            if float(np.max(np.abs(a01 - a10))) > 1e-6:
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}].covariance matrices must be symmetric"
                )
            # Exact closed-form minimum eigenvalue for 2x2 symmetric matrices (100x faster than eigvalsh).
            b = 0.5 * (a01 + a10)
            disc = np.sqrt(np.maximum((a00 - a11) ** 2 + 4.0 * b * b, 0.0))
            min_eig = float(np.min(0.5 * ((a00 + a11) - disc)))
            if min_eig < -1e-6:
                raise ContractValidationError(
                    f"trajectory[{self.actor_id}].covariance must be positive semi-definite, "
                    f"min eigenvalue={min_eig}"
                )
            self.covariance = cov

        if self.shape_length is not None:
            _require_positive_float(f"trajectory[{self.actor_id}].shape_length", self.shape_length)
        if self.shape_width is not None:
            _require_positive_float(f"trajectory[{self.actor_id}].shape_width", self.shape_width)

    @property
    def num_steps(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def start_time(self) -> float:
        return float(self.timestamps[0])

    @property
    def end_time(self) -> float:
        return float(self.timestamps[-1])

    @property
    def duration_s(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0])

    def max_sigma(self) -> np.ndarray | None:
        """Largest positional standard deviation sqrt(lambda_max(Sigma)) per step."""
        if self.covariance is None:
            return None
        a00 = self.covariance[:, 0, 0]
        b = 0.5 * (self.covariance[:, 0, 1] + self.covariance[:, 1, 0])
        a11 = self.covariance[:, 1, 1]
        eig_max = 0.5 * ((a00 + a11) + np.sqrt(np.maximum((a00 - a11) ** 2 + 4.0 * b * b, 0.0)))
        return np.sqrt(np.maximum(eig_max, 0.0))


@dataclass
class JointInteractionHypothesis:
    """One joint multi-actor interaction future conditioned on a parent context."""

    mode_id: str
    conditional_probability: float
    actor_trajectories: dict[str, ActorPredictedTrajectory]
    interaction_tags: set[str] = field(default_factory=set)
    topology_hint: Any | None = None
    confidence_semantics: ConfidenceSemantics = ConfidenceSemantics.NORMALIZED_CONDITIONAL
    source_id: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str("hypothesis.mode_id", self.mode_id)
        prob = _require_finite_float(
            f"hypothesis[{self.mode_id}].conditional_probability",
            self.conditional_probability,
        )
        if prob < 0.0:
            raise ContractValidationError(
                f"hypothesis[{self.mode_id}].conditional_probability must be >= 0, got {prob}"
            )
        if isinstance(self.confidence_semantics, str):
            self.confidence_semantics = ConfidenceSemantics(self.confidence_semantics)
        if (
            self.confidence_semantics == ConfidenceSemantics.NORMALIZED_CONDITIONAL
            and prob > 1.0 + 1e-6
        ):
            raise ContractValidationError(
                f"hypothesis[{self.mode_id}].conditional_probability must be <= 1, got {prob}"
            )
        self.conditional_probability = prob

        if not isinstance(self.actor_trajectories, dict) or len(self.actor_trajectories) == 0:
            raise ContractValidationError(
                f"hypothesis[{self.mode_id}].actor_trajectories must be a non-empty dict"
            )
        ref_timestamps: np.ndarray | None = None
        for actor_id, traj in self.actor_trajectories.items():
            if not isinstance(traj, ActorPredictedTrajectory):
                raise ContractValidationError(
                    f"hypothesis[{self.mode_id}].actor_trajectories['{actor_id}'] "
                    f"must be ActorPredictedTrajectory"
                )
            if actor_id != traj.actor_id:
                raise ContractValidationError(
                    f"hypothesis[{self.mode_id}] dict key '{actor_id}' != traj.actor_id '{traj.actor_id}'"
                )
            if ref_timestamps is None:
                ref_timestamps = traj.timestamps
            elif traj.timestamps.shape != ref_timestamps.shape or not np.allclose(
                traj.timestamps, ref_timestamps, atol=1e-6
            ):
                raise ContractValidationError(
                    f"hypothesis[{self.mode_id}] actor '{actor_id}' timestamps do not align "
                    f"with other actors in the same joint hypothesis"
                )
        self.interaction_tags = set(self.interaction_tags)

    @property
    def timestamps(self) -> np.ndarray:
        first = next(iter(self.actor_trajectories.values()))
        return first.timestamps

    @property
    def num_steps(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def end_time(self) -> float:
        return float(self.timestamps[-1])


@dataclass
class PredictionBatch:
    """Batch of joint interaction hypotheses returned by a PredictionProvider."""

    request_id: str
    parent_context_id: str | None
    hypotheses: list[JointInteractionHypothesis]
    supports_conditioned_prediction: bool
    prediction_latency_ms: float
    provider_name: str
    provider_version: str
    coordinate_frame: str = "world"
    probability_normalized: bool = True
    raw_probability_sum: float | None = None
    horizon_status: HorizonStatus = HorizonStatus.COMPLETE
    is_empty_prediction: bool = False
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str("batch.request_id", self.request_id)
        if self.parent_context_id is not None:
            _require_non_empty_str("batch.parent_context_id", self.parent_context_id)
        if not isinstance(self.supports_conditioned_prediction, bool):
            raise ContractValidationError("batch.supports_conditioned_prediction must be bool")
        lat = _require_finite_float("batch.prediction_latency_ms", self.prediction_latency_ms)
        if lat < 0.0:
            raise ContractValidationError(f"batch.prediction_latency_ms must be >= 0, got {lat}")
        self.prediction_latency_ms = lat
        _require_non_empty_str("batch.provider_name", self.provider_name)
        _require_non_empty_str("batch.provider_version", self.provider_version)
        _require_non_empty_str("batch.coordinate_frame", self.coordinate_frame)

        if isinstance(self.horizon_status, str):
            self.horizon_status = HorizonStatus(self.horizon_status)
        self.warnings = tuple(self.warnings)

        if len(self.hypotheses) == 0:
            if not self.is_empty_prediction:
                raise ContractValidationError(
                    "Empty hypotheses list requires is_empty_prediction=True (explicit no_prediction)"
                )
            if self.horizon_status == HorizonStatus.COMPLETE:
                self.horizon_status = HorizonStatus.EMPTY
            self.raw_probability_sum = 0.0
            return

        if self.is_empty_prediction:
            raise ContractValidationError(
                "is_empty_prediction=True is invalid when hypotheses is non-empty"
            )

        seen_modes: set[str] = set()
        prob_sum = 0.0
        for hyp in self.hypotheses:
            if not isinstance(hyp, JointInteractionHypothesis):
                raise ContractValidationError("batch.hypotheses elements must be JointInteractionHypothesis")
            if hyp.mode_id in seen_modes:
                raise ContractValidationError(f"Duplicate mode_id '{hyp.mode_id}' in PredictionBatch")
            seen_modes.add(hyp.mode_id)
            prob_sum += hyp.conditional_probability

        if self.raw_probability_sum is None:
            self.raw_probability_sum = float(prob_sum)
        else:
            self.raw_probability_sum = _require_finite_float(
                "batch.raw_probability_sum", self.raw_probability_sum
            )

        if self.probability_normalized and abs(prob_sum - 1.0) > 1e-4:
            raise ContractValidationError(
                f"Normalized PredictionBatch probability sum must be ~1.0, got {prob_sum:.6f}"
            )

    @property
    def probability_sum(self) -> float:
        return float(sum(h.conditional_probability for h in self.hypotheses))


@dataclass
class PlannerResult:
    """Standardized output returned by every planning cycle."""

    status: PlannerStatus
    selected_trajectory: Any | None
    scenario_tree: Any | None
    optimization_report: Any | None
    safety_report: Any | None
    planning_latency_ms: float
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            self.status = PlannerStatus(self.status)
        lat = _require_finite_float("planner_result.planning_latency_ms", self.planning_latency_ms)
        if lat < 0.0:
            raise ContractValidationError(f"planning_latency_ms must be >= 0, got {lat}")
        self.planning_latency_ms = lat
        if self.status == PlannerStatus.SUCCESS and self.selected_trajectory is None:
            raise ContractValidationError("PlannerStatus.SUCCESS requires a non-None selected_trajectory")
        if self.status != PlannerStatus.SUCCESS and self.fallback_reason is None:
            self.fallback_reason = self.status.value
