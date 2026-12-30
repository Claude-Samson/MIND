"""PredictionProvider protocol and request/response cross-validation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from planners.interactive_car.types import (
    ContractValidationError,
    HorizonStatus,
    PredictionBatch,
    PredictionRequest,
)


@runtime_checkable
class PredictionProvider(Protocol):
    """Protocol decoupling AIME from any concrete neural network or predictor."""

    def predict(self, request: PredictionRequest) -> PredictionBatch:
        """Produce joint interaction hypotheses for ``request``."""
        ...

    @property
    def supports_conditioned_prediction(self) -> bool:
        """Whether the provider genuinely supports branch-conditioned re-prediction."""
        ...


def validate_prediction_batch(
    batch: PredictionBatch,
    request: PredictionRequest | None = None,
    *,
    prob_tol: float = 1e-4,
    horizon_tol_s: float = 1e-3,
    allow_unknown_actors: bool = False,
) -> PredictionBatch:
    """Validate a ``PredictionBatch`` and optionally cross-check against its request.

    Enforces:
    - Request ID, parent context ID, and coordinate frame alignment;
    - Conditioned request rejection when the provider does not support
      conditioned prediction (prevents faking recursive branching);
    - Probability sum tolerance for normalized batches;
    - Actor ID association against the observation frame (and explicit rejection
      of unknown actors unless ``allow_unknown_actors=True``);
    - Explicit horizon sufficiency check: if the predicted horizon falls short
      of ``request.horizon_s``, ``batch.horizon_status`` MUST be
      ``HorizonStatus.SHORT_HORIZON`` (no silent extrapolation).
    """
    if not isinstance(batch, PredictionBatch):
        raise ContractValidationError(f"Expected PredictionBatch, got {type(batch).__name__}")

    if not batch.is_empty_prediction and batch.probability_normalized:
        psum = batch.probability_sum
        if abs(psum - 1.0) > prob_tol:
            raise ContractValidationError(
                f"Batch probability sum {psum:.6f} deviates from 1.0 by more than {prob_tol}"
            )

    if request is None:
        return batch

    if not isinstance(request, PredictionRequest):
        raise ContractValidationError(f"Expected PredictionRequest, got {type(request).__name__}")

    if batch.request_id != request.request_id:
        raise ContractValidationError(
            f"batch.request_id ('{batch.request_id}') != request.request_id ('{request.request_id}')"
        )

    if batch.parent_context_id != request.branch_context_id:
        raise ContractValidationError(
            f"batch.parent_context_id ('{batch.parent_context_id}') != "
            f"request.branch_context_id ('{request.branch_context_id}')"
        )

    if batch.coordinate_frame != request.coordinate_frame:
        raise ContractValidationError(
            f"batch.coordinate_frame ('{batch.coordinate_frame}') != "
            f"request.coordinate_frame ('{request.coordinate_frame}')"
        )

    if request.is_conditioned and not batch.supports_conditioned_prediction:
        raise ContractValidationError(
            "Received conditioned PredictionRequest, but PredictionBatch reports "
            "supports_conditioned_prediction=False"
        )

    if batch.is_empty_prediction:
        return batch

    known_actor_ids = request.observation.all_actor_ids
    ego_id = request.observation.ego.actor_id

    # Determine reference start timestamp (either conditioned history end or observation time).
    ref_start_time = request.observation.timestamp
    if isinstance(request.conditioned_history, dict) and ego_id in request.conditioned_history:
        ego_hist = request.conditioned_history[ego_id]
        if hasattr(ego_hist, "timestamps") and len(ego_hist.timestamps) > 0:
            ref_start_time = float(ego_hist.timestamps[-1])

    required_end_time = ref_start_time + request.horizon_s

    for hyp in batch.hypotheses:
        if ego_id not in hyp.actor_trajectories:
            raise ContractValidationError(
                f"hypothesis[{hyp.mode_id}] is missing ego actor_id '{ego_id}'"
            )
        if not allow_unknown_actors:
            unknown = set(hyp.actor_trajectories.keys()) - known_actor_ids
            if unknown:
                raise ContractValidationError(
                    f"hypothesis[{hyp.mode_id}] contains unknown actor_ids {sorted(unknown)} "
                    f"not present in observation"
                )
        # Check timestamps start after reference time (or at reference time).
        first_t = float(hyp.timestamps[0])
        if first_t < ref_start_time - horizon_tol_s:
            raise ContractValidationError(
                f"hypothesis[{hyp.mode_id}] starts at {first_t:.4f}s before reference time {ref_start_time:.4f}s"
            )
        achieved_end = float(hyp.end_time)
        is_short = achieved_end + horizon_tol_s < required_end_time
        if is_short and batch.horizon_status != HorizonStatus.SHORT_HORIZON:
            raise ContractValidationError(
                f"hypothesis[{hyp.mode_id}] ends at {achieved_end:.4f}s < required "
                f"{required_end_time:.4f}s without marking horizon_status=SHORT_HORIZON"
            )

    return batch
