"""Explicit probability accounting for AIME pruning, merging, and residual mass.

Guarantees that probability mass is never silently dropped during mode merging
(fixing LEG-03) nor hidden behind unconditional post-hoc renormalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from planners.interactive_car.types import (
    ContractValidationError,
    JointInteractionHypothesis,
    PredictionBatch,
)


@dataclass(frozen=True)
class ParentProbabilityAccounting:
    """Audit summary of conditional probability decomposition at one parent node."""

    retained_mass: float
    pruned_mass: float
    residual_mass: float
    merged_absorbed_mass: float
    dropped_merge_mass: float
    total_accounted_mass: float
    is_conserved: bool


def prepare_hypothesis_probabilities(
    batch: PredictionBatch,
    *,
    tol: float = 1e-4,
) -> tuple[dict[str, float], float, list[str]]:
    """Extract validated per-mode conditional probabilities and any residual mass.

    Returns ``(probs_by_mode_id, residual_mass, warnings)``.
    - If ``batch.probability_normalized`` is True, sum must lie within ``tol`` of 1.0;
      tiny floating-point shortfalls (``0 < 1 - sum <= tol``) are absorbed into
      ``residual_mass`` so conservation remains exact.
    - If ``batch.probability_normalized`` is False:
      - When ``sum <= 1.0``, the missing probability ``1.0 - sum`` is recorded
        explicitly as ``residual_mass`` (never silently normalized away).
      - When ``sum > 1.0``, scores are normalized explicitly and a warning is emitted.
    """
    warnings: list[str] = []
    if batch.is_empty_prediction or len(batch.hypotheses) == 0:
        return {}, 1.0, warnings

    probs: dict[str, float] = {}
    total = 0.0
    for hyp in batch.hypotheses:
        p = float(hyp.conditional_probability)
        if not math.isfinite(p) or p < 0.0:
            raise ContractValidationError(
                f"Invalid conditional_probability={p} for mode '{hyp.mode_id}'"
            )
        probs[hyp.mode_id] = p
        total += p

    if total <= 0.0:
        warnings.append("all_hypotheses_zero_probability")
        return probs, 1.0, warnings

    if batch.probability_normalized:
        if abs(total - 1.0) > tol:
            raise ContractValidationError(
                f"Normalized batch probability sum {total:.6f} deviates from 1.0 (> {tol})"
            )
        if total > 1.0:
            # Tiny floating-point overshoot within tol: scale back strictly within tol.
            probs = {k: v / total for k, v in probs.items()}
            residual = 0.0
        else:
            residual = max(0.0, 1.0 - total)
        return probs, residual, warnings

    # Unnormalized batch: preserve missing mass explicitly when total <= 1.0.
    if total <= 1.0:
        residual = max(0.0, 1.0 - total)
        if residual > tol:
            warnings.append(f"unnormalized_batch_residual_mass:{residual:.6f}")
        return probs, residual, warnings

    warnings.append(f"unnormalized_batch_rescaled_from:{total:.6f}")
    probs = {k: v / total for k, v in probs.items()}
    return probs, 0.0, warnings


def verify_parent_probability_accounting(
    retained_probs: Sequence[float],
    *,
    pruned_mass: float,
    residual_mass: float,
    merged_absorbed_mass: float = 0.0,
    dropped_merge_mass: float = 0.0,
    tol: float = 1e-4,
) -> ParentProbabilityAccounting:
    """Verify ``sum(retained) + pruned_mass + residual_mass == 1`` within ``tol``."""
    retained = float(sum(retained_probs))
    pruned = float(pruned_mass)
    residual = float(residual_mass)
    total = retained + pruned + residual
    return ParentProbabilityAccounting(
        retained_mass=retained,
        pruned_mass=pruned,
        residual_mass=residual,
        merged_absorbed_mass=float(merged_absorbed_mass),
        dropped_merge_mass=float(dropped_merge_mass),
        total_accounted_mass=total,
        is_conserved=(abs(total - 1.0) <= tol),
    )
