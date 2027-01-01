"""Interaction topology extraction and merge-compatibility checks for AIME.

Extracts legacy MIND's cumulative relative-angle winding computation into a
pure-NumPy module with NaN-safe handling of zero-distance pairs and zero
external actors, while also guarding against merging modes with conflicting
interaction/passing-order tags (preparing for M3 interaction-event topology).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from planners.interactive_car.types import JointInteractionHypothesis


# Mutually exclusive tag groups that indicate distinct passing/interaction orders
# and therefore MUST NOT be merged even when geometric trajectories are close.
CONFLICT_ORDER_TAG_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"ego_first", "exo_first"}),
    frozenset({"cut_in", "stay_lane"}),
    frozenset({"yield", "cut_in_aggressive"}),
    frozenset({"overtake_left", "overtake_right", "follow"}),
    frozenset({"lead_braking", "car_following"}),
)


@dataclass(frozen=True)
class TopologyAnalysis:
    """Extracted interaction topology summary for one joint hypothesis."""

    mode_id: str
    ego_id: str
    exo_actor_ids: tuple[str, ...]
    cumulative_angle_changes: dict[str, float]
    min_clearance_m: dict[str, float]
    overall_min_clearance_m: float | None
    signature: str


def _wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(angle), np.cos(angle))


def compute_relative_angle_topology(
    hypothesis: JointInteractionHypothesis,
    *,
    ego_id: str = "AV",
    horizon_steps: int | None = None,
    eps: float = 1e-6,
    signature_bin_rad: float = math.pi / 6.0,
) -> TopologyAnalysis:
    """Compute cumulative relative-vector angle changes from ego to each exo actor.

    Matches legacy ``ScenarioTreeGenerator.prune_merge()`` topology calculation
    when exo actors are present, while safely handling:
    - zero external actors (returns ``signature='ego_only'``);
    - single-step trajectories (returns 0.0 cumulative angle change);
    - overlapping ego/exo positions (guards norm < eps so no NaN occurs).
    """
    if ego_id not in hypothesis.actor_trajectories:
        raise ValueError(f"Hypothesis '{hypothesis.mode_id}' missing ego_id '{ego_id}'")

    ego_pos = hypothesis.actor_trajectories[ego_id].positions
    if horizon_steps is not None:
        ego_pos = ego_pos[:horizon_steps]

    exo_ids = tuple(aid for aid in hypothesis.actor_trajectories.keys() if aid != ego_id)
    if not exo_ids:
        tags_part = ",".join(sorted(hypothesis.interaction_tags)) if hypothesis.interaction_tags else "none"
        return TopologyAnalysis(
            mode_id=hypothesis.mode_id,
            ego_id=ego_id,
            exo_actor_ids=(),
            cumulative_angle_changes={},
            min_clearance_m={},
            overall_min_clearance_m=None,
            signature=f"ego_only|tags:{tags_part}",
        )

    cum_angles: dict[str, float] = {}
    clearances: dict[str, float] = {}
    sig_parts: list[str] = []

    for aid in exo_ids:
        exo_pos = hypothesis.actor_trajectories[aid].positions
        if horizon_steps is not None:
            exo_pos = exo_pos[:horizon_steps]
        n = min(ego_pos.shape[0], exo_pos.shape[0])
        rel = exo_pos[:n] - ego_pos[:n]
        norms = np.linalg.norm(rel, axis=-1)
        min_dist = float(np.min(norms)) if norms.size > 0 else float("inf")
        clearances[aid] = min_dist

        if n < 2:
            cum_angle = 0.0
        else:
            valid = norms > eps
            if int(np.sum(valid)) < 2:
                cum_angle = 0.0
            else:
                # Compute headings on valid relative vectors; skip degenerate zero-norm pairs.
                rel_valid = rel[valid]
                ang = np.arctan2(rel_valid[:, 1], rel_valid[:, 0])
                diff = ang[1:] - ang[:-1]
                diff = np.arctan2(np.sin(diff), np.cos(diff))
                cum_angle = float(np.sum(diff))
        cum_angles[aid] = cum_angle

    # Build deterministic signature sorted by exo actor_id.
    for aid in sorted(exo_ids):
        binned = int(round(cum_angles[aid] / max(signature_bin_rad, 1e-6)))
        sig_parts.append(f"{aid}:{binned}")

    # Include conflict-order tags if present so different passing orders get distinct signatures.
    order_tags = sorted(
        tag
        for group in CONFLICT_ORDER_TAG_GROUPS
        for tag in hypothesis.interaction_tags
        if tag in group
    )
    tag_suffix = f"|order:{','.join(order_tags)}" if order_tags else ""
    signature = f"rel_ang({';'.join(sig_parts)}){tag_suffix}"
    overall_min = min(clearances.values()) if clearances else None

    return TopologyAnalysis(
        mode_id=hypothesis.mode_id,
        ego_id=ego_id,
        exo_actor_ids=exo_ids,
        cumulative_angle_changes=cum_angles,
        min_clearance_m=clearances,
        overall_min_clearance_m=overall_min,
        signature=signature,
    )


def has_conflicting_order_tags(tags1: Iterable[str], tags2: Iterable[str]) -> bool:
    """Return True if two modes carry mutually exclusive passing/interaction order tags."""
    s1 = set(tags1)
    s2 = set(tags2)
    for group in CONFLICT_ORDER_TAG_GROUPS:
        g1 = s1 & group
        g2 = s2 & group
        if g1 and g2 and g1 != g2:
            return True
    return False


def topologies_compatible(
    t1: TopologyAnalysis,
    t2: TopologyAnalysis,
    *,
    angle_threshold_rad: float = math.pi / 6.0,
    require_same_order_tags: bool = True,
    tags1: Iterable[str] = (),
    tags2: Iterable[str] = (),
) -> bool:
    """Return True iff two modes share compatible interaction topology for merging.

    Matches legacy MIND's ``abs(wrap(topos_1 - topos_2)) <= pi/6`` across all
    shared exo actors, and (when ``require_same_order_tags=True``) forbids
    merging modes with conflicting passing/interaction order tags.
    """
    if require_same_order_tags and has_conflicting_order_tags(tags1, tags2):
        return False

    common_exos = set(t1.cumulative_angle_changes.keys()) & set(t2.cumulative_angle_changes.keys())
    if not common_exos:
        # Ego-only modes: compatible unless tags conflict.
        return not (require_same_order_tags and has_conflicting_order_tags(tags1, tags2))

    for aid in common_exos:
        raw_diff = t1.cumulative_angle_changes[aid] - t2.cumulative_angle_changes[aid]
        wrapped = abs(float(_wrap_angle(raw_diff)))
        if wrapped > angle_threshold_rad:
            return False
    return True
