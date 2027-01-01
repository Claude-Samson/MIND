"""Adapter from legacy Simulator/LocalSemanticMap observations to ObservationFrame.

Duck-typed on ``LocalSemanticMap`` / ``AgentObservation`` attributes so this
adapter does not import ``planners.mind`` or require ``av2`` at import time.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from planners.interactive_car.types import (
    ActorObservation,
    ContractValidationError,
    EgoObservation,
    ObservationFrame,
)


# Canonical Argoverse 2 object-class dimensions (length_m, width_m) matching common/bbox.py.
DEFAULT_ACTOR_DIMS_BY_TYPE: dict[str, tuple[float, float]] = {
    "vehicle": (4.5, 2.0),
    "pedestrian": (0.5, 0.75),
    "cyclist": (1.5, 0.75),
    "motorcyclist": (1.5, 0.75),
    "bus": (7.0, 2.1),
    "static": (1.0, 1.0),
    "background": (1.0, 1.0),
    "construction": (1.0, 1.0),
    "riderless_bicycle": (1.5, 0.75),
    "unknown": (1.0, 1.0),
}


def _extract_bbox_dims(bbox: Any | None) -> tuple[float | None, float | None]:
    if bbox is None:
        return None, None
    # common/bbox.py uses `.l` and `.w`; also accept `.len`/`.length` and `.wid`/`.width`.
    length = getattr(bbox, "l", getattr(bbox, "len", getattr(bbox, "length", None)))
    width = getattr(bbox, "w", getattr(bbox, "wid", getattr(bbox, "width", None)))
    length_f = float(length) if length is not None and float(length) > 0.0 else None
    width_f = float(width) if width is not None and float(width) > 0.0 else None
    return length_f, width_f


def _actor_type_str(raw_type: Any) -> str:
    if raw_type is None:
        return "unknown"
    if hasattr(raw_type, "value"):
        return str(raw_type.value).lower()
    raw_s = str(raw_type).lower()
    if "." in raw_s:
        raw_s = raw_s.rsplit(".", 1)[-1]
    return raw_s


def resolve_actor_dimensions(
    actor_type: Any,
    bbox: Any | None = None,
    *,
    default_dims: tuple[float, float] = (4.5, 2.0),
) -> tuple[float, float]:
    """Resolve ``(length_m, width_m)`` from simulator bbox first, then AV2 object class."""
    b_len, b_wid = _extract_bbox_dims(bbox)
    if b_len is not None and b_wid is not None:
        return b_len, b_wid
    t_key = _actor_type_str(actor_type)
    c_len, c_wid = DEFAULT_ACTOR_DIMS_BY_TYPE.get(t_key, default_dims)
    return (
        b_len if b_len is not None else c_len,
        b_wid if b_wid is not None else c_wid,
    )


def from_local_semantic_map(
    lcl_smp: Any,
    *,
    ego_ctrl: Sequence[float] | np.ndarray = (0.0, 0.0),
    coordinate_frame: str = "world",
    source_id: str = "argo2_simulator",
    known_missing_actor_ids: Sequence[str] = (),
) -> ObservationFrame:
    """Convert a simulator ``LocalSemanticMap`` snapshot into ``ObservationFrame``.

    Any actor listed in ``known_missing_actor_ids`` that is absent from
    ``lcl_smp.exo_agents`` is emitted with ``is_valid=False`` and
    ``is_occluded=True`` rather than silently dropped or zero-filled as valid.
    """
    ego_agent = getattr(lcl_smp, "ego_agent", None)
    if ego_agent is None or getattr(ego_agent, "state", None) is None:
        raise ContractValidationError("lcl_smp.ego_agent with state is required")

    ego_state = np.asarray(ego_agent.state, dtype=np.float64).reshape(-1)
    if ego_state.shape[0] < 4:
        raise ContractValidationError(f"ego_agent.state must have >= 4 elements, got {ego_state.shape}")
    ctrl = np.asarray(ego_ctrl, dtype=np.float64).reshape(-1)
    if ctrl.shape[0] < 2:
        raise ContractValidationError(f"ego_ctrl must have >= 2 elements, got {ctrl.shape}")

    ts = float(getattr(ego_agent, "timestep", 0.0))
    ego_len, ego_wid = _extract_bbox_dims(getattr(ego_agent, "bbox", None))
    ego_id = str(getattr(ego_agent, "id", "AV"))
    ego = EgoObservation(
        timestamp=ts,
        x=float(ego_state[0]),
        y=float(ego_state[1]),
        heading=float(ego_state[3]),
        speed=float(ego_state[2]),
        acceleration=float(ctrl[0]),
        steering_angle=float(ctrl[1]),
        actor_id=ego_id,
        length=ego_len if ego_len is not None else 4.6,
        width=ego_wid if ego_wid is not None else 1.9,
    )

    actors: list[ActorObservation] = []
    present_ids: set[str] = set()
    for exo in getattr(lcl_smp, "exo_agents", []) or []:
        exo_id = str(exo.id)
        if exo_id == ego_id or exo_id in present_ids:
            continue
        present_ids.add(exo_id)
        exo_state = getattr(exo, "state", None)
        is_valid = exo_state is not None and bool(getattr(exo, "is_valid", True))
        if callable(is_valid):  # pragma: no cover
            is_valid = bool(is_valid())
        exo_type = _actor_type_str(getattr(exo, "type", "unknown"))
        exo_len, exo_wid = resolve_actor_dimensions(exo_type, getattr(exo, "bbox", None))
        if is_valid:
            arr = np.asarray(exo_state, dtype=np.float64).reshape(-1)
            spd = float(arr[2])
            hdg = float(arr[3])
            actors.append(
                ActorObservation(
                    actor_id=exo_id,
                    actor_type=exo_type,
                    timestamp=float(getattr(exo, "timestep", ts)),
                    x=float(arr[0]),
                    y=float(arr[1]),
                    heading=hdg,
                    vx=spd * math.cos(hdg),
                    vy=spd * math.sin(hdg),
                    length=exo_len,
                    width=exo_wid,
                    is_valid=True,
                    is_occluded=False,
                )
            )
        else:
            actors.append(
                ActorObservation(
                    actor_id=exo_id,
                    actor_type=exo_type,
                    timestamp=float(getattr(exo, "timestep", ts)),
                    x=math.nan,
                    y=math.nan,
                    heading=math.nan,
                    vx=math.nan,
                    vy=math.nan,
                    length=exo_len,
                    width=exo_wid,
                    is_valid=False,
                    is_occluded=True,
                )
            )

    for missing_id in known_missing_actor_ids:
        mid = str(missing_id)
        if mid != ego_id and mid not in present_ids:
            present_ids.add(mid)
            actors.append(
                ActorObservation(
                    actor_id=mid,
                    actor_type="unknown",
                    timestamp=ts,
                    x=math.nan,
                    y=math.nan,
                    heading=math.nan,
                    vx=math.nan,
                    vy=math.nan,
                    length=None,
                    width=None,
                    is_valid=False,
                    is_occluded=True,
                )
            )

    raw_lane = getattr(lcl_smp, "target_lane", None)
    if raw_lane is None:
        route_polyline = np.zeros((0, 2), dtype=np.float64)
    else:
        route_polyline = np.asarray(raw_lane, dtype=np.float64)
        if route_polyline.size == 0:
            route_polyline = np.zeros((0, 2), dtype=np.float64)

    target_vel = getattr(lcl_smp, "target_velocity", None)
    return ObservationFrame(
        timestamp=ts,
        coordinate_frame=coordinate_frame,
        ego=ego,
        actors=actors,
        route_polyline=route_polyline,
        drivable_area=getattr(lcl_smp, "map_data", None),
        source_id=source_id,
        target_speed_mps=float(target_vel) if target_vel is not None else None,
    )
