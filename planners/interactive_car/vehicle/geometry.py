"""Single-body passenger-car footprint geometry, exact OBB SAT clearance, and covering circles."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from planners.interactive_car.types import ContractValidationError
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class Circle2D:
    """2D circle used for smooth differentiable collision approximations."""

    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class OrientedBox2D:
    """2D oriented bounding box centered at ``(center_x, center_y)``."""

    center_x: float
    center_y: float
    heading: float
    length: float
    width: float

    def __post_init__(self) -> None:
        if self.length <= 0.0 or self.width <= 0.0:
            raise ContractValidationError("OrientedBox2D length and width must be > 0")

    @property
    def center(self) -> np.ndarray:
        return np.array([self.center_x, self.center_y], dtype=np.float64)

    @property
    def half_extents(self) -> tuple[float, float]:
        return 0.5 * self.length, 0.5 * self.width

    @property
    def bounding_radius(self) -> float:
        return 0.5 * math.hypot(self.length, self.width)

    def axes(self) -> np.ndarray:
        """Return 2x2 matrix whose rows are unit forward and left axes."""
        c = math.cos(self.heading)
        s = math.sin(self.heading)
        return np.array([[c, s], [-s, c]], dtype=np.float64)

    def corners(self) -> np.ndarray:
        """Return 4x2 CCW corners: front-left, rear-left, rear-right, front-right."""
        hl = 0.5 * self.length
        hw = 0.5 * self.width
        local = np.array(
            [[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]],
            dtype=np.float64,
        )
        c = math.cos(self.heading)
        s = math.sin(self.heading)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return local @ rot.T + self.center


def _point_to_segment_distance_xy(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _point_to_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return _point_to_segment_distance_xy(
        float(pt[0]), float(pt[1]), float(a[0]), float(a[1]), float(b[0]), float(b[1])
    )


def point_in_convex_polygon(point: np.ndarray, ccw_vertices: np.ndarray, *, tol: float = 1e-9) -> bool:
    """Return True if ``point`` lies inside or on the boundary of a CCW convex polygon."""
    pt = np.asarray(point, dtype=np.float64).reshape(2)
    verts = np.asarray(ccw_vertices, dtype=np.float64)
    n = verts.shape[0]
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        edge = b - a
        rel = pt - a
        cross = edge[0] * rel[1] - edge[1] * rel[0]
        if cross < -tol:
            return False
    return True


def _box_corners_and_axes_xy(
    box: OrientedBox2D,
) -> tuple[
    tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    float,
    float,
]:
    c = math.cos(box.heading)
    s = math.sin(box.heading)
    hl = 0.5 * box.length
    hw = 0.5 * box.width
    hlc = hl * c
    hls = hl * s
    hws = hw * s
    hwc = hw * c
    cx = box.center_x
    cy = box.center_y
    corners = (
        (cx + hlc - hws, cy + hls + hwc),
        (cx - hlc - hws, cy - hls + hwc),
        (cx - hlc + hws, cy - hls - hwc),
        (cx + hlc + hws, cy + hls - hwc),
    )
    return corners, c, s


def obb_signed_distance(box_a: OrientedBox2D, box_b: OrientedBox2D) -> float:
    """Exact signed distance between two 2D oriented bounding boxes via SAT.

    - Positive: exact minimum Euclidean separation between the two polygons.
    - Zero: touching boundary.
    - Negative: negated minimum translation penetration depth (overlapping).
    """
    ca, cos_a, sin_a = _box_corners_and_axes_xy(box_a)
    cb, cos_b, sin_b = _box_corners_and_axes_xy(box_b)
    axes = (
        (cos_a, sin_a),
        (-sin_a, cos_a),
        (cos_b, sin_b),
        (-sin_b, cos_b),
    )

    max_separation = -float("inf")
    separated = False
    for ax, ay in axes:
        pa0 = ca[0][0] * ax + ca[0][1] * ay
        pa1 = ca[1][0] * ax + ca[1][1] * ay
        pa2 = ca[2][0] * ax + ca[2][1] * ay
        pa3 = ca[3][0] * ax + ca[3][1] * ay
        min_a = min(pa0, pa1, pa2, pa3)
        max_a = max(pa0, pa1, pa2, pa3)

        pb0 = cb[0][0] * ax + cb[0][1] * ay
        pb1 = cb[1][0] * ax + cb[1][1] * ay
        pb2 = cb[2][0] * ax + cb[2][1] * ay
        pb3 = cb[3][0] * ax + cb[3][1] * ay
        min_b = min(pb0, pb1, pb2, pb3)
        max_b = max(pb0, pb1, pb2, pb3)

        # Positive gap if disjoint along this axis, negative overlap if intersecting.
        g1 = min_b - max_a
        g2 = min_a - max_b
        gap = g1 if g1 > g2 else g2
        if gap > 0.0:
            separated = True
        if gap > max_separation:
            max_separation = gap

    if not separated:
        # Overlapping: max_separation <= 0 is the exact negated SAT penetration depth.
        return float(max_separation)

    # Disjoint convex polygons: exact Euclidean distance is minimum vertex-to-edge distance.
    min_dist = float("inf")
    for px, py in ca:
        for j in range(4):
            b0 = cb[j]
            b1 = cb[(j + 1) & 3]
            d = _point_to_segment_distance_xy(px, py, b0[0], b0[1], b1[0], b1[1])
            if d < min_dist:
                min_dist = d
    for px, py in cb:
        for j in range(4):
            a0 = ca[j]
            a1 = ca[(j + 1) & 3]
            d = _point_to_segment_distance_xy(px, py, a0[0], a0[1], a1[0], a1[1])
            if d < min_dist:
                min_dist = d
    return float(min_dist)


def obb_collides(box_a: OrientedBox2D, box_b: OrientedBox2D, *, clearance_tol: float = 0.0) -> bool:
    """Return True if ``obb_signed_distance(box_a, box_b) <= clearance_tol``."""
    return obb_signed_distance(box_a, box_b) <= clearance_tol


class PassengerCarGeometry:
    """World-frame footprint & covering-circle generator for a passenger car."""

    def __init__(self, params: PassengerCarParams, *, safety_margin_m: float = 0.0) -> None:
        if safety_margin_m < 0.0:
            raise ContractValidationError("safety_margin_m must be >= 0")
        self.params = params
        self.safety_margin_m = float(safety_margin_m)

    def footprint_box(
        self,
        x: float,
        y: float,
        heading: float,
        *,
        extra_margin_m: float = 0.0,
    ) -> OrientedBox2D:
        """Transform ego local rectangle from reference point ``(x, y, heading)`` to world OBB."""
        margin = self.safety_margin_m + float(extra_margin_m)
        if margin < 0.0:
            raise ContractValidationError("Total safety margin must be >= 0")
        offset = self.params.center_offset_from_reference_m
        cx = float(x) + offset * math.cos(float(heading))
        cy = float(y) + offset * math.sin(float(heading))
        return OrientedBox2D(
            center_x=cx,
            center_y=cy,
            heading=float(heading),
            length=self.params.length_m + 2.0 * margin,
            width=self.params.width_m + 2.0 * margin,
        )

    def footprint_corners(
        self,
        x: float,
        y: float,
        heading: float,
        *,
        extra_margin_m: float = 0.0,
    ) -> np.ndarray:
        return self.footprint_box(x, y, heading, extra_margin_m=extra_margin_m).corners()

    def covering_circles(
        self,
        x: float,
        y: float,
        heading: float,
        *,
        num_circles: int = 3,
        extra_margin_m: float = 0.0,
    ) -> list[Circle2D]:
        """Conservative multi-circle covering of the vehicle footprint."""
        if num_circles < 1:
            raise ContractValidationError("num_circles must be >= 1")
        box = self.footprint_box(x, y, heading, extra_margin_m=extra_margin_m)
        seg_len = box.length / num_circles
        radius = 0.5 * math.hypot(seg_len, box.width)
        c = math.cos(box.heading)
        s = math.sin(box.heading)
        circles: list[Circle2D] = []
        for i in range(num_circles):
            local_x = -0.5 * box.length + (i + 0.5) * seg_len
            circles.append(
                Circle2D(
                    x=box.center_x + local_x * c,
                    y=box.center_y + local_x * s,
                    radius=radius,
                )
            )
        return circles
