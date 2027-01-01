"""Configurable passenger-car physical and kinematic parameters (SI units)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from planners.interactive_car.types import ContractValidationError


@dataclass(frozen=True)
class PassengerCarParams:
    """Passenger-car physical dimensions and kinematic limits.

    All parameters come from explicit configuration (never hardcoded legacy
    ``wheelbase=2.5``). State reference point is explicitly declared as either
    ``rear_axle`` or ``center``.
    """

    model: str = "extended_kinematic_bicycle"
    reference_point: str = "rear_axle"  # "rear_axle" | "center"
    wheelbase_m: float = 2.7
    length_m: float = 4.7
    width_m: float = 1.9
    front_overhang_m: float = 0.9
    rear_overhang_m: float = 1.1
    max_speed_mps: float = 15.0
    max_acceleration_mps2: float = 2.5
    max_deceleration_mps2: float = 5.0
    max_jerk_mps3: float = 4.0
    max_steering_rad: float = 0.55
    max_steering_rate_radps: float = 0.5
    max_lateral_acceleration_mps2: float = 3.0

    def __post_init__(self) -> None:
        if self.model != "extended_kinematic_bicycle":
            raise ContractValidationError(f"Unsupported passenger-car model '{self.model}'")
        if self.reference_point not in ("rear_axle", "center"):
            raise ContractValidationError(
                f"reference_point must be 'rear_axle' or 'center', got '{self.reference_point}'"
            )
        positive_fields = (
            ("wheelbase_m", self.wheelbase_m),
            ("length_m", self.length_m),
            ("width_m", self.width_m),
            ("front_overhang_m", self.front_overhang_m),
            ("rear_overhang_m", self.rear_overhang_m),
            ("max_speed_mps", self.max_speed_mps),
            ("max_acceleration_mps2", self.max_acceleration_mps2),
            ("max_deceleration_mps2", self.max_deceleration_mps2),
            ("max_jerk_mps3", self.max_jerk_mps3),
            ("max_steering_rad", self.max_steering_rad),
            ("max_steering_rate_radps", self.max_steering_rate_radps),
            ("max_lateral_acceleration_mps2", self.max_lateral_acceleration_mps2),
        )
        for name, val in positive_fields:
            if not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ContractValidationError(f"{name} must be finite and > 0, got {val}")
        if self.max_steering_rad >= 0.5 * math.pi - 0.05:
            raise ContractValidationError(
                f"max_steering_rad must be strictly < pi/2, got {self.max_steering_rad}"
            )
        geom_sum = self.rear_overhang_m + self.wheelbase_m + self.front_overhang_m
        if abs(geom_sum - self.length_m) > 1e-3:
            raise ContractValidationError(
                f"rear_overhang ({self.rear_overhang_m}) + wheelbase ({self.wheelbase_m}) + "
                f"front_overhang ({self.front_overhang_m}) = {geom_sum:.4f} != length_m ({self.length_m})"
            )

    @property
    def min_acceleration_mps2(self) -> float:
        return -float(self.max_deceleration_mps2)

    @property
    def max_curvature_inv_m(self) -> float:
        return math.tan(self.max_steering_rad) / self.wheelbase_m

    @property
    def center_offset_from_reference_m(self) -> float:
        """Longitudinal offset from reference point to geometric center (+x forward)."""
        if self.reference_point == "center":
            return 0.0
        # Rear bumper is at -rear_overhang, front bumper is at +(wheelbase + front_overhang).
        return 0.5 * (self.wheelbase_m + self.front_overhang_m - self.rear_overhang_m)

    @classmethod
    def from_json(cls, path: str | Path) -> "PassengerCarParams":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
