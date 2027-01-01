"""Passenger-car dynamics, parameters, constraints, and footprint geometry."""

from planners.interactive_car.vehicle.bicycle_model import (
    ACTION_DIM,
    STATE_DIM,
    ExtendedKinematicBicycle,
    wrap_angle,
)
from planners.interactive_car.vehicle.constraints import (
    ConstraintViolationReport,
    check_state_control_constraints,
)
from planners.interactive_car.vehicle.geometry import (
    Circle2D,
    OrientedBox2D,
    PassengerCarGeometry,
    obb_collides,
    obb_signed_distance,
    point_in_convex_polygon,
)
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams

__all__ = [
    "ACTION_DIM",
    "Circle2D",
    "ConstraintViolationReport",
    "ExtendedKinematicBicycle",
    "OrientedBox2D",
    "PassengerCarGeometry",
    "PassengerCarParams",
    "STATE_DIM",
    "check_state_control_constraints",
    "obb_collides",
    "obb_signed_distance",
    "point_in_convex_polygon",
    "wrap_angle",
]
