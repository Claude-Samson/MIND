"""Independent safety verification and risk metrics (decoupled from optimizer penalties)."""

from planners.interactive_car.safety.risk_metrics import (
    DynamicSafetyDistanceConfig,
    compute_dynamic_safety_distance,
    compute_ttc_2d,
)
from planners.interactive_car.safety.verifier import (
    DrivableCorridor,
    EgoTrajectory,
    SafetyReport,
    SafetyVerifier,
    ScenarioSafetyResult,
    StaticObstacle,
    VerifierConfig,
)

__all__ = [
    "DrivableCorridor",
    "DynamicSafetyDistanceConfig",
    "EgoTrajectory",
    "SafetyReport",
    "SafetyVerifier",
    "ScenarioSafetyResult",
    "StaticObstacle",
    "VerifierConfig",
    "compute_dynamic_safety_distance",
    "compute_ttc_2d",
]
