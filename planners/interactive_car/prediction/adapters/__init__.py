"""Boundary adapters converting external observations and M0 fixtures into core contracts."""

from planners.interactive_car.prediction.adapters.argo2_observation import (
    from_local_semantic_map,
)
from planners.interactive_car.prediction.adapters.legacy_fixture_adapter import (
    LegacyFixturePredictionProvider,
    load_m0_prediction_fixture,
)

__all__ = [
    "LegacyFixturePredictionProvider",
    "from_local_semantic_map",
    "load_m0_prediction_fixture",
]
