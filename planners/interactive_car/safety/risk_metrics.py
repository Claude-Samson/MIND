"""Risk metrics: longitudinal dynamic safety distance (§9.3) and 2D TTC."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from planners.interactive_car.types import ContractValidationError


@dataclass(frozen=True)
class DynamicSafetyDistanceConfig:
    """Configurable braking parameters for longitudinal dynamic safety distance."""

    d0_m: float = 2.0
    reaction_time_s: float = 0.5
    ego_brake_mps2: float = 4.0
    lead_brake_mps2: float = 5.0
    uncertainty_sigma_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.d0_m < 0.0 or self.reaction_time_s < 0.0:
            raise ContractValidationError("d0_m and reaction_time_s must be >= 0")
        if self.ego_brake_mps2 <= 0.0 or self.lead_brake_mps2 <= 0.0:
            raise ContractValidationError("ego_brake_mps2 and lead_brake_mps2 must be > 0")
        if self.uncertainty_sigma_scale < 0.0:
            raise ContractValidationError("uncertainty_sigma_scale must be >= 0")


def compute_dynamic_safety_distance(
    v_ego: float,
    v_lead: float,
    *,
    uncertainty_sigma_m: float = 0.0,
    config: DynamicSafetyDistanceConfig | None = None,
) -> float:
    """Compute longitudinal dynamic safety distance (design doc §9.3).

    ``d_safe = d0 + max(0, v_e * tau + v_e^2 / (2 b_e) - v_l^2 / (2 b_l)) + m_unc``
    """
    cfg = config or DynamicSafetyDistanceConfig()
    ve = max(0.0, float(v_ego))
    vl = max(0.0, float(v_lead))
    braking_diff = (
        ve * cfg.reaction_time_s
        + (ve * ve) / (2.0 * cfg.ego_brake_mps2)
        - (vl * vl) / (2.0 * cfg.lead_brake_mps2)
    )
    m_unc = cfg.uncertainty_sigma_scale * max(0.0, float(uncertainty_sigma_m))
    return float(cfg.d0_m + max(0.0, braking_diff) + m_unc)


def compute_ttc_2d(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    exo_pos: np.ndarray,
    exo_vel: np.ndarray,
    *,
    combined_radius_m: float,
    max_ttc_s: float = 10.0,
) -> float | None:
    """Constant-velocity 2D Time-To-Collision (first root of ``||dp + dv*t|| == R``).

    Returns:
    - ``0.0`` if already within ``combined_radius_m``;
    - positive TTC in ``(0, max_ttc_s]`` if closing toward collision within horizon;
    - ``None`` if diverging or closest approach exceeds ``combined_radius_m``.
    """
    dp = np.asarray(exo_pos, dtype=np.float64).reshape(2) - np.asarray(ego_pos, dtype=np.float64).reshape(2)
    dv = np.asarray(exo_vel, dtype=np.float64).reshape(2) - np.asarray(ego_vel, dtype=np.float64).reshape(2)
    R = max(0.0, float(combined_radius_m))

    c = float(np.dot(dp, dp) - R * R)
    if c <= 0.0:
        return 0.0

    a = float(np.dot(dv, dv))
    b = 2.0 * float(np.dot(dp, dv))
    if a <= 1e-12 or b >= 0.0:
        # Zero relative speed or separating.
        return None

    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None

    t_hit = (-b - math.sqrt(disc)) / (2.0 * a)
    if 0.0 <= t_hit <= max_ttc_s:
        return float(t_hit)
    return None
