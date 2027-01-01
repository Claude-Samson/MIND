"""Configurable branch-time policies for AIME.

Extracts legacy MIND's hardcoded covariance-growth ratio (9) and even-step check
into an explicit, configurable ``BranchPolicy`` protocol with structured
``BranchDecision`` diagnostics (fixing LEG-05) and clean extensibility for M3's
interaction-aware / strategy-sensitive branching policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

import numpy as np

from planners.interactive_car.aime.topology import TopologyAnalysis
from planners.interactive_car.types import (
    ContractValidationError,
    JointInteractionHypothesis,
)


@dataclass(frozen=True)
class BranchPolicyConfig:
    """Configuration for covariance-growth based branch-time selection."""

    covariance_growth_ratio: float = 9.0
    check_step_stride: int = 2
    root_compare_index_offset: int = 1
    min_branch_step: int = 1
    min_sigma_floor: float = 1e-5
    base_sigma_offset: float = 1e-5
    horizon_steps: int | None = None
    covariance_metric: str = "principal_sigma"  # "principal_sigma" | "max_axis_sigma"

    def __post_init__(self) -> None:
        if not math.isfinite(self.covariance_growth_ratio) or self.covariance_growth_ratio <= 1.0:
            raise ContractValidationError(
                f"covariance_growth_ratio must be > 1.0, got {self.covariance_growth_ratio}"
            )
        if self.check_step_stride < 1:
            raise ContractValidationError("check_step_stride must be >= 1")
        if self.root_compare_index_offset < 0:
            raise ContractValidationError("root_compare_index_offset must be >= 0")
        if self.min_branch_step < 1:
            raise ContractValidationError("min_branch_step must be >= 1")
        if self.min_sigma_floor <= 0.0:
            raise ContractValidationError("min_sigma_floor must be > 0")
        if self.covariance_metric not in ("principal_sigma", "max_axis_sigma"):
            raise ContractValidationError(
                f"Unknown covariance_metric '{self.covariance_metric}'"
            )


@dataclass(frozen=True)
class BranchDecision:
    """Structured explainable output of a branch-time policy evaluation."""

    should_branch: bool
    branch_step_index: int  # Segment length in prediction steps (1..effective_len)
    branch_time_s: float | None
    trigger_reasons: list[str]
    affected_actor_ids: list[str]
    topology_signatures: list[str]
    safety_critical: bool


@runtime_checkable
class BranchPolicy(Protocol):
    """Protocol for AIME branch-time decision policies."""

    def decide(
        self,
        hypothesis: JointInteractionHypothesis,
        *,
        depth: int,
        remaining_steps: int,
        topology: TopologyAnalysis | None = None,
        safety_critical: bool = False,
        cumulative_sigma_offsets: dict[str, float] | None = None,
    ) -> BranchDecision:
        """Decide whether and when ``hypothesis`` should branch."""
        ...


def _extract_actor_sigma(traj, metric: str) -> np.ndarray | None:
    if traj.covariance is None:
        return None
    if metric == "max_axis_sigma":
        # Matches legacy MIND's get_max_covariance(sigma_x, sigma_y) on axis-aligned variances.
        diag_x = np.sqrt(np.maximum(traj.covariance[:, 0, 0], 0.0))
        diag_y = np.sqrt(np.maximum(traj.covariance[:, 1, 1], 0.0))
        return np.maximum(diag_x, diag_y)
    return traj.max_sigma()


class CovarianceGrowthBranchPolicy:
    """Configurable covariance-growth branching policy extracted from legacy MIND.

    Reproduces legacy ``ScenarioTreeGenerator.get_branch_time()`` when configured
    with ``covariance_growth_ratio=9.0``, ``check_step_stride=2``,
    ``root_compare_index_offset=1``, ``base_sigma_offset=1e-5``, while making
    every parameter explicit and recording which actors triggered branching.
    """

    def __init__(self, config: BranchPolicyConfig | None = None) -> None:
        self.config = config or BranchPolicyConfig()

    def decide(
        self,
        hypothesis: JointInteractionHypothesis,
        *,
        depth: int,
        remaining_steps: int,
        topology: TopologyAnalysis | None = None,
        safety_critical: bool = False,
        cumulative_sigma_offsets: dict[str, float] | None = None,
    ) -> BranchDecision:
        cfg = self.config
        effective_len = min(hypothesis.num_steps, max(1, int(remaining_steps)))
        if cfg.horizon_steps is not None:
            effective_len = min(effective_len, cfg.horizon_steps)

        topo_sigs = [topology.signature] if topology is not None else []
        if effective_len <= cfg.min_branch_step:
            return BranchDecision(
                should_branch=False,
                branch_step_index=effective_len,
                branch_time_s=None,
                trigger_reasons=["remaining_horizon_too_short"],
                affected_actor_ids=[],
                topology_signatures=topo_sigs,
                safety_critical=safety_critical,
            )

        # In legacy MIND:
        # - For depth == 1 (first prediction from root, cur_t == 0): compare_t = obs_len + 1
        #   (index 1 in the 0-indexed prediction array).
        # - For deeper nodes (cur_t > 0): compare_t = obs_len + cur_t (index 0 of new prediction).
        compare_idx = cfg.root_compare_index_offset if depth <= 1 else 0
        compare_idx = min(compare_idx, effective_len - 1)

        actor_sigmas: dict[str, np.ndarray] = {}
        for aid, traj in hypothesis.actor_trajectories.items():
            sig = _extract_actor_sigma(traj, cfg.covariance_metric)
            if sig is None:
                continue
            offset = (
                float(cumulative_sigma_offsets.get(aid, cfg.base_sigma_offset))
                if cumulative_sigma_offsets is not None
                else cfg.base_sigma_offset
            )
            actor_sigmas[aid] = sig[:effective_len] + offset

        if not actor_sigmas:
            return BranchDecision(
                should_branch=False,
                branch_step_index=effective_len,
                branch_time_s=None,
                trigger_reasons=["no_covariance_available"],
                affected_actor_ids=[],
                topology_signatures=topo_sigs,
                safety_critical=safety_critical,
            )

        # Scan candidate branch indices t in [max(min_branch_step, compare_idx + 1), effective_len - 1].
        # Note: step index t means segment contains prediction steps [0 .. t-1] (length t),
        # matching legacy MIND's `data["END_T"] = t` -> `duration = END_T - CUR_T = t`.
        start_step = max(cfg.min_branch_step, compare_idx + 1)
        for step_idx in range(start_step, effective_len):
            if cfg.check_step_stride > 1 and (step_idx % cfg.check_step_stride) != 0:
                continue
            triggered_actors: list[str] = []
            max_ratio = 0.0
            for aid, sig in actor_sigmas.items():
                denom = max(float(sig[compare_idx]), cfg.min_sigma_floor)
                ratio = float(sig[step_idx]) / denom
                if ratio > cfg.covariance_growth_ratio:
                    triggered_actors.append(aid)
                    max_ratio = max(max_ratio, ratio)
            if triggered_actors:
                branch_time_s = float(hypothesis.timestamps[step_idx - 1])
                return BranchDecision(
                    should_branch=True,
                    branch_step_index=step_idx,
                    branch_time_s=branch_time_s,
                    trigger_reasons=[
                        f"covariance_growth_ratio:{max_ratio:.2f}>{cfg.covariance_growth_ratio:.2f}"
                    ],
                    affected_actor_ids=sorted(triggered_actors),
                    topology_signatures=topo_sigs,
                    safety_critical=safety_critical,
                )

        return BranchDecision(
            should_branch=False,
            branch_step_index=effective_len,
            branch_time_s=None,
            trigger_reasons=["horizon_reached_without_branch_trigger"],
            affected_actor_ids=[],
            topology_signatures=topo_sigs,
            safety_critical=safety_critical,
        )
