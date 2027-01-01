"""Thin agent adapter plugging InteractiveCarPlanner into the existing Simulator & loader.py.

Subclasses ``agent.MINDAgent`` so existing ``Simulator`` / ``run_sim.py`` /
``ArgoAgentLoader`` execute ``InteractiveCarPlanner`` directly without modifying
``simulator.py``, ``loader.py``, ``agent.py``, ``planners/mind/``, or ``planners/ilqr/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agent import MINDAgent
from planners.interactive_car.planner import (
    CycleOutput,
    InteractiveCarPlanner,
    InteractiveCarPlannerConfig,
)
from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
)
from planners.interactive_car.prediction.adapters.argo2_observation import (
    from_local_semantic_map,
)
from planners.interactive_car.prediction.adapters.legacy_mind_provider import (
    LegacyMINDPredictionProvider,
)


class InteractiveCarAgent(MINDAgent):
    """Existing-simulator agent running InteractiveCarPlanner (AIME + Tree-MINCO + L-BFGS + SafetyVerifier)."""

    def __init__(self) -> None:
        super().__init__()
        self._planner_cfg_raw: dict[str, Any] = {}
        self._planner_config: InteractiveCarPlannerConfig | None = None
        self._provider: Any = None
        self.cycle_history: list[CycleOutput] = []

    def init_planner(self, cfg_dir: str) -> None:
        cfg_path = Path(cfg_dir)
        with open(cfg_path, "r", encoding="utf-8") as f:
            self._planner_cfg_raw = json.load(f)

        self._planner_config = InteractiveCarPlannerConfig.from_json(cfg_path)

        # Match simulator vehicle wheelbase to configured passenger-car parameter when requested.
        if self._planner_cfg_raw.get("sync_sim_wheelbase", False):
            self.veh_param.wb = self._planner_config.vehicle.wheelbase_m

        pred_mode = self._planner_cfg_raw.get("prediction_provider", "legacy_mind")
        if pred_mode == "mock":
            self._provider = DeterministicMockProvider(
                MockScenarioConfig(
                    scenario_kind=str(self._planner_cfg_raw.get("mock_scenario_kind", "straight")),
                    supports_conditioned=bool(self._planner_cfg_raw.get("mock_supports_conditioned", False)),
                )
            )
        else:
            legacy_cfg = str(
                self._planner_cfg_raw.get("legacy_predictor_config", "planners/mind/configs/demo_1.json")
            )
            self._provider = LegacyMINDPredictionProvider(legacy_cfg)

        self.planner = InteractiveCarPlanner(self._planner_config, self._provider)
        self.cycle_history = []

    def update_target_lane(self, smp: Any, semantic_lane_id: Any) -> None:
        self.gt_tgt_lane, _ = self.get_target_lane(smp, True, semantic_lane_id)

    def update_observation(self, agents: Any) -> None:
        self.lcl_smp.update_observation(agents)
        if isinstance(self._provider, LegacyMINDPredictionProvider):
            self._provider.update_simulator_observation(self.lcl_smp)

    def plan(self) -> tuple[bool, list[list[Any]]]:
        obs = from_local_semantic_map(
            self.lcl_smp,
            ego_ctrl=self.ctrl,
            coordinate_frame="world",
            source_id="argo2_simulator",
        )
        cycle = self.planner.plan_cycle(obs)
        self.cycle_history.append(cycle)
        self.ctrl = cycle.control.as_array()
        # Return (True, [[], []]) so Simulator.run_sim() continues smoothly (fallback is logged explicitly).
        return True, [[], []]
