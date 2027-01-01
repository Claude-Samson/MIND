"""Unit tests for M1 Prediction Contracts, Mock Provider, and Adapters."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
    PredictionProvider,
    validate_prediction_batch,
)
from planners.interactive_car.prediction.adapters import (
    LegacyFixturePredictionProvider,
    from_local_semantic_map,
    load_m0_prediction_fixture,
)
from planners.interactive_car.types import (
    ActorObservation,
    ActorPredictedTrajectory,
    ConditionedActorHistory,
    ConfidenceSemantics,
    ContractValidationError,
    CovarianceSemantics,
    EgoObservation,
    HorizonStatus,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerResult,
    PlannerStatus,
    PredictionBatch,
    PredictionRequest,
)


def _make_ego(ts: float = 1.0, x: float = 0.0, y: float = 0.0, speed: float = 8.0) -> EgoObservation:
    return EgoObservation(
        timestamp=ts,
        x=x,
        y=y,
        heading=0.0,
        speed=speed,
        acceleration=0.0,
        steering_angle=0.0,
    )


def _make_actor(
    actor_id: str = "exo_1",
    ts: float = 1.0,
    x: float = 15.0,
    y: float = 3.5,
    vx: float = 7.0,
    vy: float = 0.0,
    is_valid: bool = True,
    is_occluded: bool = False,
) -> ActorObservation:
    return ActorObservation(
        actor_id=actor_id,
        actor_type="vehicle",
        timestamp=ts,
        x=x,
        y=y,
        heading=0.0,
        vx=vx,
        vy=vy,
        length=4.5,
        width=1.9,
        is_valid=is_valid,
        is_occluded=is_occluded,
    )


def _make_obs(
    actors: list[ActorObservation] | None = None,
    ts: float = 1.0,
    coord: str = "world",
) -> ObservationFrame:
    return ObservationFrame(
        timestamp=ts,
        coordinate_frame=coord,
        ego=_make_ego(ts=ts),
        actors=[] if actors is None else actors,
        route_polyline=np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]], dtype=np.float64),
        source_id="unit_test",
        target_speed_mps=10.0,
    )


def _make_request(
    obs: ObservationFrame | None = None,
    *,
    horizon_s: float = 4.0,
    sample_period_s: float = 0.2,
    branch_context_id: str | None = None,
    conditioned_history=None,
    request_id: str = "req_001",
) -> PredictionRequest:
    frame = obs or _make_obs([_make_actor()])
    return PredictionRequest(
        observation=frame,
        branch_context_id=branch_context_id,
        conditioned_history=conditioned_history,
        horizon_s=horizon_s,
        sample_period_s=sample_period_s,
        coordinate_frame=frame.coordinate_frame,
        request_id=request_id,
    )


class TestDependencyIsolation(unittest.TestCase):
    """Core interactive_car modules must never import legacy planners.mind, planners.ilqr, torch, or av2."""

    FORBIDDEN_PREFIXES = ("planners.mind", "planners.ilqr", "torch", "av2", "theano")
    # Explicitly designated boundary bridge adapters (isolated from core planning modules).
    ALLOWED_LEGACY_BRIDGE_FILES = {"agent_adapter.py", "legacy_mind_provider.py"}

    def test_no_forbidden_imports_in_interactive_car_package(self):
        pkg_root = ROOT / "planners" / "interactive_car"
        py_files = sorted(pkg_root.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for path in py_files:
            if path.name in self.ALLOWED_LEGACY_BRIDGE_FILES:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in self.FORBIDDEN_PREFIXES:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                msg=f"Forbidden import '{alias.name}' in {path}",
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for bad in self.FORBIDDEN_PREFIXES:
                        self.assertFalse(
                            node.module == bad or node.module.startswith(bad + "."),
                            msg=f"Forbidden from-import '{node.module}' in {path}",
                        )


class TestPredictionContractValidation(unittest.TestCase):
    """Phase 1 contract validation cases."""

    def test_zero_external_actors_and_single_actor(self):
        obs = _make_obs(actors=[])
        req = _make_request(obs)
        provider = DeterministicMockProvider(MockScenarioConfig(scenario_kind="straight"))
        self.assertIsInstance(provider, PredictionProvider)

        batch = validate_prediction_batch(provider.predict(req), req)
        self.assertFalse(batch.is_empty_prediction)
        self.assertEqual(len(batch.hypotheses), 2)
        self.assertAlmostEqual(batch.probability_sum, 1.0, places=6)
        for hyp in batch.hypotheses:
            self.assertEqual(set(hyp.actor_trajectories.keys()), {"AV"})

    def test_multi_actor_multi_joint_modes_deterministic(self):
        obs = _make_obs(
            actors=[
                _make_actor("exo_1", x=12.0, y=3.5),
                _make_actor("exo_2", x=30.0, y=0.0),
            ]
        )
        req = _make_request(obs)
        for kind in ("straight", "cut_in", "crossing", "merge_yield", "lead_braking"):
            provider = DeterministicMockProvider(MockScenarioConfig(scenario_kind=kind))
            b1 = validate_prediction_batch(provider.predict(req), req)
            b2 = validate_prediction_batch(provider.predict(req), req)
            self.assertGreaterEqual(len(b1.hypotheses), 2)
            self.assertAlmostEqual(b1.probability_sum, 1.0, places=6)
            for h1, h2 in zip(b1.hypotheses, b2.hypotheses):
                self.assertEqual(h1.mode_id, h2.mode_id)
                self.assertEqual(set(h1.actor_trajectories.keys()), {"AV", "exo_1", "exo_2"})
                for aid in h1.actor_trajectories:
                    np.testing.assert_array_equal(
                        h1.actor_trajectories[aid].positions,
                        h2.actor_trajectories[aid].positions,
                    )

    def test_missing_or_invalid_actor_is_not_fabricated_as_valid(self):
        invalid_actor = _make_actor(
            "occluded_car", x=math.nan, y=math.nan, vx=math.nan, vy=math.nan,
            is_valid=False, is_occluded=True,
        )
        obs = _make_obs(actors=[_make_actor("visible_car"), invalid_actor])
        self.assertEqual(len(obs.valid_actors), 1)
        self.assertEqual(obs.valid_actors[0].actor_id, "visible_car")

        req = _make_request(obs)
        provider = DeterministicMockProvider(MockScenarioConfig(scenario_kind="cut_in"))
        batch = validate_prediction_batch(provider.predict(req), req)
        for hyp in batch.hypotheses:
            self.assertIn("visible_car", hyp.actor_trajectories)
            self.assertNotIn("occluded_car", hyp.actor_trajectories)

    def test_non_monotonic_timestamps_rejected(self):
        with self.assertRaises(ContractValidationError):
            ActorPredictedTrajectory(
                actor_id="AV",
                timestamps=np.array([1.2, 1.4, 1.4, 1.6]),
                positions=np.zeros((4, 2)),
            )
        with self.assertRaises(ContractValidationError):
            ActorPredictedTrajectory(
                actor_id="AV",
                timestamps=np.array([1.2, 1.6, 1.4]),
                positions=np.zeros((3, 2)),
            )

    def test_nan_and_inf_rejected(self):
        with self.assertRaises(ContractValidationError):
            _make_ego(x=math.nan)
        with self.assertRaises(ContractValidationError):
            _make_actor(vx=math.inf, is_valid=True)
        with self.assertRaises(ContractValidationError):
            ActorPredictedTrajectory(
                actor_id="AV",
                timestamps=np.array([1.2, 1.4]),
                positions=np.array([[0.0, 0.0], [math.nan, 1.0]]),
            )
        with self.assertRaises(ContractValidationError):
            JointInteractionHypothesis(
                mode_id="m0",
                conditional_probability=math.nan,
                actor_trajectories={
                    "AV": ActorPredictedTrajectory(
                        actor_id="AV",
                        timestamps=np.array([1.2, 1.4]),
                        positions=np.zeros((2, 2)),
                    )
                },
            )

    def test_probability_sum_not_one_validation(self):
        traj = ActorPredictedTrajectory(
            actor_id="AV",
            timestamps=np.array([1.2, 1.4]),
            positions=np.zeros((2, 2)),
        )
        h1 = JointInteractionHypothesis("m1", 0.4, {"AV": traj})
        h2 = JointInteractionHypothesis("m2", 0.3, {"AV": traj})
        with self.assertRaises(ContractValidationError):
            PredictionBatch(
                request_id="r1",
                parent_context_id=None,
                hypotheses=[h1, h2],
                supports_conditioned_prediction=False,
                prediction_latency_ms=0.5,
                provider_name="test",
                provider_version="0.1",
                probability_normalized=True,
            )
        # Allowed when explicitly marked unnormalized with preserved raw sum.
        unnorm = PredictionBatch(
            request_id="r1",
            parent_context_id=None,
            hypotheses=[h1, h2],
            supports_conditioned_prediction=False,
            prediction_latency_ms=0.5,
            provider_name="test",
            provider_version="0.1",
            probability_normalized=False,
        )
        self.assertAlmostEqual(unnorm.raw_probability_sum, 0.7, places=6)

    def test_covariance_and_occupancy_semantics(self):
        # Covariance without declared semantics is rejected.
        with self.assertRaises(ContractValidationError):
            ActorPredictedTrajectory(
                actor_id="AV",
                timestamps=np.array([1.2, 1.4]),
                positions=np.zeros((2, 2)),
                covariance=np.broadcast_to(np.eye(2), (2, 2, 2)).copy(),
                covariance_semantics=CovarianceSemantics.NONE,
            )
        # Non-PSD covariance rejected.
        bad_cov = np.array([[[1.0, 0.0], [0.0, -0.5]], [[1.0, 0.0], [0.0, 1.0]]])
        with self.assertRaises(ContractValidationError):
            ActorPredictedTrajectory(
                actor_id="AV",
                timestamps=np.array([1.2, 1.4]),
                positions=np.zeros((2, 2)),
                covariance=bad_cov,
                covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
            )
        # Occupancy grid preserved without forcing pseudo-covariance.
        occ_traj = ActorPredictedTrajectory(
            actor_id="AV",
            timestamps=np.array([1.2, 1.4]),
            positions=np.zeros((2, 2)),
            covariance=None,
            occupancy={"kind": "grid_2d", "resolution_m": 0.5},
        )
        self.assertIsNone(occ_traj.covariance)
        self.assertIsNotNone(occ_traj.occupancy)

    def test_short_horizon_must_be_explicitly_marked(self):
        req = _make_request(horizon_s=4.0, sample_period_s=0.2)
        short_provider = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="straight", horizon_override_s=2.0)
        )
        batch = validate_prediction_batch(short_provider.predict(req), req)
        self.assertEqual(batch.horizon_status, HorizonStatus.SHORT_HORIZON)

        # Claiming COMPLETE when horizon is actually short must fail validation.
        mislabeled = PredictionBatch(
            request_id=batch.request_id,
            parent_context_id=batch.parent_context_id,
            hypotheses=batch.hypotheses,
            supports_conditioned_prediction=batch.supports_conditioned_prediction,
            prediction_latency_ms=batch.prediction_latency_ms,
            provider_name=batch.provider_name,
            provider_version=batch.provider_version,
            coordinate_frame=batch.coordinate_frame,
            horizon_status=HorizonStatus.COMPLETE,
        )
        with self.assertRaises(ContractValidationError):
            validate_prediction_batch(mislabeled, req)

    def test_conditioned_prediction_capability_enforcement(self):
        obs = _make_obs([_make_actor()])
        cond_hist = {
            "AV": ConditionedActorHistory(
                actor_id="AV",
                timestamps=np.array([1.0, 2.0]),
                positions=np.array([[0.0, 0.0], [10.0, 0.0]]),
                velocities=np.array([[8.0, 0.0], [10.0, 0.0]]),
                headings=np.array([0.0, 0.0]),
            )
        }
        cond_req = _make_request(
            obs,
            horizon_s=3.0,
            sample_period_s=0.2,
            branch_context_id="branch_0",
            conditioned_history=cond_hist,
            request_id="req_cond",
        )

        # One-shot provider rejects conditioned request cleanly.
        one_shot = DeterministicMockProvider(MockScenarioConfig(supports_conditioned=False))
        self.assertFalse(one_shot.supports_conditioned_prediction)
        with self.assertRaises(ContractValidationError):
            one_shot.predict(cond_req)

        # Conditioned provider advances rollout start to t=2.0, x=10.0.
        cond_provider = DeterministicMockProvider(MockScenarioConfig(supports_conditioned=True))
        batch = validate_prediction_batch(cond_provider.predict(cond_req), cond_req)
        self.assertEqual(batch.parent_context_id, "branch_0")
        ego_traj = batch.hypotheses[0].actor_trajectories["AV"]
        self.assertAlmostEqual(ego_traj.start_time, 2.2, places=6)
        self.assertGreater(ego_traj.positions[0, 0], 10.0)

    def test_empty_prediction_and_planner_result_status(self):
        req = _make_request()
        empty_provider = DeterministicMockProvider(MockScenarioConfig(scenario_kind="empty"))
        batch = validate_prediction_batch(empty_provider.predict(req), req)
        self.assertTrue(batch.is_empty_prediction)
        self.assertEqual(batch.horizon_status, HorizonStatus.EMPTY)
        self.assertEqual(batch.hypotheses, [])

        with self.assertRaises(ContractValidationError):
            PredictionBatch(
                request_id="r",
                parent_context_id=None,
                hypotheses=[],
                supports_conditioned_prediction=False,
                prediction_latency_ms=0.1,
                provider_name="p",
                provider_version="0.1",
                is_empty_prediction=False,
            )

        with self.assertRaises(ContractValidationError):
            PlannerResult(
                status=PlannerStatus.SUCCESS,
                selected_trajectory=None,
                scenario_tree=None,
                optimization_report=None,
                safety_report=None,
                planning_latency_ms=1.0,
            )

        failed = PlannerResult(
            status=PlannerStatus.NO_PREDICTION,
            selected_trajectory=None,
            scenario_tree=None,
            optimization_report=None,
            safety_report=None,
            planning_latency_ms=1.0,
        )
        self.assertEqual(failed.fallback_reason, "NO_PREDICTION")


class TestAdaptersAndM0Fixtures(unittest.TestCase):
    """Tests for duck-typed Argo2 observation adapter and M0 frozen fixture adapter."""

    def test_argo2_observation_adapter_handles_valid_and_missing_actors(self):
        ego = types.SimpleNamespace(
            id="AV",
            state=np.array([10.0, 2.0, 5.0, 0.1]),
            timestep=4.0,
            bbox=types.SimpleNamespace(len=4.5, wid=1.9),
        )
        exo_valid = types.SimpleNamespace(
            id="101",
            type=types.SimpleNamespace(value="vehicle"),
            state=np.array([25.0, 2.0, 6.0, 0.0]),
            timestep=4.0,
            bbox=types.SimpleNamespace(len=4.8, wid=2.0),
            is_valid=True,
        )
        lcl_smp = types.SimpleNamespace(
            ego_agent=ego,
            exo_agents=[exo_valid],
            target_lane=np.array([[10.0, 2.0], [30.0, 2.0]]),
            target_velocity=8.0,
            map_data={"lanes": []},
        )
        frame = from_local_semantic_map(
            lcl_smp,
            ego_ctrl=[0.5, -0.02],
            known_missing_actor_ids=["202"],
        )
        self.assertEqual(frame.ego.actor_id, "AV")
        self.assertEqual(len(frame.actors), 2)
        self.assertEqual(len(frame.valid_actors), 1)
        missing = [a for a in frame.actors if a.actor_id == "202"][0]
        self.assertFalse(missing.is_valid)
        self.assertTrue(missing.is_occluded)

    def test_argo2_bbox_l_w_and_class_dimension_resolution(self):
        from types import SimpleNamespace
        from planners.interactive_car.prediction.adapters.argo2_observation import (
            resolve_actor_dimensions,
        )

        # Verify common/bbox.py `.l`/`.w` attributes are extracted accurately (pedestrian vs bus).
        ped_bbox = SimpleNamespace(l=0.5, w=0.75, h=1.8)
        bus_bbox = SimpleNamespace(l=7.0, w=2.1, h=2.25)
        self.assertEqual(resolve_actor_dimensions("pedestrian", ped_bbox), (0.5, 0.75))
        self.assertEqual(resolve_actor_dimensions("bus", bus_bbox), (7.0, 2.1))
        # Verify fallback by AV2 class when bbox is None.
        self.assertEqual(resolve_actor_dimensions("ObjectType.PEDESTRIAN", None), (0.5, 0.75))
        self.assertEqual(resolve_actor_dimensions("ObjectType.CYCLIST", None), (1.5, 0.75))
        self.assertEqual(resolve_actor_dimensions("ObjectType.VEHICLE", None), (4.5, 2.0))
        self.assertEqual(resolve_actor_dimensions("ObjectType.STATIC", None), (1.0, 1.0))

        lcl_smp = SimpleNamespace(
            ego_agent=SimpleNamespace(
                id="AV", timestep=4.0, state=[0.0, 0.0, 2.0, 0.0], bbox=SimpleNamespace(l=4.5, w=2.0)
            ),
            exo_agents=[
                SimpleNamespace(
                    id="p1", type="ObjectType.PEDESTRIAN", timestep=4.0,
                    state=[3.0, 1.5, 1.0, 0.0], bbox=ped_bbox,
                ),
                SimpleNamespace(
                    id="c1", type="ObjectType.CYCLIST", timestep=4.0,
                    state=[6.0, -1.5, 3.0, 0.0], bbox=None,
                ),
            ],
            target_lane=np.array([[0.0, 0.0], [20.0, 0.0]]),
            target_velocity=6.0,
            map_data=None,
        )
        frame = from_local_semantic_map(lcl_smp)
        self.assertEqual((frame.ego.length, frame.ego.width), (4.5, 2.0))
        by_id = {a.actor_id: a for a in frame.actors}
        ped = by_id["p1"]
        cyc = by_id["c1"]
        self.assertEqual((ped.length, ped.width), (0.5, 0.75))
        self.assertEqual((cyc.length, cyc.width), (1.5, 0.75))

    def test_all_m0_frozen_prediction_fixtures_load_and_match_legacy_world_coords(self):
        fixtures_dir = ROOT / "baselines" / "legacy_mind" / "fixtures"
        pred_files = sorted(fixtures_dir.glob("*_prediction.npz"))
        self.assertEqual(len(pred_files), 8, "Expected 8 frozen M0 prediction fixtures")

        for pred_npz in pred_files:
            obs, req, batch = load_m0_prediction_fixture(pred_npz)
            validated = validate_prediction_batch(batch, req)
            self.assertFalse(validated.is_empty_prediction)
            self.assertAlmostEqual(validated.probability_sum, 1.0, places=4)
            self.assertEqual(len(validated.hypotheses), 6)

            provider = LegacyFixturePredictionProvider(pred_npz)
            self.assertFalse(provider.supports_conditioned_prediction)
            replayed = validate_prediction_batch(provider.predict(req), req)
            self.assertEqual(len(replayed.hypotheses), 6)

        # Cross-check exact world-frame coordinate transform against legacy M0 scenario tree.
        pred_npz = fixtures_dir / "demo_1_frame_000_prediction.npz"
        scen_npz = fixtures_dir / "demo_1_frame_000_scenario_tree.npz"
        scen_json = fixtures_dir / "demo_1_frame_000_scenario_tree.json"

        _, _, batch = load_m0_prediction_fixture(pred_npz)
        with open(scen_json, "r", encoding="utf-8") as f:
            scen_meta = json.load(f)
        with np.load(scen_npz, allow_pickle=False) as sz:
            # First tree's root key is "0_0_<mode_idx>", e.g. "0_0_4" -> legacy mode 4.
            root_entry = scen_meta["trees"][0]["node_entries"][0]
            legacy_mode_idx = int(root_entry["key"].split("_")[-1])
            legacy_trajs = sz[root_entry["arrays"]["trajs"]]  # [N, duration, 2]
            duration = legacy_trajs.shape[1]

            matching = [
                h for h in batch.hypotheses
                if h.mode_id == f"legacy_mode_{legacy_mode_idx}"
            ]
            self.assertEqual(len(matching), 1)
            ego_pos = matching[0].actor_trajectories["AV"].positions[:duration]
            np.testing.assert_allclose(ego_pos, legacy_trajs[0], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
