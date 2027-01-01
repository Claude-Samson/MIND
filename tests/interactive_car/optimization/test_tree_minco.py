"""M5 Tree-MINCO tests: shared-prefix continuity, probability/CVaR gradients, multi-level trees,
non-anticipativity, residual mass risk, warm-start mapping, and per-scenario SafetyVerifier."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planners.interactive_car.aime import AIMEConfig, AIMEExplorer
from planners.interactive_car.optimization import (
    ObjectiveWeights,
    check_directional_derivative,
    check_gradient_central_fd,
)
from planners.interactive_car.prediction import (
    DeterministicMockProvider,
    MockScenarioConfig,
)
from planners.interactive_car.safety import (
    DrivableCorridor,
    StaticObstacle,
)
from planners.interactive_car.scenario import (
    ChildExpansionSpec,
    ScenarioTree,
    TerminalReason,
)
from planners.interactive_car.trajectory.minco import PathTimeBoundary
from planners.interactive_car.trajectory.tree_minco import TreeEdgeSpec, TreeMINCO
from planners.interactive_car.trajectory.tree_problem import (
    TreeMINCOPlanner,
    TreeMINCOPlannerConfig,
    TreeRiskConfig,
    TreeTrajectoryObjective,
    build_tree_minco_from_scenario_tree,
)
from planners.interactive_car.types import (
    ActorObservation,
    ActorPredictedTrajectory,
    CovarianceSemantics,
    EgoObservation,
    JointInteractionHypothesis,
    ObservationFrame,
    PlannerStatus,
)
from planners.interactive_car.vehicle import OrientedBox2D, PassengerCarParams


def _make_obs(
    *,
    speed: float = 8.0,
    target_speed: float = 8.0,
    actors: list[ActorObservation] | None = None,
) -> ObservationFrame:
    route = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    return ObservationFrame(
        timestamp=0.0,
        coordinate_frame="world",
        ego=EgoObservation(
            timestamp=0.0,
            x=0.0,
            y=0.0,
            heading=0.0,
            speed=speed,
            acceleration=0.0,
            steering_angle=0.0,
        ),
        actors=actors or [],
        route_polyline=route,
        source_id="m5_tree_test",
        target_speed_mps=target_speed,
    )


def _hyp_lead_motion(
    mode_id: str,
    prob: float,
    t_start: float,
    t_end: float,
    *,
    lead_x0: float,
    lead_v0: float,
    lead_accel: float,
    lead_y: float = 0.0,
    ego_v: float = 8.0,
    ego_x0: float = 0.0,
) -> JointInteractionHypothesis:
    n = max(4, int(round((t_end - t_start) / 0.1)))
    ts = t_start + np.arange(1, n + 1, dtype=np.float64) * ((t_end - t_start) / n)
    rel = ts - t_start
    ego_p = np.stack([ego_x0 + ego_v * rel, np.zeros_like(rel)], axis=-1)
    v_l = np.maximum(lead_v0 + lead_accel * rel, 0.0)
    dt = np.diff(np.concatenate(([0.0], rel)))
    v_prev = np.concatenate(([lead_v0], v_l[:-1]))
    x_l = lead_x0 + np.cumsum(0.5 * (v_prev + v_l) * dt)
    exo_p = np.stack([x_l, np.full_like(x_l, lead_y)], axis=-1)
    exo_v = np.stack([v_l, np.zeros_like(v_l)], axis=-1)
    cov = np.broadcast_to(np.eye(2) * 0.04, (n, 2, 2)).copy()
    return JointInteractionHypothesis(
        mode_id=mode_id,
        conditional_probability=prob,
        actor_trajectories={
            "AV": ActorPredictedTrajectory("AV", ts, ego_p),
            "lead": ActorPredictedTrajectory(
                "lead",
                ts,
                exo_p,
                headings=np.zeros_like(ts),
                velocities=exo_v,
                covariance=cov,
                covariance_semantics=CovarianceSemantics.WORLD_XY_2X2,
                shape_length=4.6,
                shape_width=1.9,
            ),
        },
    )


def _build_two_branch_lead_tree(
    *,
    p_cruise: float = 0.85,
    p_brake: float = 0.15,
    pruned_mass: float = 0.0,
    t_branch: float = 1.2,
    horizon: float = 4.0,
) -> ScenarioTree:
    tree = ScenarioTree(root_id="root", root_timestamp=0.0)
    # Shared prefix [0, t_branch]: lead cruises from x=18m at 8 m/s -> reaches x=18 + 8*t_branch.
    h_pre = _hyp_lead_motion(
        "prefix", 1.0 - pruned_mass, 0.0, t_branch, lead_x0=18.0, lead_v0=8.0, lead_accel=0.0
    )
    (n_pre,) = tree.expand_node(
        "root",
        [
            ChildExpansionSpec(
                node_id="n_shared",
                hypothesis_id="prefix",
                conditional_probability=1.0 - pruned_mass,
                branch_time_s=t_branch,
                timestamp=t_branch,
                segment_start_s=0.0,
                segment_end_s=t_branch,
                topology_signature="shared_follow",
                hypothesis=h_pre,
            )
        ],
        pruned_mass=pruned_mass,
    )
    x_l_b = 18.0 + 8.0 * t_branch
    x_e_b = 8.0 * t_branch
    h_cruise = _hyp_lead_motion(
        "lead_cruise", p_cruise, t_branch, horizon, lead_x0=x_l_b, lead_v0=8.0, lead_accel=0.0, ego_x0=x_e_b
    )
    h_brake = _hyp_lead_motion(
        "lead_hard_brake", p_brake, t_branch, horizon, lead_x0=x_l_b, lead_v0=8.0, lead_accel=-3.0, ego_x0=x_e_b
    )
    c1, c2 = tree.expand_node(
        n_pre.node_id,
        [
            ChildExpansionSpec(
                node_id="s_cruise",
                hypothesis_id="lead_cruise",
                conditional_probability=p_cruise,
                branch_time_s=horizon,
                timestamp=horizon,
                segment_start_s=t_branch,
                segment_end_s=horizon,
                topology_signature="follow_cruise",
                hypothesis=h_cruise,
            ),
            ChildExpansionSpec(
                node_id="s_brake",
                hypothesis_id="lead_hard_brake",
                conditional_probability=p_brake,
                branch_time_s=horizon,
                timestamp=horizon,
                segment_start_s=t_branch,
                segment_end_s=horizon,
                topology_signature="follow_brake",
                safety_critical=True,
                hypothesis=h_brake,
            ),
        ],
    )
    tree.mark_terminal(c1.node_id, TerminalReason.HORIZON_REACHED)
    tree.mark_terminal(c2.node_id, TerminalReason.HORIZON_REACHED)
    return tree


class TestTreeMINCOContinuityAndGradients(unittest.TestCase):
    """Verify exact C^2 branch continuity, non-duplicate edge accounting, and CVaR/prob gradients."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )

    def test_multilevel_heterogeneous_branch_times_continuity_and_exact_adjoints(self):
        # Depth-2 tree with DIFFERENT branch times:
        #   root_pre [0, 1.0]
        #     ├── mid_left [1.0, 2.2] -> {leaf_ll [2.2, 4.0], leaf_lr [2.2, 4.0]}
        #     └── leaf_r   [1.0, 4.0]
        tree = ScenarioTree(root_id="root", root_timestamp=0.0)
        h_r = _hyp_lead_motion("pre", 1.0, 0.0, 1.0, lead_x0=20.0, lead_v0=8.0, lead_accel=0.0)
        (n_pre,) = tree.expand_node(
            "root",
            [
                ChildExpansionSpec(
                    "n_pre", "pre", 1.0, 1.0, 1.0, 0.0, 1.0, topology_signature="root_pre", hypothesis=h_r
                )
            ],
        )
        h_ml = _hyp_lead_motion("ml", 0.6, 1.0, 2.2, lead_x0=28.0, lead_v0=8.0, lead_accel=-1.0, ego_x0=8.0)
        h_r2 = _hyp_lead_motion("lr", 0.4, 1.0, 4.0, lead_x0=28.0, lead_v0=8.0, lead_accel=0.0, ego_x0=8.0)
        n_ml, n_r2 = tree.expand_node(
            "n_pre",
            [
                ChildExpansionSpec(
                    "n_ml", "ml", 0.6, 2.2, 2.2, 1.0, 2.2, topology_signature="mid_left", hypothesis=h_ml
                ),
                ChildExpansionSpec(
                    "n_r2", "lr", 0.4, 4.0, 4.0, 1.0, 4.0, topology_signature="right_leaf", hypothesis=h_r2
                ),
            ],
        )
        tree.mark_terminal(n_r2.node_id, TerminalReason.HORIZON_REACHED)

        h_ll = _hyp_lead_motion("ll", 0.5, 2.2, 4.0, lead_x0=36.0, lead_v0=6.8, lead_accel=-2.5, ego_x0=17.6)
        h_lr = _hyp_lead_motion("lr2", 0.5, 2.2, 4.0, lead_x0=36.0, lead_v0=6.8, lead_accel=0.0, ego_x0=17.6)
        n_ll, n_lr = tree.expand_node(
            "n_ml",
            [
                ChildExpansionSpec(
                    "n_ll", "ll", 0.5, 4.0, 4.0, 2.2, 4.0, topology_signature="ll_brake", safety_critical=True, hypothesis=h_ll
                ),
                ChildExpansionSpec(
                    "n_lr", "lr2", 0.5, 4.0, 4.0, 2.2, 4.0, topology_signature="lr_cruise", hypothesis=h_lr
                ),
            ],
        )
        tree.mark_terminal(n_ll.node_id, TerminalReason.HORIZON_REACHED)
        tree.mark_terminal(n_lr.node_id, TerminalReason.HORIZON_REACHED)

        obs = _make_obs(speed=8.0, target_speed=8.0)
        cfg = TreeMINCOPlannerConfig(
            horizon_s=4.0,
            num_path_pieces_per_edge=2,
            num_time_pieces_per_edge=2,
            samples_per_second=6.0,
            min_samples_per_edge=6,
            risk=TreeRiskConfig(cvar_alpha=0.75, lambda_risk=1.5, cvar_smooth_beta=6.0),
        )
        built = build_tree_minco_from_scenario_tree(obs, tree, self.params, 8.0, cfg)
        self.assertIsNotNone(built)
        tree_minco, bindings, res_mass = built
        self.assertEqual(len(bindings), 3)
        self.assertEqual(len(tree_minco.edge_order), 5)  # 1 root + 1 mid + 3 leaves
        self.assertAlmostEqual(res_mass, 0.0, places=6)

        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=3.0, half_width_right_m=3.0)
        static_obs = [StaticObstacle("s1", OrientedBox2D(15.0, 1.8, 0.0, 3.0, 1.5))]
        from planners.interactive_car.optimization import circles_from_static_obstacles

        obj = TreeTrajectoryObjective(
            tree_minco,
            bindings,
            self.params,
            route_polyline=obs.route_polyline,
            target_speed_mps=8.0,
            weights=ObjectiveWeights(),
            risk_config=cfg.risk,
            static_circles=circles_from_static_obstacles(static_obs),
            corridor=corridor,
            residual_probability_mass=0.10,  # also exercise residual risk gradient!
        )
        planner = TreeMINCOPlanner(self.params, cfg)
        Z = planner.build_initial_guess(tree_minco, obs, 8.0)
        # Perturb waypoints, internal curvature, and internal accel smoothly (scaled so f stays O(1e2..1e3)).
        rng = np.random.default_rng(7)
        Z = Z + rng.normal(0.0, 0.03, size=Z.shape) * obj.variable_scales()

        val, grad_Z, grad_p, bd, tree_eval = obj.evaluate_with_probabilities(Z)

        # 1) Exact C^2 continuity across EVERY branch point (both t=1.0 and t=2.2!).
        cont = TreeMINCOPlanner._measure_branch_continuity(tree_minco, tree_eval)
        for k, err in cont.items():
            self.assertLess(err, 1e-8, msg=f"Branch continuity jump {k}={err}")

        # 2) Shared prefix equality: all 3 scenarios have bit-for-bit identical prefix states!
        t_ll = tree_minco.assemble_scenario_trajectory(tree_eval, "edge_n_ll")
        t_lr = tree_minco.assemble_scenario_trajectory(tree_eval, "edge_n_lr")
        t_r2 = tree_minco.assemble_scenario_trajectory(tree_eval, "edge_n_r2")
        n_root_pts = tree_minco.layouts[tree_minco.root_edge_id].N
        np.testing.assert_array_equal(t_ll.states[:n_root_pts], t_lr.states[:n_root_pts])
        np.testing.assert_array_equal(t_ll.states[:n_root_pts], t_r2.states[:n_root_pts])

        # 3) Non-duplicate edge accounting: independent scenario sum == breakdown.expected_cost!
        indep_expected = sum(
            bd.scenario_probabilities[sid] * bd.scenario_total_costs[sid]
            for sid in bd.scenario_total_costs
        )
        np.testing.assert_allclose(bd.expected_cost, indep_expected, rtol=1e-12, atol=1e-9)
        self.assertAlmostEqual(bd.edge_probabilities[tree_minco.root_edge_id], 1.0, places=9)
        self.assertAlmostEqual(bd.edge_probabilities["edge_n_ml"], 0.6, places=9)

        # 4) Exact analytical gradient dJ/dZ (including multi-level branch adjoints + CVaR eta + residual!).
        rep_Z = check_gradient_central_fd(obj, Z, eps=1e-6, atol=2e-3, rtol=3e-4)
        self.assertTrue(
            rep_Z.passed,
            msg=f"Tree-MINCO dJ/dZ failed: max_abs={rep_Z.max_abs_error}, "
            f"max_rel={rep_Z.max_rel_error}, idx={rep_Z.worst_index}, "
            f"ana={rep_Z.analytical_grad[rep_Z.worst_index]}, num={rep_Z.numerical_grad[rep_Z.worst_index]}",
        )
        _, max_rel_dir = check_directional_derivative(obj, Z, num_directions=6, eps=1e-6)
        self.assertLess(max_rel_dir, 3e-4)

        # 5) §7.6 #7 & #8: Exact multi-scenario probability-weight gradient check!
        def _prob_fn(p_vec: np.ndarray):
            v, _, gp, _, _ = obj.evaluate_with_probabilities(Z, scenario_probs=p_vec)
            return v, gp

        rep_p = check_gradient_central_fd(_prob_fn, obj.default_probs, eps=1e-6, atol=1e-5, rtol=1e-5)
        self.assertTrue(
            rep_p.passed,
            msg=f"Probability weight gradient failed: max_abs={rep_p.max_abs_error}, max_rel={rep_p.max_rel_error}",
        )


class TestTreeMINCOContingencyPlanning(unittest.TestCase):
    """End-to-end contingency planning, CVaR sensitivity, residual mass, warm-start & verification."""

    def setUp(self) -> None:
        self.params = PassengerCarParams.from_json(
            ROOT / "configs" / "interactive_car" / "vehicle.json"
        )

    def test_low_prob_high_risk_contingency_shared_prefix_and_cvar_sensitivity(self):
        obs = _make_obs(speed=8.0, target_speed=8.0)
        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=2.4, half_width_right_m=2.4)
        # Unbalanced probabilities: 85% cruise, 15% sudden hard brake!
        tree = _build_two_branch_lead_tree(p_cruise=0.85, p_brake=0.15, t_branch=1.2, horizon=4.0)

        cfg_risk_neutral = TreeMINCOPlannerConfig(
            horizon_s=4.0,
            risk=TreeRiskConfig(cvar_alpha=0.8, lambda_risk=0.0, cvar_smooth_beta=8.0),
        )
        cfg_risk_averse = TreeMINCOPlannerConfig(
            horizon_s=4.0,
            risk=TreeRiskConfig(cvar_alpha=0.8, lambda_risk=2.0, cvar_smooth_beta=8.0),
        )
        rep_rn = TreeMINCOPlanner(self.params, cfg_risk_neutral).plan(obs, tree, corridor=corridor)
        rep_ra = TreeMINCOPlanner(self.params, cfg_risk_averse).plan(obs, tree, corridor=corridor)

        self.assertEqual(rep_ra.status, PlannerStatus.SUCCESS, msg=str(rep_ra.fallback_reason))
        self.assertIsNotNone(rep_ra.shared_prefix_trajectory)
        self.assertEqual(set(rep_ra.optimized_scenario_ids), {"s_cruise", "s_brake"})
        self.assertEqual(set(rep_ra.verified_scenario_ids), {"s_cruise", "s_brake"})

        # EVERY scenario (including the 15% tail branch!) passed independent SafetyVerifier!
        for sid, srep in rep_ra.scenario_safety_reports.items():
            self.assertTrue(srep.accepted, msg=f"Scenario {sid} rejected: {srep.failure_reasons}")

        # Shared prefix exact equality & branch continuity.
        for k, err in rep_ra.branch_continuity_max_errors.items():
            self.assertLess(err, 1e-6, msg=f"Branch continuity jump {k}={err}")

        traj_c = rep_ra.scenario_trajectories["s_cruise"]
        traj_b = rep_ra.scenario_trajectories["s_brake"]
        n_pre = rep_ra.shared_prefix_trajectory.states.shape[0]
        np.testing.assert_array_equal(traj_c.states[:n_pre], traj_b.states[:n_pre])
        # Conditioned suffixes genuinely diverge after branch point: cruise goes farther than brake!
        self.assertGreater(float(traj_c.states[-1, 0]), float(traj_b.states[-1, 0]) + 0.5)

        # Risk-averse CVaR keeps shared-prefix end speed <= risk-neutral or strictly lower brake risk!
        if rep_rn.status == PlannerStatus.SUCCESS:
            self.assertLessEqual(
                rep_ra.cost_breakdown.scenario_risk_losses["s_brake"],
                rep_rn.cost_breakdown.scenario_risk_losses["s_brake"] + 1e-2,
            )

        # Warm-start mapping from previous report works cleanly.
        rep_warm = TreeMINCOPlanner(self.params, cfg_risk_averse).plan(
            obs, tree, corridor=corridor, previous_report=rep_ra
        )
        self.assertEqual(rep_warm.status, PlannerStatus.SUCCESS, msg=str(rep_warm.fallback_reason))
        self.assertEqual(rep_warm.optimization_result.warm_start_source, "warm_start")

    def test_residual_probability_mass_induces_conservative_shared_prefix(self):
        obs = _make_obs(speed=8.0, target_speed=8.0)
        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=2.4, half_width_right_m=2.4)
        tree_full = _build_two_branch_lead_tree(p_cruise=0.8, p_brake=0.2, pruned_mass=0.0)
        tree_pruned = _build_two_branch_lead_tree(p_cruise=0.8, p_brake=0.2, pruned_mass=0.35)

        cfg = TreeMINCOPlannerConfig(
            horizon_s=4.0,
            risk=TreeRiskConfig(cvar_alpha=0.8, lambda_risk=1.0, residual_speed_risk_weight=0.8),
        )
        rep_full = TreeMINCOPlanner(self.params, cfg).plan(obs, tree_full, corridor=corridor)
        rep_pruned = TreeMINCOPlanner(self.params, cfg).plan(obs, tree_pruned, corridor=corridor)

        self.assertEqual(rep_full.status, PlannerStatus.SUCCESS, msg=str(rep_full.fallback_reason))
        self.assertEqual(rep_pruned.status, PlannerStatus.SUCCESS, msg=str(rep_pruned.fallback_reason))
        self.assertAlmostEqual(rep_pruned.cost_breakdown.residual_probability_mass, 0.35, places=6)
        self.assertGreater(rep_pruned.cost_breakdown.residual_risk, 0.0)
        # Higher residual unmodeled mass yields a slower/more cautious shared prefix.
        self.assertLess(
            float(rep_pruned.shared_prefix_trajectory.states[-1, 2]),
            float(rep_full.shared_prefix_trajectory.states[-1, 2]),
        )

    def test_end_to_end_aime_to_tree_minco_and_empty_or_unsafe_rejection(self):
        # 1) End-to-end Interaction-aware AIME -> ScenarioTree -> TreeMINCOPlanner!
        obs = _make_obs(
            speed=7.0,
            target_speed=7.0,
            actors=[
                ActorObservation(
                    actor_id="exo_1",
                    actor_type="vehicle",
                    timestamp=0.0,
                    x=20.0,
                    y=0.0,
                    heading=0.0,
                    vx=7.0,
                    vy=0.0,
                    length=4.6,
                    width=1.9,
                    is_valid=True,
                )
            ],
        )
        provider = DeterministicMockProvider(
            MockScenarioConfig(scenario_kind="lead_braking", supports_conditioned=False)
        )
        aime_rep = AIMEExplorer(
            AIMEConfig.interaction_aware(horizon_s=4.0, sample_period_s=0.1, max_depth=2),
            vehicle_params=self.params,
        ).explore(obs, provider)
        self.assertEqual(aime_rep.status, PlannerStatus.SUCCESS)

        corridor = DrivableCorridor(obs.route_polyline, half_width_left_m=2.5, half_width_right_m=2.5)
        planner = TreeMINCOPlanner(self.params, TreeMINCOPlannerConfig(horizon_s=4.0))
        plan_rep = planner.plan(obs, aime_rep.tree, corridor=corridor)
        self.assertEqual(plan_rep.status, PlannerStatus.SUCCESS, msg=str(plan_rep.fallback_reason))
        self.assertGreaterEqual(len(plan_rep.scenario_trajectories), 2)

        # 2) Empty ScenarioTree -> NO_FEASIBLE_SCENARIO cleanly.
        empty_tree = ScenarioTree(root_id="root", root_timestamp=0.0)
        empty_tree.mark_terminal("root", TerminalReason.EMPTY_PREDICTION)
        rep_empty = planner.plan(obs, empty_tree)
        self.assertEqual(rep_empty.status, PlannerStatus.NO_FEASIBLE_SCENARIO)
        self.assertIsNone(rep_empty.shared_prefix_trajectory)

        # 3) Unavoidable wall blocking corridor -> SAFETY_REJECTED (even if low-cost elsewhere).
        narrow = DrivableCorridor(obs.route_polyline, half_width_left_m=1.5, half_width_right_m=1.5)
        wall = [StaticObstacle("wall", OrientedBox2D(7.0, 0.0, 0.0, 2.0, 6.0))]
        rep_wall = planner.plan(obs, aime_rep.tree, static_obstacles=wall, corridor=narrow)
        self.assertEqual(rep_wall.status, PlannerStatus.SAFETY_REJECTED)
        self.assertIsNone(rep_wall.shared_prefix_trajectory)

    def test_alm_kinematic_polishing_gradient_matches_finite_difference(self):
        obs = _make_obs(speed=2.0, target_speed=8.0)
        tree = _build_two_branch_lead_tree()
        cfg = TreeMINCOPlannerConfig(horizon_s=4.0, samples_per_second=5.0)
        built = build_tree_minco_from_scenario_tree(obs, tree, self.params, 8.0, cfg)
        self.assertIsNotNone(built)
        tm, bindings, _ = built
        obj = TreeTrajectoryObjective(
            tm, bindings, self.params, route_polyline=obs.route_polyline, target_speed_mps=8.0
        )
        planner = TreeMINCOPlanner(self.params, cfg)
        z0 = planner.build_initial_guess(tm, obs, 8.0)
        # Perturb z0 to create active kinematic violations so ALM multipliers & penalty are non-zero.
        rng = np.random.default_rng(7)
        z_test = z0 + rng.normal(0.0, 0.35, size=z0.shape)
        _, _, _, _, t_ev = obj.evaluate_with_probabilities(z_test)
        obj.update_alm_multipliers(t_ev, initial_rho=400.0, rho_scale=2.0, max_rho=5000.0)
        self.assertGreater(obj.alm_rho, 0.0)

        _, g_ana = obj(z_test)
        eps = 1e-6
        g_num = np.zeros_like(z_test)
        for i in range(z_test.shape[0]):
            zp = z_test.copy()
            zm = z_test.copy()
            zp[i] += eps
            zm[i] -= eps
            g_num[i] = (obj(zp)[0] - obj(zm)[0]) / (2.0 * eps)
        rel_err = float(np.linalg.norm(g_ana - g_num) / max(1.0, np.linalg.norm(g_num)))
        self.assertLess(rel_err, 1e-4, msg=f"ALM gradient mismatch: rel_err={rel_err:.2e}")

    def test_cpp_accelerator_parity_with_python_objective(self):
        from planners.interactive_car.trajectory.tree_minco_cpp import (
            CppTreeObjectiveBridge,
            cpp_accelerator_available,
        )

        if not cpp_accelerator_available():
            self.skipTest("C++ libtree_minco_core.so not compiled")

        obs = _make_obs(speed=3.0, target_speed=8.0)
        tree = _build_two_branch_lead_tree(pruned_mass=0.1)
        cfg = TreeMINCOPlannerConfig(horizon_s=4.0, samples_per_second=5.0)
        built = build_tree_minco_from_scenario_tree(obs, tree, self.params, 8.0, cfg)
        self.assertIsNotNone(built)
        tm, bindings, res_mass = built
        corridor = DrivableCorridor(obs.route_polyline, 3.0, 3.0)
        obj = TreeTrajectoryObjective(
            tm,
            bindings,
            self.params,
            route_polyline=obs.route_polyline,
            target_speed_mps=8.0,
            corridor=corridor,
            residual_probability_mass=res_mass,
        )
        z0 = TreeMINCOPlanner(self.params, cfg).build_initial_guess(tm, obs, 8.0)
        rng = np.random.default_rng(123)
        z = z0 + rng.normal(0.0, 0.08, size=z0.shape)
        bridge = CppTreeObjectiveBridge(obj)

        f_py, g_py = obj(z)
        f_cpp, g_cpp = bridge.eval_and_grad(z)
        self.assertLess(abs(f_py - f_cpp) / max(1.0, abs(f_py)), 1e-12)
        self.assertLess(np.linalg.norm(g_py - g_cpp) / max(1.0, np.linalg.norm(g_py)), 1e-6)

        # Also verify parity with active ALM multipliers + obstacle scaling.
        _, _, _, _, tev = obj.evaluate_with_probabilities(z)
        obj.update_alm_multipliers(tev, initial_rho=400.0, rho_scale=2.0, max_rho=5000.0, has_obstacle_failure=True)
        f_py2, g_py2 = obj(z)
        f_cpp2, g_cpp2 = bridge.eval_and_grad(z)
        self.assertLess(abs(f_py2 - f_cpp2) / max(1.0, abs(f_py2)), 1e-12)
        self.assertLess(np.linalg.norm(g_py2 - g_cpp2) / max(1.0, np.linalg.norm(g_py2)), 1e-6)


if __name__ == "__main__":
    unittest.main()
