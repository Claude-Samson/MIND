"""Tree-structured Path-Time MINCO with true shared-prefix variables and exact C^2 branch continuity.

Decision vector layout:
    z = [z_{edge_0}, z_{edge_1}, ..., z_{edge_{K-1}}]

where each tree edge ``e`` (root shared prefix, intermediate shared edges, and
conditioned leaf suffix edges) owns a single dedicated parameter block.
Shared prefix variables exist ONCE in ``z`` — never duplicated with equality
penalties. Every child edge ``c`` derives its exact head boundary
``(p, p_s, p_ss, s=0, s_dot, s_ddot)`` analytically from its parent edge's tail
state, enforcing machine-precision continuity of ``(x, y, v, heading, a_lon, delta)``
across every branch point and supporting exact bottom-up reverse-mode adjoints.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import lu_factor

from planners.interactive_car.safety.verifier import EgoTrajectory
from planners.interactive_car.trajectory.minco.path_time_minco import (
    PathTimeBoundary,
    PathTimeEvaluation,
    PathTimeMINCOConfig,
    PathTimeSensitivity,
    _sigmoid,
    _softplus,
)
from planners.interactive_car.trajectory.minco.polynomial import (
    QuinticMINCO,
    QuinticPiecewisePolynomial,
    _build_minco_matrix,
)
from planners.interactive_car.trajectory.minco.time_allocation import (
    MonotonicKnotMap,
)
from planners.interactive_car.types import ContractValidationError
from planners.interactive_car.vehicle.passenger_car import PassengerCarParams


@dataclass(frozen=True)
class TreeEdgeSpec:
    """Structural specification of one edge segment in a ``TreeMINCO`` graph."""

    edge_id: str
    parent_edge_id: str | None
    t_start_s: float
    t_end_s: float
    path_scale_m: float
    num_path_pieces: int = 2
    num_time_pieces: int = 2
    num_eval_samples: int = 16
    scenario_node_id: str | None = None
    topology_signature: str = ""

    def __post_init__(self) -> None:
        if not self.edge_id:
            raise ContractValidationError("TreeEdgeSpec.edge_id must be non-empty")
        if self.t_end_s <= self.t_start_s + 1e-6:
            raise ContractValidationError(
                f"Edge '{self.edge_id}' must have t_end_s > t_start_s, got "
                f"[{self.t_start_s}, {self.t_end_s}]"
            )
        if self.path_scale_m <= 0.5:
            raise ContractValidationError(f"Edge '{self.edge_id}' path_scale_m must be > 0.5")
        if self.num_path_pieces < 1 or self.num_time_pieces < 1 or self.num_eval_samples < 3:
            raise ContractValidationError(f"Edge '{self.edge_id}' piece/sample counts invalid")

    @property
    def duration_s(self) -> float:
        return float(self.t_end_s - self.t_start_s)


@dataclass
class TreeEdgeEvaluation:
    """Evaluated segment kinematics and cached branch-coupling state for one tree edge."""

    edge_id: str
    parent_edge_id: str | None
    eval_data: PathTimeEvaluation
    # Tail state used to couple into child edges (for internal branch nodes):
    tail_p: np.ndarray            # [2]
    tail_p_s: np.ndarray          # [2]
    tail_sigma: float
    tail_kappa: float
    tail_s_dot: float
    tail_s_ddot: float
    _gamma_end: float
    _alpha: np.ndarray


@dataclass
class TreeTrajectoryEvaluation:
    """Evaluated multi-scenario trajectory tree across all edges and root-to-leaf scenarios."""

    edge_evals: dict[str, TreeEdgeEvaluation]
    leaf_edge_ids: tuple[str, ...]
    edge_order_top_down: tuple[str, ...]
    _z: np.ndarray


class _EdgeBlockLayout:
    """Internal variable layout & pre-factored LU matrices for one ``TreeEdgeSpec``."""

    def __init__(self, spec: TreeEdgeSpec, *, is_internal: bool, offset: int) -> None:
        self.spec = spec
        self.is_internal = is_internal
        self.offset = int(offset)
        self.Mp = spec.num_path_pieces
        self.Mt = spec.num_time_pieces
        self.N = spec.num_eval_samples

        self.rel_times = np.linspace(0.0, spec.duration_s, self.N, dtype=np.float64)
        self.path_durations = np.full(self.Mp, 1.0 / self.Mp, dtype=np.float64)
        self.time_durations = np.full(self.Mt, spec.duration_s / self.Mt, dtype=np.float64)
        self.path_lu = lu_factor(_build_minco_matrix(self.path_durations))
        self.time_lu = lu_factor(_build_minco_matrix(self.time_durations))
        self.knot_map = MonotonicKnotMap(self.Mt, min_step=0.05)

        # Layout inside this edge's slice:
        #   q[0..Mp-2] (2*(Mp-1)), p_end (2), p_s_end (2),
        #   alpha[0..Mt-1] (Mt), gamma_end (1),
        #   [if is_internal: kappa_end (1), s_ddot_end (1)]
        cur = 0
        self.i_q_end = cur + 2 * (self.Mp - 1)
        cur = self.i_q_end
        self.i_pend_end = cur + 2
        cur = self.i_pend_end
        self.i_psend_end = cur + 2
        cur = self.i_psend_end
        self.i_alpha_end = cur + self.Mt
        cur = self.i_alpha_end
        self.i_gamma = cur
        cur += 1
        if self.is_internal:
            self.i_kappa_end: int | None = cur
            self.i_sddot_end: int | None = cur + 1
            cur += 2
        else:
            self.i_kappa_end = None
            self.i_sddot_end = None
        self.num_vars = cur
        self.end_offset = self.offset + self.num_vars


class TreeMINCO:
    """Tree-structured Path-Time MINCO with shared-prefix variables and exact bottom-up adjoints."""

    def __init__(
        self,
        root_boundary: PathTimeBoundary,
        edges: list[TreeEdgeSpec],
        vehicle_params: PassengerCarParams,
        *,
        tangent_norm_eps: float = 1e-4,
    ) -> None:
        if not edges:
            raise ContractValidationError("TreeMINCO requires at least one edge")
        self.root_boundary = root_boundary
        self.params = vehicle_params
        self.tangent_norm_eps = float(tangent_norm_eps)

        edge_map: dict[str, TreeEdgeSpec] = {}
        children_map: dict[str, list[str]] = {}
        roots: list[str] = []
        for spec in edges:
            if spec.edge_id in edge_map:
                raise ContractValidationError(f"Duplicate TreeEdgeSpec edge_id '{spec.edge_id}'")
            edge_map[spec.edge_id] = spec
            children_map[spec.edge_id] = []
            if spec.parent_edge_id is None:
                roots.append(spec.edge_id)

        if len(roots) != 1:
            raise ContractValidationError(
                f"TreeMINCO requires exactly one root shared-prefix edge, found {len(roots)}"
            )
        self.root_edge_id = roots[0]

        for spec in edges:
            if spec.parent_edge_id is not None:
                if spec.parent_edge_id not in edge_map:
                    raise ContractValidationError(
                        f"Edge '{spec.edge_id}' references missing parent '{spec.parent_edge_id}'"
                    )
                parent_spec = edge_map[spec.parent_edge_id]
                if abs(spec.t_start_s - parent_spec.t_end_s) > 1e-5:
                    raise ContractValidationError(
                        f"Edge '{spec.edge_id}' t_start_s ({spec.t_start_s}) != "
                        f"parent '{parent_spec.edge_id}' t_end_s ({parent_spec.t_end_s})"
                    )
                children_map[spec.parent_edge_id].append(spec.edge_id)

        # Topological BFS ordering (guarantees every parent precedes all its children).
        order: list[str] = []
        queue = [self.root_edge_id]
        while queue:
            eid = queue.pop(0)
            order.append(eid)
            queue.extend(children_map[eid])
        if len(order) != len(edges):
            raise ContractValidationError("TreeMINCO edges must form a single connected tree")

        self.edge_specs: dict[str, TreeEdgeSpec] = edge_map
        self.children_map: dict[str, tuple[str, ...]] = {
            k: tuple(v) for k, v in children_map.items()
        }
        self.edge_order: tuple[str, ...] = tuple(order)
        self.leaf_edge_ids: tuple[str, ...] = tuple(
            eid for eid in order if len(children_map[eid]) == 0
        )

        # Allocate contiguous parameter blocks in z.
        self.layouts: dict[str, _EdgeBlockLayout] = {}
        offset = 0
        for eid in self.edge_order:
            is_internal = len(self.children_map[eid]) > 0
            layout = _EdgeBlockLayout(self.edge_specs[eid], is_internal=is_internal, offset=offset)
            self.layouts[eid] = layout
            offset = layout.end_offset
        self._num_variables = offset

        # Precompute root head PVA at t = t0.
        S0 = self.edge_specs[self.root_edge_id].path_scale_m
        c0 = math.cos(root_boundary.heading0)
        s0 = math.sin(root_boundary.heading0)
        kappa0 = math.tan(root_boundary.steering0) / self.params.wheelbase_m
        self.root_path_head_pva = np.array(
            [
                [root_boundary.x0, root_boundary.y0],
                [S0 * c0, S0 * s0],
                [-(S0 * S0) * kappa0 * s0, (S0 * S0) * kappa0 * c0],
            ],
            dtype=np.float64,
        )
        self.root_time_head_pva = np.array(
            [
                [0.0],
                [root_boundary.v0 / S0],
                [root_boundary.accel0 / S0],
            ],
            dtype=np.float64,
        )

    @property
    def num_variables(self) -> int:
        return int(self._num_variables)

    def edge_slice(self, edge_id: str) -> slice:
        lay = self.layouts[edge_id]
        return slice(lay.offset, lay.end_offset)

    def get_edge_path_to_root(self, edge_id: str) -> list[str]:
        """Return ``[root_edge_id, ..., edge_id]`` top-down."""
        path: list[str] = []
        cur: str | None = edge_id
        while cur is not None:
            path.append(cur)
            cur = self.edge_specs[cur].parent_edge_id
        path.reverse()
        return path

    def pack_edge_block(
        self,
        edge_id: str,
        waypoints_2d: np.ndarray,
        p_end: np.ndarray,
        p_s_end: np.ndarray,
        *,
        alpha: np.ndarray | None = None,
        s_dot_end: float = 0.25,
        kappa_end: float = 0.0,
        s_ddot_end: float = 0.0,
    ) -> np.ndarray:
        lay = self.layouts[edge_id]
        blk = np.zeros(lay.num_vars, dtype=np.float64)
        if lay.Mp > 1:
            blk[0 : lay.i_q_end] = np.asarray(waypoints_2d, dtype=np.float64).reshape(lay.Mp - 1, 2).reshape(-1)
        blk[lay.i_q_end : lay.i_pend_end] = np.asarray(p_end, dtype=np.float64).reshape(2)
        blk[lay.i_pend_end : lay.i_psend_end] = np.asarray(p_s_end, dtype=np.float64).reshape(2)
        if alpha is not None:
            blk[lay.i_psend_end : lay.i_alpha_end] = np.asarray(alpha, dtype=np.float64).reshape(lay.Mt)
        sd = max(float(s_dot_end), 1e-4)
        blk[lay.i_gamma] = sd if sd > 20.0 else math.log(max(math.expm1(sd), 1e-8))
        if lay.is_internal:
            blk[lay.i_kappa_end] = float(kappa_end)
            blk[lay.i_sddot_end] = float(s_ddot_end)
        return blk

    def variable_scales(self) -> np.ndarray:
        """Per-variable scaling for well-conditioned L-BFGS-B optimization."""
        scales = np.ones(self.num_variables, dtype=np.float64)
        for eid in self.edge_order:
            lay = self.layouts[eid]
            pos_scale = max(lay.spec.path_scale_m * 0.25, 2.0)
            scales[lay.offset : lay.offset + lay.i_psend_end] = pos_scale
            if lay.is_internal:
                scales[lay.offset + lay.i_kappa_end] = 0.1
                scales[lay.offset + lay.i_sddot_end] = 0.2
        return scales

    def _compute_child_head_pva(
        self,
        parent_ev: TreeEdgeEvaluation,
        child_scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact C^2-continuous child head boundary derived from parent tail state."""
        S_c = float(child_scale)
        p_e = parent_ev.tail_p
        ps_e = parent_ev.tail_p_s
        sig_e = parent_ev.tail_sigma
        kap_e = parent_ev.tail_kappa
        sd_e = parent_ev.tail_s_dot
        sdd_e = parent_ev.tail_s_ddot

        # p_c(0) = p_e
        # p_s_c(0) = (S_c / sig_e) * ps_e         -> exact heading, ||p_s_c(0)|| == S_c
        # p_ss_c(0) = (S_c^2 / sig_e) * kap_e * [-ps_ey, ps_ex] -> exact curvature, p_s_c . p_ss_c == 0
        # s_dot_c(0) = (sig_e / S_c) * sd_e       -> exact speed v_c(0) == v_p(T)
        # s_ddot_c(0) = (sig_e / S_c) * sdd_e     -> exact accel a_lon_c(0) == a_lon_p(T)
        path_head = np.array(
            [
                p_e,
                (S_c / sig_e) * ps_e,
                ((S_c * S_c) / sig_e) * kap_e * np.array([-ps_e[1], ps_e[0]], dtype=np.float64),
            ],
            dtype=np.float64,
        )
        time_head = np.array(
            [
                [0.0],
                [(sig_e / S_c) * sd_e],
                [(sig_e / S_c) * sdd_e],
            ],
            dtype=np.float64,
        )
        return path_head, time_head

    def _pullback_child_head_to_parent(
        self,
        parent_ev: TreeEdgeEvaluation,
        child_scale: float,
        grad_child_path_head: np.ndarray,  # [3, 2]
        grad_child_time_head: np.ndarray,  # [3, 1]
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Exact VJP of ``_compute_child_head_pva`` returning ``(g_p, g_ps, g_kappa, g_sdot, g_sddot)``."""
        S_c = float(child_scale)
        ps = parent_ev.tail_p_s
        sig = parent_ev.tail_sigma
        sig2 = sig * sig
        sig3 = sig2 * sig
        kap = parent_ev.tail_kappa
        sd = parent_ev.tail_s_dot
        sdd = parent_ev.tail_s_ddot

        g_p = grad_child_path_head[0].copy()
        g_ps_head = grad_child_path_head[1]   # [2]
        g_pss_head = grad_child_path_head[2]  # [2]
        g_sd_head = float(grad_child_time_head[1, 0])
        g_sdd_head = float(grad_child_time_head[2, 0])

        g_ps = np.zeros(2, dtype=np.float64)
        g_sig = 0.0

        # 1) ps_head = (S_c / sig) * ps
        g_ps += (S_c / sig) * g_ps_head
        g_sig += -(S_c / sig2) * float(np.dot(g_ps_head, ps))

        # 2) pss_head = (S_c^2 / sig) * kap * [-ps_y, ps_x]
        perp = np.array([-ps[1], ps[0]], dtype=np.float64)
        dot_perp = float(np.dot(g_pss_head, perp))
        g_kappa = ((S_c * S_c) / sig) * dot_perp
        g_sig += -((S_c * S_c) / sig2) * kap * dot_perp
        # d([-ps_y, ps_x])/dps^T * g = [g_y, -g_x]
        coeff_pss = ((S_c * S_c) / sig) * kap
        g_ps[0] += coeff_pss * g_pss_head[1]
        g_ps[1] -= coeff_pss * g_pss_head[0]

        # 3) sd_head = (sig / S_c) * sd;  sdd_head = (sig / S_c) * sdd
        g_sdot = (sig / S_c) * g_sd_head
        g_sddot = (sig / S_c) * g_sdd_head
        g_sig += (sd / S_c) * g_sd_head + (sdd / S_c) * g_sdd_head

        # 4) sig = sqrt(ps . ps + eps^2) => d(sig)/dps = ps / sig
        g_ps += (g_sig / sig) * ps
        return g_p, g_ps, float(g_kappa), float(g_sdot), float(g_sddot)

    def evaluate(self, z: np.ndarray) -> TreeTrajectoryEvaluation:
        """Top-down forward evaluation across all tree edges with exact C^2 branch continuity."""
        vec = np.asarray(z, dtype=np.float64).reshape(self.num_variables)
        eps2 = self.tangent_norm_eps ** 2
        L = self.params.wheelbase_m

        edge_evals: dict[str, TreeEdgeEvaluation] = {}
        for eid in self.edge_order:
            lay = self.layouts[eid]
            spec = lay.spec
            blk = vec[lay.offset : lay.end_offset]

            q = blk[0 : lay.i_q_end].reshape(lay.Mp - 1, 2) if lay.Mp > 1 else np.zeros((0, 2))
            p_end = blk[lay.i_q_end : lay.i_pend_end]
            ps_end = blk[lay.i_pend_end : lay.i_psend_end]
            alpha = blk[lay.i_psend_end : lay.i_alpha_end]
            gamma_end = float(blk[lay.i_gamma])
            s_dot_end = _softplus(gamma_end)

            sig_end = math.sqrt(float(np.dot(ps_end, ps_end)) + eps2)
            if lay.is_internal:
                kappa_end = float(blk[lay.i_kappa_end])
                s_ddot_end = float(blk[lay.i_sddot_end])
                # Exact tail p_ss_end = sig_end * kappa_end * [-ps_y, ps_x]
                # => curvature = (ps_x*pss_y - ps_y*pss_x)/sig^3 = kappa_end * (||ps||^2 / sig^2) == kappa_end
                # AND ps_end . p_ss_end == 0!
                pss_end = (sig_end * kappa_end) * np.array([-ps_end[1], ps_end[0]], dtype=np.float64)
            else:
                kappa_end = 0.0
                s_ddot_end = 0.0
                pss_end = np.zeros(2, dtype=np.float64)

            if spec.parent_edge_id is None:
                path_head = self.root_path_head_pva
                time_head = self.root_time_head_pva
            else:
                path_head, time_head = self._compute_child_head_pva(
                    edge_evals[spec.parent_edge_id], spec.path_scale_m
                )

            path_tail = np.array([p_end, ps_end, pss_end], dtype=np.float64)
            time_tail = np.array([[1.0], [s_dot_end], [s_ddot_end]], dtype=np.float64)

            path_poly = QuinticMINCO.solve(
                path_head, path_tail, q, lay.path_durations, precomputed_lu=lay.path_lu
            )
            geom_energy, _, _ = path_poly.jerk_energy_and_grad()

            s_knots = lay.knot_map.forward(alpha)
            time_poly = QuinticMINCO.solve(
                time_head, time_tail, s_knots[:, None], lay.time_durations, precomputed_lu=lay.time_lu
            )
            time_energy, _, _ = time_poly.jerk_energy_and_grad()

            s_d = time_poly.evaluate(lay.rel_times, max_order=3)
            s = s_d[0][:, 0]
            s_dot = s_d[1][:, 0]
            s_ddot = s_d[2][:, 0]
            s_dddot = s_d[3][:, 0]

            s_clamped = np.clip(s, 0.0, 1.0)
            p_d = path_poly.evaluate(s_clamped, max_order=3)
            positions = p_d[0]
            p_s = p_d[1]
            p_ss = p_d[2]
            p_sss = p_d[3]

            sq_norm = p_s[:, 0] ** 2 + p_s[:, 1] ** 2 + eps2
            sigma = np.sqrt(sq_norm)
            sigma3 = sigma * sq_norm
            cross12 = p_s[:, 0] * p_ss[:, 1] - p_s[:, 1] * p_ss[:, 0]
            cross13 = p_s[:, 0] * p_sss[:, 1] - p_s[:, 1] * p_sss[:, 0]
            dot12 = p_s[:, 0] * p_ss[:, 0] + p_s[:, 1] * p_ss[:, 1]

            speed = sigma * s_dot
            heading = np.arctan2(p_s[:, 1], p_s[:, 0])
            curvature = cross12 / sigma3
            L_kappa = L * curvature
            steering = np.arctan(L_kappa)
            accel_lon = (dot12 / sigma) * (s_dot**2) + sigma * s_ddot
            accel_lat = (cross12 / sigma) * (s_dot**2)
            jerk_vec = (
                p_sss * (s_dot**3)[:, None]
                + 3.0 * p_ss * (s_dot * s_ddot)[:, None]
                + p_s * s_dddot[:, None]
            )
            kappa_s = cross13 / sigma3 - 3.0 * curvature * (dot12 / sq_norm)
            steering_rate = (L / (1.0 + L_kappa**2)) * kappa_s * s_dot

            ev_data = PathTimeEvaluation(
                timestamps=spec.t_start_s + lay.rel_times,
                rel_times=lay.rel_times,
                s=s,
                s_dot=s_dot,
                s_ddot=s_ddot,
                s_dddot=s_dddot,
                positions=positions,
                p_s=p_s,
                p_ss=p_ss,
                p_sss=p_sss,
                sigma=sigma,
                speed=speed,
                heading=heading,
                curvature=curvature,
                steering=steering,
                accel_lon=accel_lon,
                accel_lat=accel_lat,
                jerk_vec=jerk_vec,
                steering_rate=steering_rate,
                geom_jerk_energy=geom_energy,
                time_jerk_energy=time_energy,
                path_poly=path_poly,
                time_poly=time_poly,
                _z=blk.copy(),
                _eta=np.zeros(lay.Mt, dtype=np.float64),
                _alpha=alpha.copy(),
                _gamma_end=gamma_end,
            )

            edge_evals[eid] = TreeEdgeEvaluation(
                edge_id=eid,
                parent_edge_id=spec.parent_edge_id,
                eval_data=ev_data,
                tail_p=p_end.copy(),
                tail_p_s=ps_end.copy(),
                tail_sigma=sig_end,
                tail_kappa=kappa_end,
                tail_s_dot=s_dot_end,
                tail_s_ddot=s_ddot_end,
                _gamma_end=gamma_end,
                _alpha=alpha.copy(),
            )

        return TreeTrajectoryEvaluation(
            edge_evals=edge_evals,
            leaf_edge_ids=self.leaf_edge_ids,
            edge_order_top_down=self.edge_order,
            _z=vec.copy(),
        )

    def pullback(
        self,
        tree_eval: TreeTrajectoryEvaluation,
        edge_sensitivities: dict[str, PathTimeSensitivity],
    ) -> np.ndarray:
        """Exact bottom-up reverse-mode gradient ``dJ/dz`` coupling all branches into shared prefixes."""
        grad_z = np.zeros(self.num_variables, dtype=np.float64)
        L = self.params.wheelbase_m
        eps2 = self.tangent_norm_eps ** 2

        # Accumulated tail gradients flowing upward from children to each internal parent edge.
        child_tail_grads: dict[str, dict[str, np.ndarray | float]] = {}

        # Post-order (reverse BFS) guarantees every child is processed before its parent!
        for eid in reversed(self.edge_order):
            lay = self.layouts[eid]
            te = tree_eval.edge_evals[eid]
            ev = te.eval_data
            sens = edge_sensitivities.get(eid)
            N = lay.N

            g_path_c = np.zeros_like(ev.path_poly.coeffs)
            g_time_c = np.zeros_like(ev.time_poly.coeffs)

            if sens is not None:
                p_s, p_ss, p_sss = ev.p_s, ev.p_ss, ev.p_sss
                s, s_dot, s_ddot, s_dddot = ev.s, ev.s_dot, ev.s_ddot, ev.s_dddot
                sq_norm = p_s[:, 0] ** 2 + p_s[:, 1] ** 2 + eps2
                sigma = ev.sigma
                sigma3 = sigma * sq_norm
                cross12 = p_s[:, 0] * p_ss[:, 1] - p_s[:, 1] * p_ss[:, 0]
                cross13 = p_s[:, 0] * p_sss[:, 1] - p_s[:, 1] * p_sss[:, 0]
                dot12 = p_s[:, 0] * p_ss[:, 0] + p_s[:, 1] * p_ss[:, 1]
                kappa = ev.curvature
                L_kappa = L * kappa
                denom_L = 1.0 + L_kappa**2
                kappa_s = cross13 / sigma3 - 3.0 * kappa * (dot12 / sq_norm)

                g_p0 = np.zeros((N, 2), dtype=np.float64)
                g_p1 = np.zeros((N, 2), dtype=np.float64)
                g_p2 = np.zeros((N, 2), dtype=np.float64)
                g_p3 = np.zeros((N, 2), dtype=np.float64)
                g_s = np.zeros(N, dtype=np.float64)
                g_s1 = np.zeros(N, dtype=np.float64)
                g_s2 = np.zeros(N, dtype=np.float64)
                g_s3 = np.zeros(N, dtype=np.float64)

                if sens.grad_positions is not None:
                    g_p0 += sens.grad_positions
                if sens.grad_p_s is not None:
                    g_p1 += sens.grad_p_s
                if sens.grad_s is not None:
                    g_s += sens.grad_s
                if sens.grad_s_dot is not None:
                    g_s1 += sens.grad_s_dot

                g_sigma = np.zeros(N, dtype=np.float64)
                g_sq_norm = np.zeros(N, dtype=np.float64)
                g_cross12 = np.zeros(N, dtype=np.float64)
                g_cross13 = np.zeros(N, dtype=np.float64)
                g_dot12 = np.zeros(N, dtype=np.float64)
                g_kappa = np.zeros(N, dtype=np.float64)
                g_kappa_s = np.zeros(N, dtype=np.float64)

                if sens.grad_steering_rate is not None:
                    gsr = sens.grad_steering_rate
                    factor = L / denom_L
                    g_kappa_s += gsr * factor * s_dot
                    g_s1 += gsr * factor * kappa_s
                    g_kappa += gsr * (-2.0 * (L**3) * kappa / (denom_L**2)) * kappa_s * s_dot
                if sens.grad_steering is not None:
                    g_kappa += sens.grad_steering * (L / denom_L)
                if sens.grad_curvature is not None:
                    g_kappa += sens.grad_curvature
                if sens.grad_jerk_vec is not None:
                    gj = sens.grad_jerk_vec
                    g_p3 += gj * (s_dot**3)[:, None]
                    g_p2 += gj * (3.0 * s_dot * s_ddot)[:, None]
                    g_p1 += gj * s_dddot[:, None]
                    g_s1 += np.sum(gj * (3.0 * p_sss * (s_dot**2)[:, None] + 3.0 * p_ss * s_ddot[:, None]), axis=-1)
                    g_s2 += np.sum(gj * (3.0 * p_ss * s_dot[:, None]), axis=-1)
                    g_s3 += np.sum(gj * p_s, axis=-1)
                if sens.grad_accel_lat is not None:
                    gay = sens.grad_accel_lat
                    g_cross12 += gay * (s_dot**2) / sigma
                    g_sigma -= gay * cross12 * (s_dot**2) / sq_norm
                    g_s1 += gay * 2.0 * (cross12 / sigma) * s_dot
                if sens.grad_accel_lon is not None:
                    ga = sens.grad_accel_lon
                    g_dot12 += ga * (s_dot**2) / sigma
                    g_sigma += ga * (s_ddot - (dot12 / sq_norm) * (s_dot**2))
                    g_s1 += ga * 2.0 * (dot12 / sigma) * s_dot
                    g_s2 += ga * sigma
                if sens.grad_speed is not None:
                    gv = sens.grad_speed
                    g_sigma += gv * s_dot
                    g_s1 += gv * sigma

                g_cross13 += g_kappa_s / sigma3
                g_sigma += g_kappa_s * (-3.0 * cross13 / (sq_norm**2))
                g_kappa += g_kappa_s * (-3.0 * dot12 / sq_norm)
                g_dot12 += g_kappa_s * (-3.0 * kappa / sq_norm)
                g_sq_norm += g_kappa_s * (3.0 * kappa * dot12 / (sq_norm**2))

                g_cross12 += g_kappa / sigma3
                g_sigma += g_kappa * (-3.0 * cross12 / (sq_norm**2))

                g_p1[:, 0] += g_cross13 * p_sss[:, 1]
                g_p1[:, 1] -= g_cross13 * p_sss[:, 0]
                g_p3[:, 0] -= g_cross13 * p_s[:, 1]
                g_p3[:, 1] += g_cross13 * p_s[:, 0]

                g_p1[:, 0] += g_cross12 * p_ss[:, 1]
                g_p1[:, 1] -= g_cross12 * p_ss[:, 0]
                g_p2[:, 0] -= g_cross12 * p_s[:, 1]
                g_p2[:, 1] += g_cross12 * p_s[:, 0]

                g_p1 += g_dot12[:, None] * p_ss
                g_p2 += g_dot12[:, None] * p_s

                g_sq_norm += g_sigma / (2.0 * sigma)
                g_p1 += (2.0 * g_sq_norm)[:, None] * p_s

                s_clamped = np.clip(s, 0.0, 1.0)
                p4_full = ev.path_poly.evaluate(s_clamped, max_order=4)
                inside = ((s > 0.0) & (s < 1.0)).astype(np.float64)
                g_s += (
                    np.sum(g_p0 * p_s, axis=-1)
                    + np.sum(g_p1 * p_ss, axis=-1)
                    + np.sum(g_p2 * p_sss, axis=-1)
                    + np.sum(g_p3 * p4_full[4], axis=-1)
                ) * inside

                gc_p, _ = ev.path_poly.pullback_eval_grads(
                    s_clamped, [g_p0, g_p1, g_p2, g_p3], param_depends_on_durations=False
                )
                g_path_c += gc_p
                if sens.grad_geom_jerk_energy != 0.0:
                    _, ge_c, _ = ev.path_poly.jerk_energy_and_grad()
                    g_path_c += sens.grad_geom_jerk_energy * ge_c

                gc_t, _ = ev.time_poly.pullback_eval_grads(
                    lay.rel_times,
                    [g_s[:, None], g_s1[:, None], g_s2[:, None], g_s3[:, None]],
                    param_depends_on_durations=False,
                )
                g_time_c += gc_t
                if sens.grad_time_jerk_energy != 0.0:
                    _, te_c, _ = ev.time_poly.jerk_energy_and_grad()
                    g_time_c += sens.grad_time_jerk_energy * te_c

            path_adj = ev.path_poly.propagate_adjoint(g_path_c)
            time_adj = ev.time_poly.propagate_adjoint(g_time_c)

            # Local gradients on this edge's own parameter block.
            blk_g = np.zeros(lay.num_vars, dtype=np.float64)
            if lay.Mp > 1:
                blk_g[0 : lay.i_q_end] = path_adj["grad_waypoints"].reshape(-1)

            g_pend = path_adj["grad_tail_pva"][0].copy()
            g_psend = path_adj["grad_tail_pva"][1].copy()
            g_pssend = path_adj["grad_tail_pva"][2].copy()
            g_sdot_end = float(time_adj["grad_tail_pva"][1, 0])
            g_sddot_end = float(time_adj["grad_tail_pva"][2, 0])
            g_kappa_end = 0.0

            # Pull back p_ss_end = sig_end * kappa_end * [-ps_y, ps_x] for internal edges.
            if lay.is_internal:
                ps_e = te.tail_p_s
                sig_e = te.tail_sigma
                kap_e = te.tail_kappa
                perp = np.array([-ps_e[1], ps_e[0]], dtype=np.float64)
                dot_perp = float(np.dot(g_pssend, perp))
                g_kappa_end += sig_e * dot_perp
                # d(sig_e)/dps_e = ps_e / sig_e
                g_psend += (kap_e * dot_perp / sig_e) * ps_e
                g_psend[0] += sig_e * kap_e * g_pssend[1]
                g_psend[1] -= sig_e * kap_e * g_pssend[0]

            # Add incoming tail gradients accumulated from all children of this internal edge!
            if eid in child_tail_grads:
                cg = child_tail_grads[eid]
                g_pend += cg["p"]
                g_psend += cg["ps"]
                g_kappa_end += float(cg["kappa"])
                g_sdot_end += float(cg["sdot"])
                g_sddot_end += float(cg["sddot"])

            blk_g[lay.i_q_end : lay.i_pend_end] = g_pend
            blk_g[lay.i_pend_end : lay.i_psend_end] = g_psend
            blk_g[lay.i_psend_end : lay.i_alpha_end] = lay.knot_map.pullback(
                te._alpha, time_adj["grad_waypoints"][:, 0]
            )
            blk_g[lay.i_gamma] = g_sdot_end * _sigmoid(te._gamma_end)
            if lay.is_internal:
                blk_g[lay.i_kappa_end] = g_kappa_end
                blk_g[lay.i_sddot_end] = g_sddot_end

            grad_z[lay.offset : lay.end_offset] = blk_g

            # Propagate this edge's head-PVA gradients upward to its parent edge!
            if te.parent_edge_id is not None:
                p_ev = tree_eval.edge_evals[te.parent_edge_id]
                gp, gps, gkap, gsd, gsdd = self._pullback_child_head_to_parent(
                    p_ev,
                    lay.spec.path_scale_m,
                    path_adj["grad_head_pva"],
                    time_adj["grad_head_pva"],
                )
                acc = child_tail_grads.setdefault(
                    te.parent_edge_id,
                    {
                        "p": np.zeros(2, dtype=np.float64),
                        "ps": np.zeros(2, dtype=np.float64),
                        "kappa": 0.0,
                        "sdot": 0.0,
                        "sddot": 0.0,
                    },
                )
                acc["p"] = acc["p"] + gp
                acc["ps"] = acc["ps"] + gps
                acc["kappa"] = float(acc["kappa"]) + gkap
                acc["sdot"] = float(acc["sdot"]) + gsd
                acc["sddot"] = float(acc["sddot"]) + gsdd

        return grad_z

    def assemble_scenario_trajectory(
        self,
        tree_eval: TreeTrajectoryEvaluation,
        leaf_edge_id: str,
        *,
        coordinate_frame: str = "world",
    ) -> EgoTrajectory:
        """Stitch exact root -> ``leaf_edge_id`` trajectory without duplicating branch timestamps."""
        path_edges = self.get_edge_path_to_root(leaf_edge_id)
        ts_chunks: list[np.ndarray] = []
        st_chunks: list[np.ndarray] = []
        sr_chunks: list[np.ndarray] = []

        for idx, eid in enumerate(path_edges):
            ev = tree_eval.edge_evals[eid].eval_data
            start = 0 if idx == 0 else 1  # drop duplicate boundary timestamp at branch point
            ts_chunks.append(ev.timestamps[start:])
            st_chunks.append(ev.to_states_6d()[start:])
            sr_chunks.append(ev.steering_rate[start:])

        ts = np.concatenate(ts_chunks, axis=0)
        states = np.concatenate(st_chunks, axis=0)
        sr = np.concatenate(sr_chunks, axis=0)
        dt = np.diff(ts)
        jerk_lon = np.diff(states[:, 4]) / np.maximum(dt, 1e-6)
        sr_mid = 0.5 * (sr[:-1] + sr[1:])
        controls = np.stack([jerk_lon, sr_mid], axis=-1)
        return EgoTrajectory(
            timestamps=ts,
            states=states,
            controls=controls,
            coordinate_frame=coordinate_frame,
        )
