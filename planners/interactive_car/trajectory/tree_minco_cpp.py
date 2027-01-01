"""Optional C++17 ctypes accelerator for TreeTrajectoryObjective and native L-BFGS.

Loads ``planners/interactive_car/cpp/libtree_minco_core.so`` when compiled; falls back
transparently to pure-Python NumPy/SciPy when unavailable.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from planners.interactive_car.optimization.base import OptimizationResult
from planners.interactive_car.optimization.lbfgs_backend import LBFGSConfig

_LIB_PATH = Path(__file__).resolve().parents[1] / "cpp" / "libtree_minco_core.so"
_LIB: ctypes.CDLL | None = None
_LIB_LOAD_ATTEMPTED: bool = False

_D_PTR = ctypes.POINTER(ctypes.c_double)
_I_PTR = ctypes.POINTER(ctypes.c_int)
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_LOAD_ATTEMPTED
    if _LIB_LOAD_ATTEMPTED:
        return _LIB
    _LIB_LOAD_ATTEMPTED = True
    if not _LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
    except OSError:
        return None

    common_args = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # E, S, num_vars
        _D_PTR,                                     # scalars[33]
        _D_PTR, _D_PTR,                             # root_path_head[6], root_time_head[3]
        ctypes.c_int, _D_PTR, ctypes.c_double,      # C, ego_offsets, ego_radius
        ctypes.c_int, _D_PTR,                       # R, route_poly
        ctypes.c_int, _D_PTR, ctypes.c_double, ctypes.c_double,  # K_corr, corr_poly, hw_l, hw_r
        ctypes.c_int, _D_PTR,                       # N_stat, static_circles
        _D_PTR,                                     # scen_probs
        _I_PTR, _I_PTR,                             # scen_path_offsets, scen_path_edges
        _I_PTR, _D_PTR,                             # edge_ints, edge_doubles
        _D_PTR, _D_PTR,                             # all_rel_times, all_quad_w
        _I_PTR, _I_PTR,                             # dyn_M, dyn_offsets
        _D_PTR, _D_PTR, _U8_PTR,                    # dyn_centers, dyn_radii, dyn_valid
        ctypes.c_double, ctypes.c_double, _D_PTR,   # alm_rho, alm_obs_scale, alm_kin_lambda
    ]

    lib.tree_minco_eval_and_grad.argtypes = common_args + [_D_PTR, _D_PTR]
    lib.tree_minco_eval_and_grad.restype = ctypes.c_double

    lib.tree_minco_solve_lbfgs.argtypes = common_args + [
        _D_PTR, _D_PTR,                               # x0, scales
        ctypes.c_int, ctypes.c_int, ctypes.c_int,     # max_iters, max_evals, max_cor
        ctypes.c_double, ctypes.c_double, ctypes.c_double,  # ftol, gtol, timeout_ms
        _D_PTR, _D_PTR,                               # x_out, out_stats[5]
    ]
    lib.tree_minco_solve_lbfgs.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def cpp_accelerator_available() -> bool:
    """Return True if the compiled C++17 Tree-MINCO core library is loaded."""
    return _load_lib() is not None


def _ptr_f64(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.cast(0, _D_PTR)
    return arr.ctypes.data_as(_D_PTR)


def _ptr_i32(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.cast(0, _I_PTR)
    return arr.ctypes.data_as(_I_PTR)


def _ptr_u8(arr: np.ndarray) -> Any:
    if arr.size == 0:
        return ctypes.cast(0, _U8_PTR)
    return arr.ctypes.data_as(_U8_PTR)


class CppTreeObjectiveBridge:
    """Marshals a Python ``TreeTrajectoryObjective`` once into contiguous C++ buffers."""

    def __init__(self, obj: Any) -> None:
        lib = _load_lib()
        if lib is None:
            raise RuntimeError("C++ libtree_minco_core.so is not available")
        self._lib = lib
        self._obj = obj
        tm = obj.tree_minco
        p = obj.params
        w = obj.weights
        rc = obj.risk_cfg

        self.E = len(tm.edge_order)
        self.S = len(obj.bindings)
        self.num_vars = tm.num_variables
        eid_to_idx = {eid: i for i, eid in enumerate(tm.edge_order)}
        leaf_set = set(tm.leaf_edge_ids)

        self.scalars = np.array(
            [
                p.wheelbase_m,
                p.width_m,
                p.max_speed_mps,
                p.min_acceleration_mps2,
                p.max_acceleration_mps2,
                p.max_steering_rad,
                p.max_steering_rate_radps,
                p.max_lateral_acceleration_mps2,
                p.max_jerk_mps3,
                tm.tangent_norm_eps,
                obj.target_speed_mps,
                w.ref,
                w.progress,
                w.geom_smooth,
                w.time_smooth,
                w.comfort_accel,
                w.comfort_lat_accel,
                w.comfort_jerk,
                w.comfort_steer_rate,
                w.obstacle,
                w.lane,
                w.terminal,
                w.kinematic_bounds,
                w.monotonicity,
                rc.cvar_alpha,
                rc.lambda_risk,
                rc.cvar_smooth_beta,
                rc.scenario_feasibility_barrier_weight,
                obj.residual_mass,
                rc.residual_speed_risk_weight,
                obj.obstacle_clearance_m,
                obj.dynamic_obstacle_clearance_m,
                obj.lane_clearance_m,
            ],
            dtype=np.float64,
        )

        self.root_path_head = np.ascontiguousarray(tm.root_path_head_pva, dtype=np.float64).reshape(6)
        self.root_time_head = np.ascontiguousarray(tm.root_time_head_pva, dtype=np.float64).reshape(3)
        self.ego_offsets = np.ascontiguousarray(obj.ego_circle_offsets, dtype=np.float64)
        self.ego_radius = float(obj.ego_circle_radius)

        self.route_poly = (
            np.ascontiguousarray(obj.route_polyline, dtype=np.float64)
            if (obj.route_polyline.ndim == 2 and obj.route_polyline.shape[0] >= 2)
            else np.zeros((0, 2), dtype=np.float64)
        )
        if obj.corridor is not None and obj.corridor.centerline.shape[0] >= 2:
            self.corr_poly = np.ascontiguousarray(obj.corridor.centerline, dtype=np.float64)
            self.corr_hw_l = float(obj.corridor.half_width_left_m)
            self.corr_hw_r = float(obj.corridor.half_width_right_m)
        else:
            self.corr_poly = np.zeros((0, 2), dtype=np.float64)
            self.corr_hw_l = 3.5
            self.corr_hw_r = 3.5

        if obj.static_circles:
            self.static_circles = np.ascontiguousarray(
                [[sc.x, sc.y, sc.radius] for sc in obj.static_circles], dtype=np.float64
            )
        else:
            self.static_circles = np.zeros((0, 3), dtype=np.float64)

        self.scen_probs = np.ascontiguousarray(obj.default_probs, dtype=np.float64)
        offsets = [0]
        edges_flat: list[int] = []
        for b in obj.bindings:
            for eid in b.edge_path:
                edges_flat.append(eid_to_idx[eid])
            offsets.append(len(edges_flat))
        self.scen_path_offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self.scen_path_edges = np.ascontiguousarray(edges_flat, dtype=np.int32)

        edge_ints = np.zeros((self.E, 8), dtype=np.int32)
        edge_doubles = np.zeros((self.E, 2), dtype=np.float64)
        rel_times_chunks: list[np.ndarray] = []
        quad_w_chunks: list[np.ndarray] = []

        for i, eid in enumerate(tm.edge_order):
            spec = tm.edge_specs[eid]
            lay = tm.layouts[eid]
            p_idx = -1 if spec.parent_edge_id is None else eid_to_idx[spec.parent_edge_id]
            edge_ints[i] = [
                p_idx,
                1 if lay.is_internal else 0,
                1 if eid in leaf_set else 0,
                lay.Mp,
                lay.Mt,
                lay.N,
                lay.offset,
                lay.num_vars,
            ]
            edge_doubles[i] = [spec.duration_s, spec.path_scale_m]
            rel_times_chunks.append(np.ascontiguousarray(lay.rel_times, dtype=np.float64))
            quad_w_chunks.append(np.ascontiguousarray(obj.edge_quad_w[eid], dtype=np.float64))

        self.edge_ints = np.ascontiguousarray(edge_ints, dtype=np.int32)
        self.edge_doubles = np.ascontiguousarray(edge_doubles, dtype=np.float64)
        self.all_rel_times = np.ascontiguousarray(np.concatenate(rel_times_chunks), dtype=np.float64)
        self.all_quad_w = np.ascontiguousarray(np.concatenate(quad_w_chunks), dtype=np.float64)

        dyn_M = np.zeros(self.E * self.S, dtype=np.int32)
        dyn_offsets = np.zeros(self.E * self.S, dtype=np.int32)
        c_chunks: list[np.ndarray] = []
        r_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []
        cur_mn = 0

        for e_i, eid in enumerate(tm.edge_order):
            for s_i in range(self.S):
                packed = obj.edge_scen_dyn_packed.get((eid, s_i))
                idx = e_i * self.S + s_i
                if packed is not None:
                    c_arr, r_arr, v_arr = packed  # [M, N, 2], [M, N], [M, N]
                    m_cnt = int(c_arr.shape[0])
                    n_cnt = int(c_arr.shape[1])
                    dyn_M[idx] = m_cnt
                    dyn_offsets[idx] = cur_mn
                    c_chunks.append(np.ascontiguousarray(c_arr.reshape(-1, 2), dtype=np.float64))
                    r_chunks.append(np.ascontiguousarray(r_arr.reshape(-1), dtype=np.float64))
                    v_chunks.append(np.ascontiguousarray(v_arr.reshape(-1), dtype=np.uint8))
                    cur_mn += m_cnt * n_cnt

        self.dyn_M = np.ascontiguousarray(dyn_M, dtype=np.int32)
        self.dyn_offsets = np.ascontiguousarray(dyn_offsets, dtype=np.int32)
        if c_chunks:
            self.dyn_centers = np.ascontiguousarray(np.vstack(c_chunks), dtype=np.float64)
            self.dyn_radii = np.ascontiguousarray(np.concatenate(r_chunks), dtype=np.float64)
            self.dyn_valid = np.ascontiguousarray(np.concatenate(v_chunks), dtype=np.uint8)
        else:
            self.dyn_centers = np.zeros((0, 2), dtype=np.float64)
            self.dyn_radii = np.zeros(0, dtype=np.float64)
            self.dyn_valid = np.zeros(0, dtype=np.uint8)

    def _pack_alm_lambda(self) -> np.ndarray:
        chunks = [
            np.ascontiguousarray(self._obj.alm_kin_lambda[eid], dtype=np.float64)
            for eid in self._obj.tree_minco.edge_order
        ]
        return np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)

    def _common_call_args(self, alm_lam: np.ndarray) -> list[Any]:
        return [
            self.E, self.S, self.num_vars,
            _ptr_f64(self.scalars),
            _ptr_f64(self.root_path_head),
            _ptr_f64(self.root_time_head),
            int(self.ego_offsets.shape[0]), _ptr_f64(self.ego_offsets), self.ego_radius,
            int(self.route_poly.shape[0]), _ptr_f64(self.route_poly),
            int(self.corr_poly.shape[0]), _ptr_f64(self.corr_poly), self.corr_hw_l, self.corr_hw_r,
            int(self.static_circles.shape[0]), _ptr_f64(self.static_circles),
            _ptr_f64(self.scen_probs),
            _ptr_i32(self.scen_path_offsets), _ptr_i32(self.scen_path_edges),
            _ptr_i32(self.edge_ints), _ptr_f64(self.edge_doubles),
            _ptr_f64(self.all_rel_times), _ptr_f64(self.all_quad_w),
            _ptr_i32(self.dyn_M), _ptr_i32(self.dyn_offsets),
            _ptr_f64(self.dyn_centers), _ptr_f64(self.dyn_radii), _ptr_u8(self.dyn_valid),
            float(self._obj.alm_rho), float(self._obj.alm_obs_scale), _ptr_f64(alm_lam),
        ]

    def eval_and_grad(self, Z: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate exact objective and gradient in C++17."""
        z_arr = np.ascontiguousarray(Z, dtype=np.float64).reshape(self.num_vars)
        grad_out = np.zeros(self.num_vars, dtype=np.float64)
        alm_lam = self._pack_alm_lambda()
        val = self._lib.tree_minco_eval_and_grad(
            *self._common_call_args(alm_lam),
            _ptr_f64(z_arr),
            _ptr_f64(grad_out),
        )
        return float(val), grad_out

    def solve_lbfgs(
        self,
        x0: np.ndarray,
        scales: np.ndarray,
        cfg: LBFGSConfig,
        *,
        warm_start_source: str = "initial_guess",
    ) -> OptimizationResult:
        """Run the entire L-BFGS optimization loop inside C++17 with zero Python callbacks."""
        x0_arr = np.ascontiguousarray(x0, dtype=np.float64).reshape(self.num_vars)
        sc_arr = np.ascontiguousarray(scales, dtype=np.float64).reshape(self.num_vars)
        x_out = np.zeros(self.num_vars, dtype=np.float64)
        stats = np.zeros(5, dtype=np.float64)
        alm_lam = self._pack_alm_lambda()

        code = int(
            self._lib.tree_minco_solve_lbfgs(
                *self._common_call_args(alm_lam),
                _ptr_f64(x0_arr),
                _ptr_f64(sc_arr),
                int(cfg.max_iterations),
                int(cfg.max_evaluations),
                int(cfg.max_cor),
                float(cfg.ftol),
                float(cfg.gtol),
                float(cfg.timeout_ms) if cfg.timeout_ms is not None else -1.0,
                _ptr_f64(x_out),
                _ptr_f64(stats),
            )
        )
        obj_v, gnorm_v, iters_v, fevals_v, elapsed_v = [float(s) for s in stats]
        if code == 0:
            status = "CONVERGED"
            ok = True
            fb = None
        elif code == 1:
            status = "MAX_ITER_OR_EVAL"
            ok = False
            fb = status
        elif code == 2:
            status = "OPTIMIZATION_TIMEOUT"
            ok = False
            fb = status
        else:
            status = "INVALID_GRADIENT_OR_OBJECTIVE"
            ok = False
            fb = status

        return OptimizationResult(
            success=ok,
            status=status,
            variables=None if code == 3 else x_out,
            objective=obj_v,
            gradient_norm=gnorm_v,
            iterations=int(round(iters_v)),
            function_evaluations=int(round(fevals_v)),
            elapsed_ms=elapsed_v,
            constraint_violation_max=0.0,
            message=f"cpp_lbfgs(code={code})",
            variable_min=None if code == 3 else float(np.min(x_out)),
            variable_max=None if code == 3 else float(np.max(x_out)),
            warm_start_source=warm_start_source,
            fallback_reason=fb,
        )
