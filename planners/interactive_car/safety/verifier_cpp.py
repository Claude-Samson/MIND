"""Optional C++17 ctypes accelerator for SafetyVerifier (exact OBB SAT, corridor, TTC, §9.3)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_LIB_PATH = Path(__file__).resolve().parents[1] / "cpp" / "libtree_minco_core.so"
_LIB: ctypes.CDLL | None = None
_ATTEMPTED: bool = False

_D_PTR = ctypes.POINTER(ctypes.c_double)
_I_PTR = ctypes.POINTER(ctypes.c_int)


def _load_verifier_lib() -> ctypes.CDLL | None:
    global _LIB, _ATTEMPTED
    if _ATTEMPTED:
        return _LIB
    _ATTEMPTED = True
    if not _LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
    except OSError:
        return None
    if not hasattr(lib, "safety_verify_core"):
        return None

    lib.safety_verify_core.argtypes = [
        ctypes.c_int, _D_PTR, _D_PTR,                  # T_in, ts_in, states_in
        _D_PTR,                                        # cfg_scalars[18]
        ctypes.c_int, _D_PTR,                          # K_corr, corr_poly
        ctypes.c_int, _D_PTR,                          # N_stat, stat_boxes
        ctypes.c_int, _I_PTR, _I_PTR,                  # N_scen, scen_actor_offsets, actor_pt_offsets
        _D_PTR, _D_PTR, _D_PTR, _D_PTR, _D_PTR, _D_PTR,# actor_dims, ts, pos, vel, hdg, sig
        _D_PTR, _I_PTR, _D_PTR, _D_PTR, _I_PTR,        # outputs
    ]
    lib.safety_verify_core.restype = None
    _LIB = lib
    return _LIB


def cpp_verifier_available() -> bool:
    return _load_verifier_lib() is not None


def _pf64(arr: np.ndarray) -> Any:
    return ctypes.cast(0, _D_PTR) if arr.size == 0 else arr.ctypes.data_as(_D_PTR)


def _pi32(arr: np.ndarray) -> Any:
    return ctypes.cast(0, _I_PTR) if arr.size == 0 else arr.ctypes.data_as(_I_PTR)


def run_cpp_safety_verify(
    timestamps: np.ndarray,
    states: np.ndarray,
    params: Any,
    cfg: Any,
    static_obstacles: Sequence[Any],
    corridor: Any | None,
    scenarios: list[tuple[str, float, dict[str, Any]]],
    ego_id: str,
) -> tuple[
    float,
    float,
    str | None,
    float | None,
    int,
    float,
    list[tuple[float, str | None, float | None, float | None, float]],
] | None:
    """Run exact dense OBB SAT + corridor + TTC + §9.3 verification in C++17."""
    lib = _load_verifier_lib()
    if lib is None:
        return None

    ts_in = np.ascontiguousarray(timestamps, dtype=np.float64)
    st_in = np.ascontiguousarray(states, dtype=np.float64)
    T_in = int(ts_in.shape[0])

    if corridor is not None and corridor.centerline.shape[0] >= 2:
        corr_poly = np.ascontiguousarray(corridor.centerline, dtype=np.float64)
        hw_l = float(corridor.half_width_left_m)
        hw_r = float(corridor.half_width_right_m)
    else:
        corr_poly = np.zeros((0, 2), dtype=np.float64)
        hw_l = 3.5
        hw_r = 3.5

    if static_obstacles:
        stat_boxes = np.ascontiguousarray(
            [
                [o.box.center_x, o.box.center_y, o.box.heading, o.box.length, o.box.width]
                for o in static_obstacles
            ],
            dtype=np.float64,
        )
    else:
        stat_boxes = np.zeros((0, 5), dtype=np.float64)

    dc = cfg.dynamic_safety
    cfg_scalars = np.array(
        [
            params.length_m,
            params.width_m,
            params.center_offset_from_reference_m,
            cfg.min_obstacle_clearance_m,
            cfg.uncertainty_sigma_inflation,
            cfg.max_substep_dt_s,
            cfg.max_spatial_step_m,
            cfg.max_heading_step_rad,
            cfg.lead_lateral_threshold_m,
            cfg.max_ttc_horizon_s,
            dc.d0_m,
            dc.reaction_time_s,
            dc.ego_brake_mps2,
            dc.lead_brake_mps2,
            dc.uncertainty_sigma_scale,
            hw_l,
            hw_r,
            0.0,
        ],
        dtype=np.float64,
    )

    scen_actor_offsets = [0]
    actor_pt_offsets = [0]
    actor_dims_list: list[tuple[float, float]] = []
    actor_ids_by_scen: list[list[str]] = []
    ts_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []
    vel_chunks: list[np.ndarray] = []
    hdg_chunks: list[np.ndarray] = []
    sig_chunks: list[np.ndarray] = []
    cur_pts = 0
    need_sig = cfg.uncertainty_sigma_inflation > 0.0

    for _sid, _prob, actor_trajs in scenarios:
        s_aids: list[str] = []
        for aid, tr in actor_trajs.items():
            if aid == ego_id:
                continue
            ts_a = np.ascontiguousarray(tr.timestamps, dtype=np.float64)
            n_p = int(ts_a.shape[0])
            if n_p == 0:
                continue
            pos_a = np.ascontiguousarray(tr.positions, dtype=np.float64)
            if tr.velocities is not None:
                vel_a = np.ascontiguousarray(tr.velocities, dtype=np.float64)
            elif n_p >= 2:
                dt_a = np.maximum(np.diff(ts_a), 1e-6)
                dv = np.diff(pos_a, axis=0) / dt_a[:, None]
                vel_a = np.ascontiguousarray(np.vstack([dv, dv[-1:]]), dtype=np.float64)
            else:
                vel_a = np.zeros((n_p, 2), dtype=np.float64)
            if tr.headings is not None:
                hdg_a = np.ascontiguousarray(np.unwrap(tr.headings), dtype=np.float64)
            else:
                spd_a = np.linalg.norm(vel_a, axis=1)
                raw_h = np.where(spd_a > 1e-3, np.arctan2(vel_a[:, 1], vel_a[:, 0]), 0.0)
                hdg_a = np.ascontiguousarray(np.unwrap(raw_h), dtype=np.float64)
            if need_sig:
                sig_src = tr.max_sigma()
                sig_a = (
                    np.ascontiguousarray(sig_src, dtype=np.float64)
                    if sig_src is not None
                    else np.zeros(n_p, dtype=np.float64)
                )
            else:
                sig_a = np.zeros(n_p, dtype=np.float64)

            exo_len = float(tr.shape_length) if tr.shape_length is not None else cfg.default_actor_length_m
            exo_wid = float(tr.shape_width) if tr.shape_width is not None else cfg.default_actor_width_m
            actor_dims_list.append((exo_len, exo_wid))
            s_aids.append(aid)
            ts_chunks.append(ts_a)
            pos_chunks.append(pos_a)
            vel_chunks.append(vel_a)
            hdg_chunks.append(hdg_a)
            sig_chunks.append(sig_a)
            cur_pts += n_p
            actor_pt_offsets.append(cur_pts)
        actor_ids_by_scen.append(s_aids)
        scen_actor_offsets.append(len(actor_dims_list))

    N_scen = len(scenarios)
    scen_act_off_arr = np.ascontiguousarray(scen_actor_offsets, dtype=np.int32)
    act_pt_off_arr = np.ascontiguousarray(actor_pt_offsets, dtype=np.int32)
    if actor_dims_list:
        act_dims_arr = np.ascontiguousarray(actor_dims_list, dtype=np.float64)
        act_ts_arr = np.ascontiguousarray(np.concatenate(ts_chunks), dtype=np.float64)
        act_pos_arr = np.ascontiguousarray(np.vstack(pos_chunks), dtype=np.float64)
        act_vel_arr = np.ascontiguousarray(np.vstack(vel_chunks), dtype=np.float64)
        act_hdg_arr = np.ascontiguousarray(np.concatenate(hdg_chunks), dtype=np.float64)
        act_sig_arr = np.ascontiguousarray(np.concatenate(sig_chunks), dtype=np.float64)
    else:
        act_dims_arr = np.zeros((0, 2), dtype=np.float64)
        act_ts_arr = np.zeros(0, dtype=np.float64)
        act_pos_arr = np.zeros((0, 2), dtype=np.float64)
        act_vel_arr = np.zeros((0, 2), dtype=np.float64)
        act_hdg_arr = np.zeros(0, dtype=np.float64)
        act_sig_arr = np.zeros(0, dtype=np.float64)

    out_global = np.zeros(4, dtype=np.float64)
    out_resamp = np.zeros(1, dtype=np.int32)
    out_max_dt = np.zeros(1, dtype=np.float64)
    out_scen_m = np.zeros(max(1, N_scen) * 4, dtype=np.float64)
    out_scen_wa = np.full(max(1, N_scen), -1, dtype=np.int32)

    lib.safety_verify_core(
        T_in, _pf64(ts_in), _pf64(st_in),
        _pf64(cfg_scalars),
        int(corr_poly.shape[0]), _pf64(corr_poly),
        int(stat_boxes.shape[0]), _pf64(stat_boxes),
        N_scen, _pi32(scen_act_off_arr), _pi32(act_pt_off_arr),
        _pf64(act_dims_arr), _pf64(act_ts_arr), _pf64(act_pos_arr),
        _pf64(act_vel_arr), _pf64(act_hdg_arr), _pf64(act_sig_arr),
        _pf64(out_global), _pi32(out_resamp), _pf64(out_max_dt),
        _pf64(out_scen_m), _pi32(out_scen_wa),
    )

    min_lane_clr = float(out_global[0])
    stat_min_clr = float(out_global[1])
    stat_idx = int(round(float(out_global[2])))
    stat_worst_id = static_obstacles[stat_idx].obstacle_id if (0 <= stat_idx < len(static_obstacles)) else None
    stat_worst_t = float(out_global[3]) if stat_worst_id is not None else None
    num_eval = int(out_resamp[0])
    max_eval_dt = float(out_max_dt[0])

    scen_out: list[tuple[float, str | None, float | None, float | None, float]] = []
    for s in range(N_scen):
        s_clr = float(out_scen_m[4 * s + 0])
        s_wt = float(out_scen_m[4 * s + 1])
        s_ttc_raw = float(out_scen_m[4 * s + 2])
        s_dyn = float(out_scen_m[4 * s + 3])
        wa_local = int(out_scen_wa[s])
        if 0 <= wa_local < len(actor_ids_by_scen[s]):
            wa_id = actor_ids_by_scen[s][wa_local]
            wt_val: float | None = s_wt
        else:
            wa_id = stat_worst_id
            wt_val = stat_worst_t
        s_ttc: float | None = None if s_ttc_raw < 0.0 else s_ttc_raw
        scen_out.append((s_clr, wa_id, wt_val, s_ttc, s_dyn))

    return min_lane_clr, stat_min_clr, stat_worst_id, stat_worst_t, num_eval, max_eval_dt, scen_out
