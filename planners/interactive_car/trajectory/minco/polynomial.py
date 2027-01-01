"""Exact quintic (minimum-jerk, s=3) MINCO piecewise polynomial solver and adjoint.

For an ``M``-piece ``D``-dimensional quintic trajectory:
    p_i(tau) = sum_{k=0}^{5} c_{i,k} tau^k,    tau in [0, T_i],  i = 0 .. M-1

Enforces exact head PVA (p0, v0, a0), exact tail PVA (pM, vM, aM), exact
interior waypoint interpolation p_{i-1}(T_{i-1}) = p_i(0) = q_i, and C^4
continuity of (p', p'', p''', p'''' ) across interior waypoints (the exact
Euler-Lagrange optimality condition for minimum-jerk energy).

Provides exact analytical reverse-mode gradients of any downstream objective
w.r.t. interior waypoints ``q``, boundary states ``head_pva`` / ``tail_pva``,
and piece durations ``T`` via a single transposed linear solve A^T G = dJ/dc.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from planners.interactive_car.types import ContractValidationError


def _poly_basis(tau: np.ndarray, order: int) -> np.ndarray:
    """Evaluate derivative basis row(s) [d^order/dtau^order (tau^k)] for k=0..5."""
    t = np.asarray(tau, dtype=np.float64)
    out = np.zeros(t.shape + (6,), dtype=np.float64)
    if order == 0:
        out[..., 0] = 1.0
        out[..., 1] = t
        out[..., 2] = t**2
        out[..., 3] = t**3
        out[..., 4] = t**4
        out[..., 5] = t**5
    elif order == 1:
        out[..., 1] = 1.0
        out[..., 2] = 2.0 * t
        out[..., 3] = 3.0 * t**2
        out[..., 4] = 4.0 * t**3
        out[..., 5] = 5.0 * t**4
    elif order == 2:
        out[..., 2] = 2.0
        out[..., 3] = 6.0 * t
        out[..., 4] = 12.0 * t**2
        out[..., 5] = 20.0 * t**3
    elif order == 3:
        out[..., 3] = 6.0
        out[..., 4] = 24.0 * t
        out[..., 5] = 60.0 * t**2
    elif order == 4:
        out[..., 4] = 24.0
        out[..., 5] = 120.0 * t
    elif order == 5:
        out[..., 5] = 120.0
    else:
        raise ValueError(f"Unsupported derivative order {order}")
    return out


def _build_minco_matrix(durations: np.ndarray) -> np.ndarray:
    """Assemble the exact ``6M x 6M`` quintic MINCO constraint matrix ``A(T)``."""
    M = int(durations.shape[0])
    A = np.zeros((6 * M, 6 * M), dtype=np.float64)

    # Rows 0..2: Head boundary (p, v, a) at tau=0 of piece 0.
    A[0, 0] = 1.0
    A[1, 1] = 1.0
    A[2, 2] = 2.0

    # Interior waypoints i = 0 .. M-2 (between piece i and piece i+1).
    for i in range(M - 1):
        T = float(durations[i])
        r = 3 + 6 * i
        c_left = 6 * i
        c_right = 6 * (i + 1)

        # p_i(T_i) = q_i
        A[r + 0, c_left : c_left + 6] = _poly_basis(T, 0)
        # p_{i+1}(0) = q_i
        A[r + 1, c_right + 0] = 1.0
        # C^1..C^4 continuity: p_i^{(d)}(T_i) - p_{i+1}^{(d)}(0) = 0 for d=1..4
        A[r + 2, c_left : c_left + 6] = _poly_basis(T, 1)
        A[r + 2, c_right + 1] = -1.0

        A[r + 3, c_left : c_left + 6] = _poly_basis(T, 2)
        A[r + 3, c_right + 2] = -2.0

        A[r + 4, c_left : c_left + 6] = _poly_basis(T, 3)
        A[r + 4, c_right + 3] = -6.0

        A[r + 5, c_left : c_left + 6] = _poly_basis(T, 4)
        A[r + 5, c_right + 4] = -24.0

    # Last 3 rows: Tail boundary (p, v, a) at tau=T_{M-1} of piece M-1.
    T_last = float(durations[M - 1])
    r_end = 6 * M - 3
    c_last = 6 * (M - 1)
    A[r_end + 0, c_last : c_last + 6] = _poly_basis(T_last, 0)
    A[r_end + 1, c_last : c_last + 6] = _poly_basis(T_last, 1)
    A[r_end + 2, c_last : c_last + 6] = _poly_basis(T_last, 2)
    return A


@dataclass
class QuinticPiecewisePolynomial:
    """Solved quintic piecewise polynomial with cached LU factorization for exact adjoints."""

    coeffs: np.ndarray        # [M, 6, D]
    durations: np.ndarray     # [M]
    cumulative_t: np.ndarray  # [M + 1]
    _lu_piv: tuple            # scipy.linalg.lu_factor(A)

    @property
    def num_pieces(self) -> int:
        return int(self.durations.shape[0])

    @property
    def dim(self) -> int:
        return int(self.coeffs.shape[2])

    @property
    def total_duration(self) -> float:
        return float(self.cumulative_t[-1])

    def locate(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map global parameters ``u in [0, total_duration]`` to ``(piece_idx, local_tau)``."""
        u = np.asarray(params, dtype=np.float64).reshape(-1)
        u_clipped = np.clip(u, 0.0, self.total_duration)
        idx = np.searchsorted(self.cumulative_t[1:], u_clipped, side="right")
        idx = np.clip(idx, 0, self.num_pieces - 1)
        local_tau = u_clipped - self.cumulative_t[idx]
        return idx, local_tau

    def evaluate(self, params: np.ndarray, *, max_order: int = 3) -> list[np.ndarray]:
        """Evaluate derivatives ``[p^(0), ..., p^(max_order)]`` at ``params``, each ``[N, D]``."""
        idx, tau = self.locate(params)
        c_sel = self.coeffs[idx]  # [N, 6, D]
        results: list[np.ndarray] = []
        for order in range(max_order + 1):
            basis = _poly_basis(tau, order)  # [N, 6]
            val = np.einsum("nk,nkd->nd", basis, c_sel)
            results.append(val)
        return results

    def jerk_energy_and_grad(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute exact ``E = sum_i int_0^{T_i} ||p_i'''(tau)||^2 dtau`` and ``(dE/dc, dE/dT_direct)``."""
        M, _, D = self.coeffs.shape
        energy = 0.0
        grad_c = np.zeros_like(self.coeffs)
        grad_T = np.zeros(M, dtype=np.float64)

        for i in range(M):
            T = float(self.durations[i])
            c3 = self.coeffs[i, 3]  # [D]
            c4 = self.coeffs[i, 4]
            c5 = self.coeffs[i, 5]
            # p'''(tau) = 6 c3 + 24 c4 tau + 60 c5 tau^2
            # int_0^T ||p'''||^2 dtau:
            # 36 T |c3|^2 + 144 T^2 c3.c4 + 240 T^3 c3.c5 + 192 T^3 |c4|^2 + 720 T^4 c4.c5 + 720 T^5 |c5|^2
            c33 = float(np.dot(c3, c3))
            c34 = float(np.dot(c3, c4))
            c35 = float(np.dot(c3, c5))
            c44 = float(np.dot(c4, c4))
            c45 = float(np.dot(c4, c5))
            c55 = float(np.dot(c5, c5))

            T2 = T * T
            T3 = T2 * T
            T4 = T3 * T
            T5 = T4 * T

            energy += (
                36.0 * T * c33
                + 144.0 * T2 * c34
                + 240.0 * T3 * c35
                + 192.0 * T3 * c44
                + 720.0 * T4 * c45
                + 720.0 * T5 * c55
            )
            grad_c[i, 3] = 72.0 * T * c3 + 144.0 * T2 * c4 + 240.0 * T3 * c5
            grad_c[i, 4] = 144.0 * T2 * c3 + 384.0 * T3 * c4 + 720.0 * T4 * c5
            grad_c[i, 5] = 240.0 * T3 * c3 + 720.0 * T4 * c4 + 1440.0 * T5 * c5

            grad_T[i] = (
                36.0 * c33
                + 288.0 * T * c34
                + 720.0 * T2 * c35
                + 576.0 * T2 * c44
                + 2880.0 * T3 * c45
                + 3600.0 * T4 * c55
            )

        return float(energy), grad_c, grad_T

    def pullback_eval_grads(
        self,
        params: np.ndarray,
        deriv_grads: list[np.ndarray],
        *,
        param_depends_on_durations: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pull back gradients on evaluated derivatives ``[dJ/dp^(0), ...]`` to ``(dJ/dc, dJ/dT_direct)``.

        When ``params`` are fixed global times (e.g. fixed sampling timestamps ``t_k``),
        shifting piece duration ``T_j`` for ``j < idx(t_k)`` shifts local ``tau = t_k - cum_t[idx]``
        by ``dtau / dT_j = -1``! That exact chain-rule term is automatically accumulated
        when ``param_depends_on_durations=True`` (the standard case for fixed eval times).
        """
        idx, tau = self.locate(params)
        M = self.num_pieces
        grad_c = np.zeros_like(self.coeffs)
        grad_T_direct = np.zeros(M, dtype=np.float64)

        grad_tau = np.zeros(tau.shape[0], dtype=np.float64)
        for order, g_val in enumerate(deriv_grads):
            if g_val is None:
                continue
            g_arr = np.asarray(g_val, dtype=np.float64)
            basis = _poly_basis(tau, order)  # [N, 6]
            # Accumulate outer product basis[n, k] * g_arr[n, d] into grad_c[idx[n], k, d].
            contrib = basis[:, :, None] * g_arr[:, None, :]  # [N, 6, D]
            np.add.at(grad_c, idx, contrib)

            if param_depends_on_durations and order < 5:
                # d(p^(order))/dtau = p^(order + 1)
                next_basis = _poly_basis(tau, order + 1)
                c_sel = self.coeffs[idx]
                p_next = np.einsum("nk,nkd->nd", next_basis, c_sel)
                grad_tau += np.sum(g_arr * p_next, axis=-1)

        if param_depends_on_durations and np.any(grad_tau != 0.0):
            # tau_n = u_n - sum_{j < idx[n]} T_j  =>  d(tau_n)/dT_j = -1 for j < idx[n].
            # Note: at the exact endpoint u_n == total_duration (idx == M-1), tau_n is fixed
            # to T_{M-1} if u_n is clamped to total_duration, whereas for interior fixed t_n < total,
            # d(tau_n)/dT_j = -1 for j < idx[n].
            for j in range(M - 1):
                mask = idx > j
                if np.any(mask):
                    grad_T_direct[j] -= float(np.sum(grad_tau[mask]))

        return grad_c, grad_T_direct

    def propagate_adjoint(
        self,
        grad_coeffs: np.ndarray,
        grad_durations_direct: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Exact reverse-mode adjoint of ``A(T) c = b(head, q, tail)``.

        Returns dict with keys:
        - ``grad_head_pva``: ``[3, D]``
        - ``grad_waypoints``: ``[M - 1, D]``
        - ``grad_tail_pva``: ``[3, D]``
        - ``grad_durations``: ``[M]``
        """
        M, _, D = self.coeffs.shape
        gc_flat = np.asarray(grad_coeffs, dtype=np.float64).reshape(6 * M, D)
        # Solve A^T G = dJ/dc
        G = lu_solve(self._lu_piv, gc_flat, trans=1)  # [6M, D]

        grad_head = G[0:3].copy()
        grad_waypoints = np.zeros((M - 1, D), dtype=np.float64)
        for i in range(M - 1):
            r = 3 + 6 * i
            grad_waypoints[i] = G[r + 0] + G[r + 1]
        grad_tail = G[6 * M - 3 : 6 * M].copy()

        grad_T = (
            np.asarray(grad_durations_direct, dtype=np.float64).copy()
            if grad_durations_direct is not None
            else np.zeros(M, dtype=np.float64)
        )

        # dJ/dT_i -= G^T (dA/dT_i c)
        for i in range(M - 1):
            T = float(self.durations[i])
            r = 3 + 6 * i
            ci = self.coeffs[i]  # [6, D]
            # Row r+0 has basis_0(T) -> derivative w.r.t. T is basis_1(T)
            # Row r+2 has basis_1(T) -> basis_2(T)
            # Row r+3 has basis_2(T) -> basis_3(T)
            # Row r+4 has basis_3(T) -> basis_4(T)
            # Row r+5 has basis_4(T) -> basis_5(T)
            dc_dT_0 = _poly_basis(T, 1) @ ci
            dc_dT_1 = _poly_basis(T, 2) @ ci
            dc_dT_2 = _poly_basis(T, 3) @ ci
            dc_dT_3 = _poly_basis(T, 4) @ ci
            dc_dT_4 = _poly_basis(T, 5) @ ci
            grad_T[i] -= float(
                np.dot(G[r + 0], dc_dT_0)
                + np.dot(G[r + 2], dc_dT_1)
                + np.dot(G[r + 3], dc_dT_2)
                + np.dot(G[r + 4], dc_dT_3)
                + np.dot(G[r + 5], dc_dT_4)
            )

        # Last piece M-1 enters rows 6M-3 .. 6M-1.
        T_last = float(self.durations[M - 1])
        r_end = 6 * M - 3
        c_last = self.coeffs[M - 1]
        grad_T[M - 1] -= float(
            np.dot(G[r_end + 0], _poly_basis(T_last, 1) @ c_last)
            + np.dot(G[r_end + 1], _poly_basis(T_last, 2) @ c_last)
            + np.dot(G[r_end + 2], _poly_basis(T_last, 3) @ c_last)
        )

        return {
            "grad_head_pva": grad_head,
            "grad_waypoints": grad_waypoints,
            "grad_tail_pva": grad_tail,
            "grad_durations": grad_T,
        }


class QuinticMINCO:
    """Stateless factory solving quintic minimum-jerk MINCO boundary value problems."""

    @staticmethod
    def solve(
        head_pva: np.ndarray,
        tail_pva: np.ndarray,
        waypoints: np.ndarray,
        durations: np.ndarray,
        *,
        precomputed_lu: tuple | None = None,
    ) -> QuinticPiecewisePolynomial:
        """Solve ``A(T) c = b`` for ``M`` pieces and ``D`` spatial dimensions.

        Args:
            head_pva: ``[3, D]`` initial ``[p, v, a]``.
            tail_pva: ``[3, D]`` terminal ``[p, v, a]``.
            waypoints: ``[M - 1, D]`` interior waypoints.
            durations: ``[M]`` strictly positive piece durations.
            precomputed_lu: optional cached ``scipy.linalg.lu_factor(A(T))`` for fixed durations.
        """
        T = np.asarray(durations, dtype=np.float64).reshape(-1)
        M = int(T.shape[0])
        if M < 1 or not np.isfinite(T).all() or np.any(T <= 1e-6):
            raise ContractValidationError(f"MINCO durations must be finite and > 1e-6, got {T}")

        h = np.asarray(head_pva, dtype=np.float64)
        t = np.asarray(tail_pva, dtype=np.float64)
        if h.ndim == 1:
            h = h[:, None]
        if t.ndim == 1:
            t = t[:, None]
        if h.shape[0] != 3 or t.shape != h.shape:
            raise ContractValidationError(
                f"head_pva {h.shape} and tail_pva {t.shape} must have shape [3, D]"
            )
        D = int(h.shape[1])

        q = np.asarray(waypoints, dtype=np.float64)
        if M == 1:
            q = np.zeros((0, D), dtype=np.float64)
        else:
            if q.ndim == 1 and D == 1:
                q = q[:, None]
            if q.shape != (M - 1, D):
                raise ContractValidationError(
                    f"waypoints must have shape ({M - 1}, {D}), got {q.shape}"
                )

        if not (np.isfinite(h).all() and np.isfinite(t).all() and np.isfinite(q).all()):
            raise ContractValidationError("MINCO boundary or waypoint values contain NaN/Inf")

        b = np.zeros((6 * M, D), dtype=np.float64)
        b[0:3] = h
        for i in range(M - 1):
            r = 3 + 6 * i
            b[r + 0] = q[i]
            b[r + 1] = q[i]
        b[6 * M - 3 : 6 * M] = t

        lu_piv = precomputed_lu if precomputed_lu is not None else lu_factor(_build_minco_matrix(T))
        c_flat = lu_solve(lu_piv, b)
        coeffs = c_flat.reshape(M, 6, D)
        cum_t = np.concatenate(([0.0], np.cumsum(T)))
        return QuinticPiecewisePolynomial(
            coeffs=coeffs,
            durations=T.copy(),
            cumulative_t=cum_t,
            _lu_piv=lu_piv,
        )
