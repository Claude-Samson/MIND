"""Smooth positive time-allocation and strictly monotonic progress-knot maps with exact VJPs."""

from __future__ import annotations

import numpy as np

from planners.interactive_car.types import ContractValidationError


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z_shift = z - float(np.max(z))
    exp_z = np.exp(z_shift)
    return exp_z / float(np.sum(exp_z))


class PositiveDurationMap:
    """Maps unconstrained ``eta in R^M`` to positive durations summing to ``total_horizon_s``.

    Uses:
        w = softmax(eta)
        D_i = min_duration_s + (total_horizon_s - M * min_duration_s) * w_i

    Guarantees ``D_i >= min_duration_s > 0`` and ``sum(D) == total_horizon_s``
    for all finite ``eta``, preventing degenerate near-zero segments.
    """

    def __init__(self, num_pieces: int, total_horizon_s: float, *, min_duration_s: float = 0.15) -> None:
        if num_pieces < 1:
            raise ContractValidationError("num_pieces must be >= 1")
        if total_horizon_s <= num_pieces * min_duration_s:
            raise ContractValidationError(
                f"total_horizon_s ({total_horizon_s}) must exceed num_pieces * min_duration_s "
                f"({num_pieces * min_duration_s})"
            )
        self.num_pieces = int(num_pieces)
        self.total_horizon_s = float(total_horizon_s)
        self.min_duration_s = float(min_duration_s)
        self.slack_s = self.total_horizon_s - self.num_pieces * self.min_duration_s

    def forward(self, eta: np.ndarray) -> np.ndarray:
        e = np.asarray(eta, dtype=np.float64).reshape(self.num_pieces)
        w = _softmax(e)
        return self.min_duration_s + self.slack_s * w

    def pullback(self, eta: np.ndarray, grad_durations: np.ndarray) -> np.ndarray:
        """Exact vector-Jacobian product ``dJ/d(eta) = (dD/d(eta))^T (dJ/dD)``."""
        e = np.asarray(eta, dtype=np.float64).reshape(self.num_pieces)
        gD = np.asarray(grad_durations, dtype=np.float64).reshape(self.num_pieces)
        w = _softmax(e)
        gw = self.slack_s * gD
        return w * (gw - float(np.dot(w, gw)))


class MonotonicKnotMap:
    """Maps unconstrained ``alpha in R^M`` to strictly increasing interior knots ``s_1 < ... < s_{M-1} in (0, 1)``.

    Uses:
        delta_s = min_step + (1 - M * min_step) * softmax(alpha)
        s_k = sum_{j=0}^{k-1} delta_s[j],    k = 1 .. M-1
    """

    def __init__(self, num_pieces: int, *, min_step: float = 0.02) -> None:
        if num_pieces < 1:
            raise ContractValidationError("num_pieces must be >= 1")
        if num_pieces * min_step >= 1.0:
            raise ContractValidationError("num_pieces * min_step must be < 1.0")
        self.num_pieces = int(num_pieces)
        self.min_step = float(min_step)
        self.slack = 1.0 - self.num_pieces * self.min_step

    def forward(self, alpha: np.ndarray) -> np.ndarray:
        """Return interior knots ``[s_1, ..., s_{M-1}]`` of shape ``[M - 1]``."""
        if self.num_pieces == 1:
            return np.zeros(0, dtype=np.float64)
        a = np.asarray(alpha, dtype=np.float64).reshape(self.num_pieces)
        w = _softmax(a)
        deltas = self.min_step + self.slack * w
        return np.cumsum(deltas)[:-1]

    def pullback(self, alpha: np.ndarray, grad_knots: np.ndarray) -> np.ndarray:
        """Exact vector-Jacobian product ``dJ/d(alpha)`` from ``dJ/ds_{1..M-1}``."""
        if self.num_pieces == 1:
            return np.zeros(self.num_pieces, dtype=np.float64)
        a = np.asarray(alpha, dtype=np.float64).reshape(self.num_pieces)
        gs = np.asarray(grad_knots, dtype=np.float64).reshape(self.num_pieces - 1)
        # s_k = sum_{j=0}^{k-1} deltas[j] => dJ/d(deltas[j]) = sum_{k=j+1}^{M-1} gs[k-1]
        g_deltas = np.zeros(self.num_pieces, dtype=np.float64)
        g_deltas[:-1] = np.cumsum(gs[::-1])[::-1]
        w = _softmax(a)
        gw = self.slack * g_deltas
        return w * (gw - float(np.dot(w, gw)))
