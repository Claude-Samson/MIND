"""Numerical gradient verification utilities (design doc §7.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


ObjectiveGradFn = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass(frozen=True)
class GradientCheckReport:
    """Result of comparing analytical gradients against central finite differences."""

    passed: bool
    max_abs_error: float
    max_rel_error: float
    worst_index: int
    analytical_grad: np.ndarray
    numerical_grad: np.ndarray


def check_gradient_central_fd(
    fn: ObjectiveGradFn,
    z: np.ndarray,
    *,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> GradientCheckReport:
    """Element-wise central finite-difference gradient check."""
    x = np.asarray(z, dtype=np.float64).reshape(-1)
    _, ana = fn(x)
    ana = np.asarray(ana, dtype=np.float64).reshape(-1)
    num = np.zeros_like(x)

    for i in range(x.size):
        step = eps * max(1.0, abs(float(x[i])))
        xp = x.copy()
        xm = x.copy()
        xp[i] += step
        xm[i] -= step
        fp, _ = fn(xp)
        fm, _ = fn(xm)
        num[i] = (float(fp) - float(fm)) / (2.0 * step)

    abs_err = np.abs(ana - num)
    denom = np.maximum(np.maximum(np.abs(ana), np.abs(num)), 1.0)
    rel_err = abs_err / denom
    worst_idx = int(np.argmax(rel_err))
    passed = bool(np.all((abs_err <= atol) | (rel_err <= rtol)))
    return GradientCheckReport(
        passed=passed,
        max_abs_error=float(np.max(abs_err)) if abs_err.size else 0.0,
        max_rel_error=float(np.max(rel_err)) if rel_err.size else 0.0,
        worst_index=worst_idx,
        analytical_grad=ana,
        numerical_grad=num,
    )


def check_directional_derivative(
    fn: ObjectiveGradFn,
    z: np.ndarray,
    *,
    num_directions: int = 8,
    eps: float = 1e-6,
    seed: int = 42,
) -> tuple[float, float]:
    """Check ``<grad, d>`` vs ``(f(z + eps*d) - f(z - eps*d)) / (2*eps)`` along random unit directions."""
    rng = np.random.default_rng(seed)
    x = np.asarray(z, dtype=np.float64).reshape(-1)
    _, ana = fn(x)
    ana = np.asarray(ana, dtype=np.float64).reshape(-1)

    max_abs = 0.0
    max_rel = 0.0
    for _ in range(num_directions):
        d = rng.standard_normal(x.size)
        d /= max(float(np.linalg.norm(d)), 1e-12)
        dir_ana = float(np.dot(ana, d))
        fp, _ = fn(x + eps * d)
        fm, _ = fn(x - eps * d)
        dir_num = (float(fp) - float(fm)) / (2.0 * eps)
        err = abs(dir_ana - dir_num)
        rel = err / max(abs(dir_ana), abs(dir_num), 1.0)
        max_abs = max(max_abs, err)
        max_rel = max(max_rel, rel)
    return max_abs, max_rel


def check_multiscale_gradient(
    fn: ObjectiveGradFn,
    z: np.ndarray,
    scales: tuple[float, ...] = (0.5, 1.0, 2.0),
    *,
    eps: float = 1e-6,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[float, GradientCheckReport]:
    """Verify gradient accuracy across multiple variable magnitudes."""
    x = np.asarray(z, dtype=np.float64).reshape(-1)
    return {
        s: check_gradient_central_fd(fn, x * s, eps=eps, atol=atol, rtol=rtol)
        for s in scales
    }
