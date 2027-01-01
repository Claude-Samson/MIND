"""SciPy L-BFGS-B optimization backend and Augmented Lagrangian outer solver."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from planners.interactive_car.optimization.base import (
    OptimizationProblem,
    OptimizationResult,
)
from planners.interactive_car.types import ContractValidationError


class _OptimizationTimeout(RuntimeError):
    """Internal control-flow signal raised when wall-clock budget is exceeded."""


class _InvalidObjectiveOrGradient(RuntimeError):
    """Internal signal raised when objective or gradient becomes NaN/Inf."""


@dataclass(frozen=True)
class LBFGSConfig:
    """Configuration for ``SciPyLBFGSBackend``."""

    max_iterations: int = 120
    max_evaluations: int = 300
    max_cor: int = 15
    ftol: float = 1e-9
    gtol: float = 1e-6
    timeout_ms: float | None = 500.0

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or self.max_evaluations < 1:
            raise ContractValidationError("max_iterations and max_evaluations must be >= 1")
        if self.timeout_ms is not None and self.timeout_ms <= 0.0:
            raise ContractValidationError("timeout_ms must be > 0")


class SciPyLBFGSBackend:
    """SciPy ``L-BFGS-B`` adapter with variable scaling, timeout guard, and NaN/Inf rejection."""

    def __init__(self, config: LBFGSConfig | None = None) -> None:
        self.config = config or LBFGSConfig()

    def solve(
        self,
        problem: OptimizationProblem,
        warm_start: np.ndarray | None = None,
    ) -> OptimizationResult:
        cfg = self.config
        t0 = time.perf_counter()

        warm_src = "warm_start" if warm_start is not None else "initial_guess"
        x0 = np.asarray(
            warm_start if warm_start is not None else problem.initial_variables,
            dtype=np.float64,
        ).reshape(-1)
        if x0.size == 0 or not np.isfinite(x0).all():
            return OptimizationResult(
                success=False,
                status="INVALID_INITIAL_GUESS",
                variables=None,
                objective=float("inf"),
                gradient_norm=float("inf"),
                iterations=0,
                function_evaluations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                constraint_violation_max=float("inf"),
                message="Initial variables are empty or non-finite",
                warm_start_source=warm_src,
                fallback_reason="INVALID_INITIAL_GUESS",
            )

        if problem.variable_scales is not None:
            scales = np.asarray(problem.variable_scales, dtype=np.float64).reshape(-1)
            if scales.shape != x0.shape or not np.isfinite(scales).all() or np.any(scales <= 0.0):
                raise ContractValidationError("variable_scales must be positive finite matching x0 shape")
        else:
            scales = np.ones_like(x0)

        # Center around x0 only for large-magnitude world coordinates (e.g. UTM/AV2 > 50x scale)
        # to prevent float-conditioning / line-search degradation while keeping origin-local problems exact.
        use_offset = float(np.max(np.abs(x0 / scales))) > 50.0
        origin = x0 if use_offset else np.zeros_like(x0)

        scaled_bounds = None
        if problem.bounds is not None:
            scaled_bounds = []
            for (lo, hi), orig_i, sc in zip(problem.bounds, origin, scales):
                lo_s = None if lo is None else (float(lo) - float(orig_i)) / float(sc)
                hi_s = None if hi is None else (float(hi) - float(orig_i)) / float(sc)
                scaled_bounds.append((lo_s, hi_s))

        best_state: dict = {
            "x": x0.copy(),
            "f": float("inf"),
            "g_norm": float("inf"),
            "nfev": 0,
        }

        def _wrapped_obj_grad(u_scaled: np.ndarray) -> tuple[float, np.ndarray]:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if cfg.timeout_ms is not None and elapsed_ms > cfg.timeout_ms:
                raise _OptimizationTimeout(
                    f"L-BFGS-B exceeded timeout_ms={cfg.timeout_ms:.1f}ms (elapsed={elapsed_ms:.1f}ms)"
                )

            z = origin + u_scaled * scales
            val, grad = problem.objective_and_gradient(z)
            val_f = float(val)
            grad_arr = np.asarray(grad, dtype=np.float64).reshape(x0.shape)
            best_state["nfev"] += 1

            if not math.isfinite(val_f) or not np.isfinite(grad_arr).all():
                raise _InvalidObjectiveOrGradient(
                    f"Non-finite objective ({val_f}) or gradient at eval {best_state['nfev']}"
                )

            grad_scaled = grad_arr * scales
            g_norm = float(np.linalg.norm(grad_arr, ord=np.inf))
            if val_f < best_state["f"]:
                best_state["x"] = z.copy()
                best_state["f"] = val_f
                best_state["g_norm"] = g_norm
            return val_f, grad_scaled

        u0_scaled = (x0 - origin) / scales
        try:
            res = minimize(
                _wrapped_obj_grad,
                u0_scaled,
                method="L-BFGS-B",
                jac=True,
                bounds=scaled_bounds,
                options={
                    "maxiter": cfg.max_iterations,
                    "maxfun": cfg.max_evaluations,
                    "maxcor": cfg.max_cor,
                    "ftol": cfg.ftol,
                    "gtol": cfg.gtol,
                },
            )
        except _OptimizationTimeout as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            c_viol = self._eval_max_violation(problem, best_state["x"])
            return OptimizationResult(
                success=False,
                status="OPTIMIZATION_TIMEOUT",
                variables=best_state["x"].copy(),
                objective=best_state["f"],
                gradient_norm=best_state["g_norm"],
                iterations=0,
                function_evaluations=best_state["nfev"],
                elapsed_ms=elapsed,
                constraint_violation_max=c_viol,
                message=str(exc),
                variable_min=float(np.min(best_state["x"])),
                variable_max=float(np.max(best_state["x"])),
                warm_start_source=warm_src,
                fallback_reason="OPTIMIZATION_TIMEOUT",
            )
        except _InvalidObjectiveOrGradient as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return OptimizationResult(
                success=False,
                status="INVALID_GRADIENT_OR_OBJECTIVE",
                variables=None,
                objective=float("inf"),
                gradient_norm=float("inf"),
                iterations=0,
                function_evaluations=best_state["nfev"],
                elapsed_ms=elapsed,
                constraint_violation_max=float("inf"),
                message=str(exc),
                warm_start_source=warm_src,
                fallback_reason="INVALID_GRADIENT_OR_OBJECTIVE",
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        x_opt = origin + np.asarray(res.x, dtype=np.float64) * scales
        f_opt = float(res.fun)
        g_opt = np.asarray(res.jac, dtype=np.float64) / scales
        g_norm = float(np.linalg.norm(g_opt, ord=np.inf)) if np.isfinite(g_opt).all() else float("inf")
        c_viol = self._eval_max_violation(problem, x_opt)

        # SciPy status=1 means maxiter/maxfun reached; only status==0 is clean convergence,
        # though callers may still inspect objective/constraints explicitly.
        ok = bool(res.success) and math.isfinite(f_opt) and np.isfinite(x_opt).all()
        if ok:
            status = "CONVERGED"
            fallback_reason = None
        else:
            status = "MAX_ITER_OR_EVAL" if getattr(res, "status", 2) == 1 else "OPTIMIZATION_FAILED"
            fallback_reason = status

        return OptimizationResult(
            success=ok,
            status=status,
            variables=x_opt,
            objective=f_opt,
            gradient_norm=g_norm,
            iterations=int(getattr(res, "nit", 0)),
            function_evaluations=int(getattr(res, "nfev", best_state["nfev"])),
            elapsed_ms=elapsed,
            constraint_violation_max=c_viol,
            message=str(getattr(res, "message", "")),
            variable_min=float(np.min(x_opt)),
            variable_max=float(np.max(x_opt)),
            warm_start_source=warm_src,
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _eval_max_violation(problem: OptimizationProblem, x: np.ndarray) -> float:
        if problem.constraint_evaluator is None:
            return 0.0
        vals = np.asarray(problem.constraint_evaluator(x), dtype=np.float64).reshape(-1)
        if vals.size == 0:
            return 0.0
        return float(np.max(np.maximum(0.0, vals)))


@dataclass(frozen=True)
class AugmentedLagrangianConfig:
    """Outer-loop Augmented Lagrangian parameters wrapping ``SciPyLBFGSBackend``."""

    outer_iterations: int = 3
    initial_rho: float = 10.0
    rho_scale: float = 3.0
    max_rho: float = 1e4
    violation_tolerance: float = 1e-2
    inner_lbfgs: LBFGSConfig = LBFGSConfig()


class AugmentedLagrangianSolver:
    """Outer Augmented Lagrangian solver driving an inner L-BFGS-B backend.

    Takes a problem factory ``make_problem(multipliers, rho) -> OptimizationProblem``
    where inequality constraints ``g(z) <= 0`` are augmented via:
        0.5 * rho * sum_i max(0, g_i(z) + lambda_i / rho)^2.
    """

    def __init__(self, config: AugmentedLagrangianConfig | None = None) -> None:
        self.config = config or AugmentedLagrangianConfig()
        self.inner = SciPyLBFGSBackend(self.config.inner_lbfgs)

    def solve(
        self,
        num_constraints: int,
        make_problem: Callable[[np.ndarray, float], OptimizationProblem],
        *,
        warm_start: np.ndarray | None = None,
    ) -> OptimizationResult:
        cfg = self.config
        t0 = time.perf_counter()
        lam = np.zeros(max(0, int(num_constraints)), dtype=np.float64)
        rho = float(cfg.initial_rho)
        cur_x = warm_start
        total_iters = 0
        total_fev = 0
        last_res: OptimizationResult | None = None

        for outer in range(cfg.outer_iterations):
            prob = make_problem(lam, rho)
            res = self.inner.solve(prob, warm_start=cur_x)
            total_iters += res.iterations
            total_fev += res.function_evaluations
            last_res = res

            if res.status in ("OPTIMIZATION_TIMEOUT", "INVALID_GRADIENT_OR_OBJECTIVE", "INVALID_INITIAL_GUESS"):
                break
            if res.variables is None:
                break
            cur_x = res.variables

            if prob.constraint_evaluator is None or num_constraints == 0:
                break
            g_vals = np.asarray(prob.constraint_evaluator(cur_x), dtype=np.float64).reshape(-1)
            max_viol = float(np.max(np.maximum(0.0, g_vals))) if g_vals.size > 0 else 0.0
            if max_viol <= cfg.violation_tolerance and res.success:
                break

            # Dual ascent update: lambda <- max(0, lambda + rho * g(x))
            if g_vals.shape == lam.shape:
                lam = np.maximum(0.0, lam + rho * g_vals)
            rho = min(cfg.max_rho, rho * cfg.rho_scale)

            # Respect overall timeout across outer iterations.
            if (
                cfg.inner_lbfgs.timeout_ms is not None
                and (time.perf_counter() - t0) * 1000.0 > cfg.inner_lbfgs.timeout_ms
            ):
                return OptimizationResult(
                    success=False,
                    status="OPTIMIZATION_TIMEOUT",
                    variables=cur_x.copy(),
                    objective=res.objective,
                    gradient_norm=res.gradient_norm,
                    iterations=total_iters,
                    function_evaluations=total_fev,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    constraint_violation_max=max_viol,
                    message="ALM exceeded timeout_ms across outer iterations",
                    variable_min=float(np.min(cur_x)),
                    variable_max=float(np.max(cur_x)),
                    warm_start_source=res.warm_start_source,
                    fallback_reason="OPTIMIZATION_TIMEOUT",
                )

        assert last_res is not None
        return OptimizationResult(
            success=last_res.success,
            status=last_res.status,
            variables=last_res.variables,
            objective=last_res.objective,
            gradient_norm=last_res.gradient_norm,
            iterations=total_iters,
            function_evaluations=total_fev,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            constraint_violation_max=last_res.constraint_violation_max,
            message=last_res.message,
            variable_min=last_res.variable_min,
            variable_max=last_res.variable_max,
            warm_start_source=last_res.warm_start_source,
            fallback_reason=last_res.fallback_reason,
        )
