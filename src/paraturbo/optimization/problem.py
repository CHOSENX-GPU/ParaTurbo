# SPDX-License-Identifier: MIT
"""Physical design constraints and optimization history."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from paraturbo.constraints.flow import PhysicalBlade
from paraturbo.core.results import _read_record, _save_record
from paraturbo.design.parametric import Design
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.interfaces.adjoint import _digest

from .surrogate import KrigingModel, RBFModel, SurrogateDataset, _cubic, expected_improvement


@dataclass
class Solution:
    """Optimizer outcome. Feasibility refers only to the specified sample inequalities."""

    x: np.ndarray
    history: list
    success: bool
    message: str
    custom_objective: bool = False


class Problem:
    """Optimize one physical blade with bounded normalized amplitudes.

    The default objective is half the squared distance to the requested
    amplitude vector. A custom objective(x, surface) must return (value, dJ_dx).
    """

    def __init__(
        self,
        strip: PhysicalBlade,
        target,
        *,
        area_min,
        thickness_min,
        width=0.001,
        clearance=None,
        width_m=1e-6,
    ):
        """Set dimensionless lower bounds and smooth-minimum width."""
        if len(strip.design.bindings) != 1:
            raise SettingsError("Select one physical blade per optimization problem.")
        self.solution = None
        self.strip = strip
        self.target = strip.design.vector(target).copy()
        self.minimum = np.array([area_min, thickness_min], dtype=float)
        self.width = float(width)
        self.clearance = dict(clearance or {})
        self.width_m = float(width_m)
        if self.clearance.keys() - {"hub", "shroud", "pitch"}:
            raise SettingsError("Clearance limits use hub, shroud or pitch in metres.")
        if not np.isfinite(self.width_m) or self.width_m <= 0:
            raise SettingsError("Use a positive smoothing width in metres.")
        for name, value in self.clearance.items():
            if not np.isfinite(value) or value < 0:
                raise SettingsError("Use nonnegative clearance limits in metres.")
            self.clearance[name] = float(value)
        if not np.isfinite(self.minimum).all() or not np.isfinite(width) or width <= 0:
            raise SettingsError("Use finite lower bounds and a positive width.")

    def export(self, path, x, *, template=None, gap_tolerance_m=None):
        """Write verified geomTurbo, optionally refining and checking wall gaps."""
        from paraturbo.export.sections import export_physical

        return export_physical(
            self.strip, x, path, template=template, gap_tolerance_m=gap_tolerance_m
        )

    def constraints(self, surface):
        """Return signed smooth margins and their Jacobian in design order."""
        limits = dict(zip(("area", "thickness"), self.minimum, strict=True)) | self.clearance
        return self.strip.constraints(surface, limits, width=self.width, width_m=self.width_m)

    def repair_start(self, start, *, maxiter: int = 40) -> np.ndarray:
        """Minimize a Phase-I slack variable to project an infeasible start into feasibility."""
        d = self.strip.design
        x0 = d.vector(start).copy()
        s0 = float(max(0.0, -np.min(self.constraints(self.strip(x0))[0]) + 1e-3))
        z0 = np.r_[x0, s0]
        lo, hi = d.limits
        bounds = list(zip(lo, hi, strict=True)) + [(0.0, None)]

        def _obj(z):
            g = np.zeros_like(z)
            g[-1] = 1.0
            return float(z[-1]), g

        def _con(z):
            val, jac = self.constraints(self.strip(z[:-1]))
            return val + z[-1]

        def _jac(z):
            _, jac = self.constraints(self.strip(z[:-1]))
            return np.column_stack([jac, np.ones(len(jac))])

        res = minimize(
            _obj,
            z0,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": _con, "jac": _jac},
            options={"ftol": 1e-10, "maxiter": maxiter},
        )
        return np.clip(res.x[:-1], lo, hi)

    def verify(self, x, *, span: int = 25, chord: int = 65, neighbors=()):
        """Run an independent dense geometry check after optimization."""
        dense = PhysicalBlade(
            self.strip.design, self.strip.key, span=span, chord=chord, gap_mode=self.strip.gap_mode
        )
        return dense.check(x, neighbors=neighbors, width=self.width, width_m=self.width_m)

    def solve(
        self,
        start,
        *,
        objective=None,
        callback=None,
        maxiter: int = 60,
        method: str = "SLSQP",
        extra_constraints=None,
        repair_infeasible: bool = False,
        checkpoint: str | Path | None = None,
        resume: bool = False,
    ):
        """Solve constrained optimization with optional recovery, repair and extra constraints."""
        if objective is None and self.solution is not None and self.solution.custom_objective:
            raise SettingsError("Reattach the custom objective before solving again.")
        x_init = np.asarray(start, dtype=float)
        if resume and checkpoint is not None and Path(checkpoint).is_file():
            ck = json.loads(Path(checkpoint).read_text(encoding="utf8"))
            x_init = np.asarray(ck["x"], dtype=float)
        if repair_infeasible:
            x_init = self.repair_start(x_init)
        result = self._run(
            x_init,
            objective,
            self.strip.design.limits,
            callback=callback,
            maxiter=maxiter,
            method=method,
            extra_constraints=extra_constraints,
            checkpoint=checkpoint,
        )
        self.solution = Solution(
            result.x.copy(),
            result.history,
            bool(result.success),
            str(result.message),
            objective is not None,
        )
        return self.solution

    def _run(
        self,
        start,
        objective,
        limits,
        callback=None,
        maxiter: int = 60,
        method: str = "SLSQP",
        extra_constraints=None,
        checkpoint: str | Path | None = None,
    ):
        initial = self.strip.design.vector(start).copy()
        history = []
        extras = list(extra_constraints or [])
        ckpt = Path(checkpoint) if checkpoint is not None else None

        @lru_cache(maxsize=2)
        def surface_at(key):
            return self.strip(np.array(key))

        @lru_cache(maxsize=2)
        def evaluate(key):
            x = np.array(key)
            surface = surface_at(key)
            if objective is None:
                grad = x - self.target
                value = 0.5 * (grad @ grad)
            else:
                value, grad = objective(x, surface)
                grad = np.asarray(grad, dtype=float)
            if grad.shape != x.shape or not np.isfinite(grad).all() or not np.isfinite(value):
                raise SettingsError("Supply a finite scalar and a gradient in design order.")
            return float(value), grad, *self.constraints(surface)

        def record(x):
            if history and np.array_equal(history[-1]["x"], x):
                return
            f, _, margin, _ = evaluate(tuple(x))
            item = dict(x=x.tolist(), value=f, margins=margin.tolist())
            history.append(item)
            if ckpt is not None:
                tmp = ckpt.with_suffix(ckpt.suffix + ".tmp")
                tmp.write_text(json.dumps(item, allow_nan=False), encoding="utf8")
                tmp.replace(ckpt)
            if callback is not None:
                callback(item)

        cons = [
            dict(
                type="ineq",
                fun=lambda x: evaluate(tuple(x))[2],
                jac=lambda x: evaluate(tuple(x))[3],
            )
        ]
        for ec in extras:
            fn = ec["fun"]
            ctype = ec.get("type", "ineq")
            cons.append(
                dict(
                    type=ctype,
                    fun=lambda x, fn=fn: np.asarray(fn(x, surface_at(tuple(x)))[0], dtype=float),
                    jac=lambda x, fn=fn: np.asarray(fn(x, surface_at(tuple(x)))[1], dtype=float),
                )
            )

        record(initial)
        bounds = list(zip(*limits, strict=True))
        if method in ("SLSQP", "trust-constr"):
            result = minimize(
                lambda x: evaluate(tuple(x))[:2],
                initial,
                jac=True,
                method=method,
                bounds=bounds,
                constraints=cons,
                callback=(lambda x, *_: record(x)),
                options=dict(maxiter=maxiter, **({"ftol": 1e-10} if method == "SLSQP" else {})),
            )
        elif method == "L-BFGS-B":
            result = minimize(
                lambda x: evaluate(tuple(x))[:2],
                initial,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                callback=record,
                options=dict(maxiter=maxiter),
            )
        else:
            df_cons = (
                [{"type": c["type"], "fun": c["fun"]} for c in cons] if method == "COBYLA" else ()
            )
            result = minimize(
                lambda x: evaluate(tuple(x))[0],
                initial,
                method=method,
                bounds=None if method == "COBYLA" else bounds,
                constraints=df_cons,
                callback=record,
                options=dict(maxiter=maxiter),
            )
        record(np.clip(result.x, limits[0], limits[1]))
        result.x = np.clip(result.x, limits[0], limits[1])
        result.history = history
        result.margins = np.asarray(history[-1]["margins"])
        if result.success and np.min(result.margins) < -1e-10:
            result.success = False
            result.message = "Candidate violates the sampled geometry constraints."
        return result

    def propose(self, samples, values, start, *, model: str = "rbf"):
        """Minimize a surrogate prediction inside the sampled box under true constraints."""
        d = self.strip.design
        X = d._batch(samples)
        y = np.asarray(values, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(y).all():
            raise SettingsError("Provide one finite scalar per sample.")
        if model == "kriging":
            gp = KrigingModel(X, y)
            rmse = gp.loo_rmse

            def _pred(x):
                m, _, gm, _ = gp.predict_with_grad(x)
                return m, gm

        elif model == "rbf":
            rbf = RBFModel(X, y)
            rmse = rbf.loo_rmse
            _pred = rbf.value_and_gradient
        else:
            _pred, rmse = _cubic(X, y)

        lo, hi = X.min(0), X.max(0)
        initial = np.clip(d.vector(start), lo, hi)
        result = self._run(initial, lambda x, surface: _pred(x), (lo, hi))
        result.validation_rmse = rmse
        return result

    def ego(self, samples, values, eval_fn, *, n_iter: int = 5, xi: float = 0.01):
        """Run Kriging Expected Improvement adaptive infill with high-fidelity checks."""
        d = self.strip.design
        ds = SurrogateDataset(samples=d._batch(samples).copy(), values=np.asarray(values, float))
        lo, hi = d.limits
        history = []
        for _ in range(n_iter):
            gp = KrigingModel(ds.samples, ds.values)
            f_best = float(np.min(ds.values))
            start = ds.samples[int(np.argmin(ds.values))]

            def _neg_ei(x, surface, gp=gp, f_best=f_best):
                ei, grad = expected_improvement(gp, x, f_best, xi=xi)
                return -ei, -grad

            cand = self._run(start, _neg_ei, (lo, hi), maxiter=40)
            y_true = float(eval_fn(cand.x))
            history.append(
                dict(x=cand.x.tolist(), value=y_true, loo_rmse=gp.loo_rmse, ei=-float(cand.fun))
            )
            ds = ds.append(cand.x, y_true)
        best_i = int(np.argmin(ds.values))
        return Solution(
            ds.samples[best_i].copy(),
            history,
            True,
            f"EGO completed {n_iter} infill evaluations.",
            custom_objective=True,
        ), ds

    def save(self, path, x, *, solution=None):
        """Save reproducible geometry settings, amplitudes and optional run history."""
        f = self.strip
        a = f.design.vector(x)
        if solution is None and self.solution is not None and np.array_equal(a, self.solution.x):
            solution = self.solution
        if solution is not None and not np.array_equal(a, solution.x):
            raise ValueError("Save the amplitude vector matching the run.")
        data = dict(
            schema="paraturbo.problem/1",
            spec=f.design.spec(),
            key=f.key,
            x=a.tolist(),
            span=len(f.s),
            chord=f.u.tolist(),
            gap_mode=f.gap_mode,
            target=self.target.tolist(),
            area_min=float(self.minimum[0]),
            thickness_min=float(self.minimum[1]),
            width=self.width,
            xyz_sha256=_digest(f(a).xyz),
            publish=False,
            confidential=True,
        )
        if self.clearance or (solution is not None and solution.custom_objective):
            data.update(
                schema="paraturbo.problem/2", clearance=self.clearance, width_m=self.width_m
            )
        if solution is not None:
            data.update(
                history=solution.history,
                success=solution.success,
                message=solution.message,
                custom_objective=solution.custom_objective,
            )
        return _save_record(path, data)

    @classmethod
    def load(cls, machine, path):
        """Restore the problem and amplitudes, then verify the physical grid."""
        data = _read_record(path, "paraturbo.problem/1", "paraturbo.problem/2")
        design = Design.restore(machine, data["spec"])
        strip = PhysicalBlade(
            design, data["key"], span=data["span"], chord=data["chord"], gap_mode=data["gap_mode"]
        )
        problem = cls(
            strip,
            data["target"],
            area_min=data["area_min"],
            thickness_min=data["thickness_min"],
            width=data["width"],
            **(
                {"clearance": data["clearance"], "width_m": data["width_m"]}
                if data["schema"] == "paraturbo.problem/2"
                else {}
            ),
        )
        x = design.vector(data["x"])
        if _digest(strip(x).xyz) != data["xyz_sha256"]:
            raise GeometryError("Physical grid differs from the saved run.")
        if "history" in data:
            history = data["history"]
            if not history or not np.array_equal(history[-1]["x"], x):
                raise SettingsError("Saved iteration history does not end at the saved design.")
            problem.solution = Solution(
                x.copy(),
                history,
                data["success"],
                data["message"],
                data.get("custom_objective", False),
            )
        return problem, x
