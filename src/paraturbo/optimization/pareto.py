# SPDX-License-Identifier: MIT
"""Minimize competing objectives under the same sampled constraints."""

from __future__ import annotations

import html as _html
from dataclasses import dataclass

import numpy as np

from paraturbo.errors import SettingsError


def nondominated(values):
    """Mask rows not dominated by another row (minimization, ties retained)."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 2 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise SettingsError("Expected a finite matrix with at least two objectives.")
    return np.array(
        [not np.any(np.all(y <= row, axis=1) & np.any(y < row, axis=1)) for row in y], dtype=bool
    )


def fast_nondominated_sort(values) -> list[list[int]]:
    """Partition objective rows into successive Pareto fronts (minimization)."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    fronts: list[list[int]] = [[]]
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(y[i] <= y[j]) and np.any(y[i] < y[j]):
                dominated_by[i].append(j)
            elif np.all(y[j] <= y[i]) and np.any(y[j] < y[i]):
                dom_count[i] += 1
        if dom_count[i] == 0:
            fronts[0].append(i)
    k = 0
    while k < len(fronts) and fronts[k]:
        nxt: list[int] = []
        for i in fronts[k]:
            for j in dominated_by[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        if nxt:
            fronts.append(nxt)
        k += 1
    return fronts


def crowding_distance(values) -> np.ndarray:
    """Compute NSGA-II crowding distance for one Pareto front."""
    y = np.asarray(values, dtype=float)
    n, m = y.shape
    dist = np.zeros(n, dtype=float)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for k in range(m):
        order = np.argsort(y[:, k])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = y[order[-1], k] - y[order[0], k]
        if span <= 0.0:
            continue
        for i in range(1, n - 1):
            dist[order[i]] += (y[order[i + 1], k] - y[order[i - 1], k]) / span
    return dist


class ParetoArchive:
    """Maintain a unique non-dominated archive of design vectors and scores."""

    def __init__(self):
        """Initialize an empty archive."""
        self.x: list[np.ndarray] = []
        self.values: list[np.ndarray] = []

    def add(self, x, values) -> None:
        """Insert a candidate and prune dominated entries."""
        xv = np.asarray(x, dtype=float).copy()
        yv = np.asarray(values, dtype=float).copy()
        if not self.values:
            self.x.append(xv)
            self.values.append(yv)
            return
        mat = np.vstack([*self.values, yv])
        mask = nondominated(mat)
        xs = [*self.x, xv]
        ys = [*self.values, yv]
        self.x = [a for a, keep in zip(xs, mask, strict=True) if keep]
        self.values = [a for a, keep in zip(ys, mask, strict=True) if keep]

    def to_tradeoff(self) -> Tradeoff:
        """Snapshot the archive into an immutable Tradeoff object."""
        if not self.x:
            return Tradeoff(np.empty((0, 0)), np.empty((0, 2)), ())
        return Tradeoff(np.vstack(self.x), np.vstack(self.values), ())


@dataclass(frozen=True)
class Tradeoff:
    """Successful candidates and all trial records, including failed starts."""

    x: np.ndarray
    values: np.ndarray
    runs: tuple

    def replay(self, design, index: int):
        """Rebuild the Machine for the ``index``-th Pareto candidate."""
        return design(self.x[index])

    def to_dict(self) -> dict:
        """Serialize Pareto solutions and objective values."""
        return {
            "x": self.x.tolist(),
            "values": self.values.tolist(),
            "n_solutions": len(self.x),
            "n_runs": len(self.runs),
        }

    def _repr_html_(self) -> str:
        """Compact HTML table of Pareto solutions for notebooks."""
        rows = "".join(
            f"<tr><td>{i}</td><td>"
            + ", ".join(f"{v:.4g}" for v in row)
            + "</td></tr>"
            for i, row in enumerate(self.values)
        )
        return (
            f"<div style='font-size:13px'><strong>Pareto Tradeoff</strong> · "
            f"{len(self.x)} non-dominated / {len(self.runs)} runs"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<thead><tr><th>#</th><th>Objectives</th></tr></thead>"
            f"<tbody>{_html.escape('')}{rows}</tbody></table></div>"
        )


def _eval_objectives(functions, x, surface):
    costs, gradients = zip(*(f(x, surface) for f in functions), strict=True)
    y, g = np.asarray(costs, float), np.asarray(gradients, float)
    if y.shape != (len(functions),) or g.shape != (len(functions), len(x)):
        raise SettingsError("Return one scalar and a gradient in design order.")
    if not (np.isfinite(y).all() and np.isfinite(g).all()):
        raise SettingsError("Non-finite objective or gradient.")
    return y, g


def pareto(problem, start, objectives, weights) -> Tradeoff:
    """Sample supported Pareto points with normalized nonnegative weights.

    Each callback returns a dimensionless cost and its gradient like Problem.solve.
    Weighted sums can miss concave regions. Inspect runs for unsuccessful solves.
    """
    functions = tuple(objectives)
    w = np.asarray(weights, dtype=float)
    if (
        len(functions) < 2
        or w.ndim != 2
        or w.shape[1] != len(functions)
        or not len(w)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(w.sum(axis=1) <= 0)
    ):
        raise SettingsError("Supply one nonnegative, nonzero weight row per solve.")

    runs, xs, scores = [], [], []
    for weight in w / w.sum(axis=1, keepdims=True):

        def scalar(x, surface, weight=weight):
            y, g = _eval_objectives(functions, x, surface)
            return float(weight @ y), weight @ g

        run = problem.solve(start, objective=scalar)
        runs.append(run)
        if run.success:
            xs.append(run.x)
            scores.append(_eval_objectives(functions, run.x, problem.strip(run.x))[0])
    if not scores:
        return Tradeoff(np.empty((0, len(start))), np.empty((0, len(functions))), tuple(runs))
    y = np.asarray(scores).reshape(-1, len(functions))
    keep = nondominated(y)
    return Tradeoff(np.asarray(xs).reshape(-1, len(start))[keep], y[keep], tuple(runs))


def normalized_pareto(problem, start, objectives, weights) -> Tradeoff:
    """Normalize objectives between anchor utopia and nadir before weighted sum."""
    functions = tuple(objectives)
    if len(functions) < 2:
        raise SettingsError("Provide at least two objectives.")
    anchors = []
    for fn in functions:
        r = problem.solve(start, objective=fn)
        if r.success:
            anchors.append(_eval_objectives(functions, r.x, problem.strip(r.x))[0])
    if len(anchors) < 2:
        return pareto(problem, start, functions, weights)
    mat = np.vstack(anchors)
    utopia = mat.min(axis=0)
    nadir = mat.max(axis=0)
    scale = np.maximum(nadir - utopia, 1e-12)

    def _norm(fn, idx):
        def _wrapped(x, surface):
            v, g = fn(x, surface)
            return (float(v) - utopia[idx]) / scale[idx], np.asarray(g, float) / scale[idx]

        return _wrapped

    norm_fns = [_norm(fn, i) for i, fn in enumerate(functions)]
    raw_front = pareto(problem, start, norm_fns, weights)
    if not len(raw_front.x):
        return raw_front
    true_vals = np.vstack(
        [_eval_objectives(functions, xv, problem.strip(xv))[0] for xv in raw_front.x]
    )
    keep = nondominated(true_vals)
    return Tradeoff(raw_front.x[keep], true_vals[keep], raw_front.runs)


def epsilon_constraint(
    problem,
    start,
    objectives,
    *,
    n_points: int = 9,
    epsilons=None,
) -> Tradeoff:
    """Capture convex and non-convex Pareto fronts via analytic epsilon constraints.

    Minimizes ``objectives[0]`` subject to ``objectives[1](x) <= eps`` (and any
    further objectives bounded similarly when ``epsilons`` is a 2-D array).
    """
    functions = tuple(objectives)
    if len(functions) < 2:
        raise SettingsError("Provide at least two objectives.")
    if epsilons is None:
        if len(functions) != 2:
            raise SettingsError("Supply explicit epsilons matrix for 3+ objectives.")
        r0 = problem.solve(start, objective=functions[0])
        r1 = problem.solve(start, objective=functions[1])
        v0 = _eval_objectives(functions, r0.x, problem.strip(r0.x))[0][1]
        v1 = _eval_objectives(functions, r1.x, problem.strip(r1.x))[0][1]
        lo, hi = min(v0, v1), max(v0, v1)
        eps_grid = np.linspace(lo, hi, n_points)[:, None]
    else:
        eps_grid = np.asarray(epsilons, dtype=float)
        if eps_grid.ndim == 1:
            eps_grid = eps_grid[:, None]
        if eps_grid.shape[1] != len(functions) - 1:
            raise SettingsError("Each epsilon row needs len(objectives) - 1 limits.")

    runs, xs, scores = [], [], []
    prev_x = np.asarray(start, dtype=float)
    for eps_row in eps_grid:
        extra = []
        for idx, eps in enumerate(eps_row, start=1):
            fn = functions[idx]

            def _con(x, surface, fn=fn, eps=float(eps)):
                val, grad = fn(x, surface)
                return eps - float(val), -np.asarray(grad, dtype=float)

            extra.append({"type": "ineq", "fun": _con, "name": f"eps_{idx}"})
        run = problem.solve(prev_x, objective=functions[0], extra_constraints=extra)
        runs.append(run)
        if run.success:
            xs.append(run.x)
            scores.append(_eval_objectives(functions, run.x, problem.strip(run.x))[0])
            prev_x = run.x
    if not scores:
        return Tradeoff(np.empty((0, len(start))), np.empty((0, len(functions))), tuple(runs))
    y = np.asarray(scores).reshape(-1, len(functions))
    keep = nondominated(y)
    return Tradeoff(np.asarray(xs).reshape(-1, len(start))[keep], y[keep], tuple(runs))


def nsga2(
    evaluate_fn,
    bounds,
    *,
    pop_size: int = 40,
    n_gen: int = 40,
    seed: int = 0,
) -> Tradeoff:
    """Pure-NumPy constraint-dominated NSGA-II optimizer.

    ``evaluate_fn(x)`` returns either ``objectives`` or ``(objectives, violation)``
    where ``violation >= 0`` measures total constraint violation (0 means feasible).
    """
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    dim = len(lo)
    rng = np.random.default_rng(seed)
    pop = lo + rng.random((pop_size, dim)) * (hi - lo)

    def _eval(x):
        out = evaluate_fn(x)
        if isinstance(out, tuple) and len(out) == 2 and np.ndim(out[1]) == 0:
            return np.asarray(out[0], dtype=float), max(float(out[1]), 0.0)
        return np.asarray(out, dtype=float), 0.0

    def _eval_pop(P):
        vals, viols = zip(*(_eval(row) for row in P), strict=True)
        return np.vstack(vals), np.asarray(viols, dtype=float)

    def _select(P, F, V, k):
        # Feasibility-first sorting using penalized objective rank.
        feas = np.flatnonzero(V <= 1e-12)
        infeas = np.flatnonzero(V > 1e-12)
        chosen: list[int] = []
        if len(feas):
            fronts = fast_nondominated_sort(F[feas])
            for fr in fronts:
                global_fr = feas[fr]
                if len(chosen) + len(global_fr) <= k:
                    chosen.extend(global_fr.tolist())
                else:
                    cd = crowding_distance(F[global_fr])
                    order = np.argsort(-cd)
                    need = k - len(chosen)
                    chosen.extend(global_fr[order[:need]].tolist())
                    break
        if len(chosen) < k and len(infeas):
            order = infeas[np.argsort(V[infeas])]
            chosen.extend(order[: k - len(chosen)].tolist())
        return P[chosen], F[chosen], V[chosen]

    vals, viols = _eval_pop(pop)
    for _ in range(n_gen):
        # Tournament selection + blend crossover + Gaussian mutation.
        idx_a = rng.integers(0, pop_size, size=pop_size)
        idx_b = rng.integers(0, pop_size, size=pop_size)
        parents = np.where(
            (viols[idx_a] < viols[idx_b])[:, None], pop[idx_a], pop[idx_b]
        )
        alpha = rng.random((pop_size, dim))
        partner = parents[rng.permutation(pop_size)]
        children = alpha * parents + (1.0 - alpha) * partner
        mutate = rng.random((pop_size, dim)) < (1.0 / max(dim, 1))
        noise = rng.normal(scale=0.12 * (hi - lo), size=(pop_size, dim))
        children = np.clip(np.where(mutate, children + noise, children), lo, hi)
        c_vals, c_viols = _eval_pop(children)
        pop, vals, viols = _select(
            np.vstack([pop, children]),
            np.vstack([vals, c_vals]),
            np.r_[viols, c_viols],
            pop_size,
        )

    feas = np.flatnonzero(viols <= 1e-12)
    if not len(feas):
        best = int(np.argmin(viols))
        return Tradeoff(pop[best : best + 1], vals[best : best + 1], ())
    keep = nondominated(vals[feas])
    return Tradeoff(pop[feas][keep], vals[feas][keep], ())
