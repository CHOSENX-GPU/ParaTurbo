# SPDX-License-Identifier: MIT
"""Loopback viewer for installed examples or one explicitly selected catalog."""

import base64
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from paraturbo._data import data_path
from paraturbo.cagd import Solid
from paraturbo.cases import Catalog
from paraturbo.constraints.interference import passage_throat
from paraturbo.design.functionals import curvature_smoothness_functional
from paraturbo.design.parametric import Design, Variable
from paraturbo.export.step import write_step
from paraturbo.optimization import Problem, nondominated, sample_lhs
from paraturbo.optimization.surrogate import KrigingModel, RBFModel


def _loss(surface, reference):
    """Mean squared displacement in mm², differentiated in normalized design order."""
    delta = surface.xyz - reference
    scale = 1e6 / (delta.size // 3)
    return float(scale * np.sum(delta**2)), surface.vjp(2 * scale * delta)


def _bending(v, surface):
    # Use mm² for both objectives, including the constraint Jacobian.
    value, gradient = curvature_smoothness_functional(v, surface)
    return 1e6 * value, 1e6 * gradient



def _chord_curvature(xyz):
    """Discrete chordwise curvature [m⁻¹] on a (span, side, chord, 3) grid."""
    d1 = np.gradient(xyz, axis=2)
    d2 = np.gradient(d1, axis=2)
    speed = np.linalg.norm(d1, axis=-1)
    num = np.linalg.norm(np.cross(d1, d2, axis=-1), axis=-1)
    return num / np.maximum(speed**3, 1e-18)


def _wall_points(segs):
    pts = np.vstack([s.points for s in segs])
    step = max(1, len(pts) // 180)
    return pts[::step].tolist()


class Viewer:
    """Keep the catalog and bounded geometry caches local to the application."""

    def __init__(self, root=None, *, machines=None):
        self.catalog = Catalog(root) if machines is None else machines
        self.machine = (lru_cache(maxsize=4)(self.catalog.read) if machines is None
                        else machines.__getitem__)
        self.strip = lru_cache(maxsize=8)(self._strip)

    def _strip(self, name, row, body):
        design = Design.standard(self.machine(name), row=row, body=body)
        return design.physical(span=13, chord=33)

    def _custom_strip(self, m, payload):
        row = int(payload.get("row", 0))
        body = int(payload.get("body", 0))
        terms = payload.get("terms")
        if not terms:
            return Design.standard(m, row=row, body=body).physical(span=13, chord=33)
        vars_list = [
            Variable(
                str(t["name"]),
                str(t["kind"]),
                float(t["scale"]),
                tuple(float(v) for v in t.get("span", [1.0])),
                peak=float(t.get("peak", 0.4)),
                pivot=float(t.get("pivot", 0.5)),
                side=str(t.get("side", "both")),
                span_basis=str(t.get("span_basis", "bernstein")),
                span_window=tuple(float(v) for v in t.get("span_window", [0.0, 1.0])),
            )
            for t in terms
        ]
        combine = str(payload.get("combine", "sequence"))
        fixed = {str(k): float(v) for k, v in (payload.get("fixed") or {}).items()}
        r_obj = m.row(row)
        b_obj = r_obj.body(body)
        key = f"{r_obj.id}/{b_obj.id}"
        bindings = {key: vars_list}
        if payload.get("couple_all_rotors"):
            for r in m.rows:
                if r.rpm and r.id != r_obj.id:
                    bindings[f"{r.id}/{r.body(0).id}"] = vars_list
        design = Design(m, bindings, fixed=fixed or None, combine=combine)
        return design.physical(key=key, span=13, chord=33)

    def evaluate(self, action, payload):
        """Only named inputs can be addressed by a client. No client paths."""
        name = payload["name"]
        if name not in self.catalog:
            raise ValueError("Unknown case")
        m = self.machine(name)
        if action == "/rows":
            return [[r.id, [b.id for b in r.bodies]] for r in m.rows]
        if action == "/machine_info":
            return {
                "id": m.id,
                "walls": [_wall_points(m.hub), _wall_points(m.shroud)],
                "rows": [
                    {
                        "id": r.id,
                        "periodicity": r.periodicity,
                        "rpm": r.rpm,
                        "motion_source": r.motion_source,
                        "bodies": [b.id for b in r.bodies],
                    }
                    for r in m.rows
                ],
            }
        row, body = int(payload["row"]), int(payload["body"])
        if action == "/compile_custom":
            f = self._custom_strip(m, payload)
            x = f.design.vector(payload.get("x", f.design.pack().tolist()))
            siblings = [
                (b.id, self.strip(name, row, j).baseline, m.rows[row].periodicity)
                for j, b in enumerate(m.rows[row].bodies) if j != body
            ]
            check = f.check(x, neighbors=siblings)
            a = check.surface
            return {
                "contact": bool(check.contacts),
                "maximum": float(1000 * np.linalg.norm(a.xyz - a.baseline, axis=-1).max()),
                "names": list(f.design.names),
                "xyz": a.xyz.tolist(),
                "base": a.baseline.tolist(),
                "variables": f.design.describe_variables(),
                "mse": _loss(a, a.baseline)[0],
            }
        if action in ("/verified", "/export_step", "/save") and payload.get("terms"):
            f = self._custom_strip(m, payload)
        else:
            f = self.strip(name, row, body)
        d = f.design
        x = d.vector(payload["x"])
        lo, hi = d.limits
        if not np.isfinite(x).all() or np.any(x < lo) or np.any(x > hi):
            raise ValueError("Amplitude outside design bounds")
        if action == "/save":
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "design.json"
                d.save(path, x)
                return json.loads(path.read_text(encoding="utf8"))
        if action == "/preview":
            return dict(xyz=f.coordinates(x).tolist())
        if action == "/verify_gradient":
            h = float(payload.get("step", 1e-4))
            sample_a = f(x)
            val0, g_an = _loss(sample_a, sample_a.baseline)
            rows_fd = []
            max_err = 0.0
            for i, vname in enumerate(d.names):
                e = np.zeros_like(x)
                e[i] = min(h, float(hi[i] - x[i]), float(x[i] - lo[i]))
                if e[i] <= 0:
                    continue
                vp = _loss(f(x + e), sample_a.baseline)[0]
                vm = _loss(f(x - e), sample_a.baseline)[0]
                g_fd = (vp - vm) / (2.0 * e[i])
                err = abs(float(g_an[i]) - float(g_fd))
                max_err = max(max_err, err)
                rows_fd.append(
                    {
                        "name": vname,
                        "analytic": float(g_an[i]),
                        "fd": float(g_fd),
                        "abs_err": float(err),
                    }
                )
            return {"step": h, "value": val0, "max_abs_err": max_err, "entries": rows_fd}
        if action == "/solve":
            minimum = float(payload["minimum"])
            if not 0 < minimum <= 1:
                raise ValueError("Expected a lower bound in (0, 1]")
            fixed = payload.get("fixed") or {}
            active_f = f
            active_x = x
            if fixed:
                df = d.freeze(**{str(k): float(v) for k, v in fixed.items()})
                active_f = df.physical(span=13, chord=33)
                active_x = df.pack(
                    **{k: float(x[i]) for i, k in enumerate(d.names) if k in df.names}
                )
            problem = Problem(active_f, active_x, area_min=minimum, thickness_min=minimum)
            start = np.zeros_like(active_x)
            if payload.get("objective") == "shape":
                target = active_f(active_x).xyz
                result = problem.solve(start, objective=lambda _, s: _loss(s, target))
            elif payload.get("objective") == "smooth":
                result = problem.solve(start, objective=_bending)
            else:
                result = problem.solve(start)
            full_x = x.copy() if fixed else result.x.copy()
            if fixed:
                for i, vname in enumerate(active_f.design.names):
                    full_x[list(d.names).index(vname)] = float(result.x[i])
            return dict(x=full_x.tolist(), history=result.history, success=bool(result.success))
        if action == "/pareto":
            minimum = float(payload.get("minimum", 0.9))
            n_pts = max(3, min(int(payload.get("n_points", 5)), 9))
            problem = Problem(f, x, area_min=minimum, thickness_min=minimum)
            target_xyz = f(x).xyz
            def shape(_v, surface):
                return _loss(surface, target_xyz)

            anchor = problem.solve(x, objective=shape)
            smooth = problem.solve(x, objective=_bending)
            if not anchor.success or not smooth.success:
                raise ValueError("No converged endpoints. Check the area and thickness limits.")
            low = _bending(smooth.x, f(smooth.x))[0]
            high = _bending(anchor.x, f(anchor.x))[0]
            candidates = [smooth.x, anchor.x]
            start = smooth.x
            for limit in np.linspace(low, high, n_pts)[1:-1]:
                def constraint(v, surface, bound=limit):
                    value, grad = _bending(v, surface)
                    return bound - value, -grad

                solution = problem.solve(start, objective=shape,
                                         extra_constraints=[{"fun": constraint}])
                if solution.success and constraint(solution.x, f(solution.x))[0] >= -1e-10:
                    start = solution.x
                    candidates.append(start)
            values, designs = [], []
            for point in candidates:
                surface = f(point)
                pair = [shape(point, surface)[0], _bending(point, surface)[0]]
                if pair not in values:
                    values.append(pair)
                    designs.append(point)
            idx = np.flatnonzero(nondominated(values))
            idx = idx[np.argsort(np.asarray(values)[idx, 0])]
            return {
                "x": np.asarray(designs)[idx].tolist(),
                "values": np.asarray(values)[idx].tolist(),
                "labels": ["Shape MSE [mm²]", "Bending energy [mm²]"],
            }
        if action == "/surrogate":
            n_samp = max(12, min(int(payload.get("n_samples", 14)), 24))
            kind = str(payload.get("model", "rbf"))
            axes = payload.get("axes", list(range(len(x))))
            if len(set(axes)) != len(axes) or not axes or not set(axes) <= set(range(len(x))):
                raise ValueError("Select distinct design variables.")

            def expand(point):
                full = x.copy()
                full[axes] = point
                return full

            lo_b, hi_b = (a[axes] for a in d.limits)
            Xs = sample_lhs((lo_b, hi_b), n_samp, seed=42)
            target_xyz = f(x).xyz
            ys = np.array([_loss(f(expand(pt)), target_xyz)[0] for pt in Xs], dtype=float)
            if kind == "kriging":
                mdl = KrigingModel(Xs, ys, optimize_hyperparams=False)
                rmse = mdl.loo_rmse
            else:
                mdl = RBFModel(Xs, ys)
                rmse = mdl.loo_rmse
            from scipy.optimize import minimize

            def prediction(point):
                if kind == "kriging":
                    mean, _, grad, _ = mdl.predict_with_grad(point)
                    return mean, grad
                return mdl.value_and_gradient(point)

            # Optimize the inexpensive model, then evaluate the actual surface.
            runs = [minimize(prediction, Xs[i], jac=True, method="L-BFGS-B",
                             bounds=list(zip(lo_b, hi_b, strict=True)))
                    for i in np.argsort(ys)[:3]]
            proposals = [r for r in runs if r.success and np.isfinite(r.fun)]
            if not proposals:
                raise ValueError("Surrogate minimization did not converge.")
            candidate = min(proposals, key=lambda r: r.fun)
            actual = _loss(f(expand(candidate.x)), target_xyz)[0]
            return {
                "model": kind,
                "predicted": float(candidate.fun),
                "actual": actual,
                "candidate": expand(candidate.x).tolist(),
                "n_samples": n_samp,
                "loo_rmse": None if rmse is None else float(rmse),
                "values": ys.tolist(),
                "best_value": float(np.min(ys)),
                "best_x": expand(Xs[int(np.argmin(ys))]).tolist(),
            }
        if action == "/export_step":
            skin = f(x).skin()
            solid = Solid.approximate(skin, end_cap="cylindrical")
            with tempfile.TemporaryDirectory() as folder:
                p = write_step(solid, Path(folder) / "blade.step", overwrite=True)
                raw = p.read_bytes()
            return {
                "file": base64.b64encode(raw).decode(),
                "error_m": float(solid.error_m),
                "volume_m3": float(solid.volume()),
                "sample_count": int(solid.sample_count),
            }
        others = [
            (b.id, self.strip(name, row, j).baseline, m.rows[row].periodicity)
            for j, b in enumerate(m.rows[row].bodies)
            if j != body
        ]
        if action in ("/export", "/verified"):
            if f.check(x, neighbors=others).contacts:
                raise ValueError("Sampled contact detected")
            from paraturbo.export.sections import export_physical

            with tempfile.TemporaryDirectory() as folder:
                report = export_physical(
                    f, x, Path(folder) / "blade.geomTurbo", gap_tolerance_m=0.5e-6
                )
                raw = report.path.read_bytes()
                if action == "/verified":
                    return dict(
                        file=base64.b64encode(raw).decode(),
                        gap=report.gap_error_m,
                        error=report.max_error_m,
                        chord=report.chord_nodes,
                    )
                return raw
        if action != "/sample":
            raise ValueError("Unknown operation")
        q = f.check(x, neighbors=others)
        a = q.surface
        value, gradient = _loss(a, a.baseline)
        curv = _chord_curvature(a.xyz)
        sens_idx = int(payload.get("sens_index", 0)) % max(len(d.names), 1)
        sens_norm = np.linalg.norm(a.jacobian[..., sens_idx], axis=-1)
        throat = (
            passage_throat(a, f.periodicity) if f.periodicity > 1 else None
        )
        t_idx = q.margins["thickness"].index
        t_pt = (
            a.xyz[t_idx[0], 0, min(t_idx[1], a.xyz.shape[2] - 1)].tolist()
            if len(t_idx) >= 2
            else None
        )
        witnesses = {
            "thickness": t_pt,
            "pitch": None if q.pitch is None or q.pitch.points is None else q.pitch.points.tolist(),
        }
        return dict(
            mse=value,
            gradient=gradient.tolist(),
            variables=d.names,
            smooth={k: float(q.margins[k].smooth) for k in ("area", "thickness")},
            gradients={k: q.margins[k].gradient.tolist() for k in ("area", "thickness")},
            pitch=None if q.pitch is None else float(q.pitch.distance_m),
            siblings={k: v.tolist() for k, v, _ in others},
            xyz=a.xyz.tolist(),
            base=a.baseline.tolist(),
            gap=float(f.audit_gap(a.skin()).max()),
            gap_profile=[float(v) for v in np.max(np.abs(q.probe_error_m), axis=(0, 1))],
            curvature=curv.tolist(),
            sensitivity=sens_norm.tolist(),
            sens_variable=d.names[sens_idx],
            throat_m=None if throat is None else float(throat.min_opening_m),
            throat_area_m2=None if throat is None else float(throat.area_m2),
            witnesses=witnesses,
            verification_status=q.verification_status,
            minimum={k: float(v.minimum) for k, v in q.margins.items()},
            contact=bool(q.contacts),
            template=True,
        )


def create_server(root=None, port=0):
    """Bind to IPv4 loopback. Use port zero to let the OS choose a port."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    app = Viewer(root)
    public = Viewer() if root else app
    folder = data_path("rotor67/geometry.toml").parent.parent
    index = folder.parent / "ParaTurbo.html"
    if not index.is_file():
        index = folder / "ParaTurbo.html"
    # Serve the unified ParaTurbo interface for both bundled and custom catalogs.
    page = index.read_bytes()
    assets = {}
    if not root:
        for name in public.catalog:
            for path in (folder / name).glob("*.csv"):
                assets[f"/{name}/{path.name}"] = path
        examples = folder.parent / "examples"
        for path in examples.rglob("*.ipynb"):
            assets["/examples/" + path.relative_to(examples).as_posix()] = path

    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            host = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin", "http://" + host)
            return self.headers.get("Host") == host and origin == "http://" + host

        def reply(self, value, kind="application/json", code=200):
            if not isinstance(value, bytes):
                value = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            if self.path in assets:
                name = assets[self.path].name
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(value)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(value)

        def do_GET(self):
            if self.path == "/favicon.ico":
                return self.reply(b"", "image/x-icon", 204)
            if (
                self.path == "/ready.png"
                and not root
                and self.headers.get("Host") == (f"127.0.0.1:{self.server.server_port}")
            ):
                marker = (
                    b"iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAFElEQVR4"
                    b"nGNUj5nIAAZMEIqBgQEAEzoBGA/KKssAAAAASUVORK5CYII="
                )
                return self.reply(base64.b64decode(marker), "image/png")
            if not self.allowed():
                return self.send_error(403)
            if self.path in assets:
                path = assets[self.path]
                kind = "text/csv" if path.suffix == ".csv" else "application/x-ipynb+json"
                return self.reply(path.read_bytes(), kind)
            if self.path.partition("?")[0] == "/":
                return self.reply(page, "text/html; charset=utf-8")
            if self.path == "/library":
                return self.reply(
                    {"public": list(public.catalog), "local": list(app.catalog) if root else []}
                )
            if self.path == "/cases":
                return self.reply(list(app.catalog))
            self.send_error(404)

        def do_POST(self):
            if not self.allowed() or self.headers.get_content_type() != "application/json":
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 65536:
                    return self.send_error(413)
                payload = json.loads(self.rfile.read(n))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                viewer = public if payload.get("library") == "public" else app
                result = viewer.evaluate(self.path, payload)
                if isinstance(result, bytes):
                    return self.reply(result, "application/octet-stream")
                self.reply(result)
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                RuntimeError,
                ArithmeticError,
                OSError,
            ) as exc:
                self.reply({"error": str(exc)}, code=400)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def launch(args):
    """Open one local browser workspace and serve until interrupted."""
    import errno

    try:
        listener = create_server(args.catalog, args.port)
    except OSError as exc:
        if not args.port or exc.errno not in (errno.EADDRINUSE, 10048):
            raise
        listener = create_server(args.catalog, 0)
    with listener as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            import webbrowser

            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
