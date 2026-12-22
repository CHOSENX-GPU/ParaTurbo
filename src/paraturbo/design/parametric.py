# SPDX-License-Identifier: MIT
"""Differentiable reference-frame blade edits on immutable assemblies."""

from __future__ import annotations

import html as _html
from copy import copy
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType

import numpy as np

from paraturbo import cagd
from paraturbo.cagd.controls import evaluate_basis, hicks_henne
from paraturbo.core.results import _read_record, _save_record
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.machine import Machine
from paraturbo.geometry.sectional import _fingerprint


@dataclass(frozen=True)
class Variable:
    """One reference-chart contribution. Repeated names share one amplitude.

    Parameters
    ----------
    name, kind : str
        Parameter identifier and operation, e.g. sweep, lean, thickness or twist.
    scale : float
        Signed fraction of local chord for translations, radians for twist and
        FFD, relative change for pitchwise thickness or bump.
    span : tuple
        Bernstein coefficients from hub to tip.
    peak, pivot : float
        Chord fractions for the bump peak and the twist axis.
    side : str
        Thickness side, either both, pressure or suction.
    bounds : tuple
        Bounds on the dimensionless amplitude.

    Examples
    --------
    >>> import paraturbo as pt
    >>> pt.Variable("tip", "sweep", -0.01, (0, 0, 1)).law(0.5)
    0.25
    """

    name: str
    kind: str
    scale: float
    span: tuple = (1.0,)
    peak: float = 0.4
    pivot: float = 0.5
    side: str = "both"
    bounds: tuple = (-1.0, 1.0)
    span_basis: str = "bernstein"
    chord_law: tuple | None = None
    chord_basis: str = "hicks_henne"
    cst_exponents: tuple = (0.5, 1.0)
    span_window: tuple = (0.0, 1.0)
    chord_window: tuple = (0.0, 1.0)
    mode_field: tuple | np.ndarray | None = None

    def _is_extended(self) -> bool:
        return (
            self.span_basis != "bernstein"
            or self.chord_law is not None
            or self.chord_basis != "hicks_henne"
            or self.cst_exponents != (0.5, 1.0)
            or self.span_window != (0.0, 1.0)
            or self.chord_window != (0.0, 1.0)
            or self.mode_field is not None
            or self.kind
            in (
                "axial_shift",
                "azimuth_shift",
                "chord",
                "inlet_angle",
                "outlet_angle",
                "max_thickness_pos",
                "le_radius",
                "te_thickness",
                "wedge",
                "mode",
            )
        )

    def __post_init__(self):
        """Normalize coefficient and bound sequences."""
        if not self.name.isidentifier() or not np.isfinite(self.scale) or self.scale == 0:
            raise SettingsError("Invalid variable name or scale")
        for k in ("span", "bounds", "cst_exponents", "span_window", "chord_window"):
            v = np.asarray(getattr(self, k))
            if v.ndim != 1 or not v.size or v.dtype.kind not in "fiu" or not np.isfinite(v).all():
                raise SettingsError(k)
            object.__setattr__(self, k, tuple(map(float, v)))
        if self.chord_law is not None and not callable(self.chord_law):
            v = np.asarray(self.chord_law)
            if v.ndim != 1 or not v.size or v.dtype.kind not in "fiu" or not np.isfinite(v).all():
                raise SettingsError("Invalid chord_law")
            object.__setattr__(self, "chord_law", tuple(map(float, v)))
        if self.mode_field is not None:
            mf = np.asarray(self.mode_field, dtype=float)
            if mf.ndim != 3 or mf.shape[-1] != 3 or not np.isfinite(mf).all():
                raise SettingsError("mode_field must have finite shape (n_span, n_chord, 3)")
            mf.setflags(write=False)
            object.__setattr__(self, "mode_field", mf)
        if (
            len(self.bounds) != 2
            or not self.bounds[0] <= 0 <= self.bounds[1]
            or self.bounds[0] >= self.bounds[1]
        ):
            raise SettingsError("Bounds must include zero")
        if not 0 < self.peak < 1 or not 0 <= self.pivot <= 1:
            raise SettingsError("Invalid peak or pivot")
        if len(self.span_window) != 2 or not (
            0.0 <= self.span_window[0] < self.span_window[1] <= 1.0
        ):
            raise SettingsError("Invalid span_window")
        if len(self.chord_window) != 2 or not (
            0.0 <= self.chord_window[0] < self.chord_window[1] <= 1.0
        ):
            raise SettingsError("Invalid chord_window")
        if self.kind != "thickness" and self.kind != "bump" and self.side != "both":
            raise SettingsError("Only thickness or bump accepts a side")
        peak_kinds = ("camber", "bump", "inlet_angle", "outlet_angle", "wedge")
        if self.peak != 0.4 and self.kind not in peak_kinds:
            raise SettingsError("Peak only for camber, bump, metal-angle or wedge")
        if self.pivot != 0.5 and self.kind not in ("twist", "chord"):
            raise SettingsError("Pivot only for twist or chord")

    def __eq__(self, other):
        """Compare Variable instances safely even when carrying numpy mode fields."""
        if not isinstance(other, Variable):
            return NotImplemented
        for k in (
            "name", "kind", "scale", "span", "peak", "pivot", "side", "bounds",
            "span_basis", "chord_law", "chord_basis", "cst_exponents",
            "span_window", "chord_window",
        ):
            if getattr(self, k) != getattr(other, k):
                return False
        a, b = self.mode_field, other.mode_field
        if a is None or b is None:
            return a is b
        return a.shape == b.shape and np.array_equal(a, b)

    def __hash__(self):
        """Hash Variable including optional mode field bytes."""
        mf_key = (
            None if self.mode_field is None else (self.mode_field.shape, self.mode_field.tobytes())
        )
        return hash((
            self.name, self.kind, self.scale, self.span, self.peak, self.pivot, self.side,
            self.bounds, self.span_basis, self.chord_law, self.chord_basis,
            self.cst_exponents, self.span_window, self.chord_window, mf_key,
        ))

    def law(self, s):
        """Evaluate the span distribution law at Greville stations."""
        val = evaluate_basis(
            self.span,
            s,
            basis=self.span_basis,
            cst_exponents=self.cst_exponents,
            window=self.span_window,
        )
        return float(val) if np.isscalar(s) else val

    def _chord_profile(self, u):
        """Evaluate optional chordwise distribution or localized window."""
        if self.chord_law is not None:
            return evaluate_basis(
                self.chord_law,
                u,
                basis=self.chord_basis,
                cst_exponents=self.cst_exponents,
                window=self.chord_window,
            )
        if self.chord_window != (0.0, 1.0):
            return evaluate_basis((1.0,), u, basis="bernstein", window=self.chord_window)
        return 1.0

    def angles(self, net):
        """Return distinct twist rates at the span poles."""
        return np.unique(self.scale * self.law(net.s)).tolist()

    def field(self, net):
        """Build unit increments in the reference cylindrical chart."""
        u = net.u
        a = self.scale * self.law(net.s)
        cw = self._chord_profile(u)
        t = self.kind
        if t == "sweep":
            return [net.translate(sweep=a * net.chord * cw)]
        if t == "lean":
            return [net.translate(lean=a * net.chord / net.reference_radius * cw)]
        if t == "cross":
            return [net.translate(transverse=a * net.chord * cw)]
        if t == "axial_shift":
            dz = np.broadcast_to(a * cw, net.poles.shape[:-1])
            out = np.zeros_like(net.poles)
            out[..., 0] = dz
            return [out]
        if t == "azimuth_shift":
            return [net.translate(lean=a * cw)]
        if t == "chord":
            return [net.scale_chord(a, pivot=self.pivot)]
        if t == "twist":
            plus, minus = (net.twist(v, pivot=self.pivot) for v in (np.pi / 2, -np.pi / 2))
            A, B = (plus - minus) / 2, (plus + minus) / 2
            return [
                np.where((a == angle)[..., None], f, 0.0)
                for angle in self.angles(net)
                if angle != 0
                for f in (A, B)
            ]
        if t == "thickness":
            return [net.thickness(a * cw, side=self.side)]
        if t == "bump":
            w = self._chord_profile(u) if self.chord_law is not None else hicks_henne(u, self.peak)
            return [net.thickness(a * w, side=self.side)]
        if t == "camber":
            w = self._chord_profile(u) if self.chord_law is not None else hicks_henne(u, self.peak)
            return [net.translate(lean=a * net.chord / net.reference_radius * w)]
        if t == "inlet_angle":
            return [net.metal_angle(a, end="leading", extent=self.peak)]
        if t == "outlet_angle":
            return [net.metal_angle(a, end="trailing", extent=self.peak)]
        if t == "max_thickness_pos":
            return [net.shift_thickness_peak(a)]
        if t == "le_radius":
            return [net.le_radius(a)]
        if t == "te_thickness":
            return [net.te_thickness(a)]
        if t == "wedge":
            return [net.wedge(a, extent=self.peak)]
        if t in ("leading", "trailing"):
            w = ((1 - u) ** 4 if t == "leading" else u**4) * cw
            return [net.translate(sweep=a * net.chord * w)]
        if t == "ffd":
            cage = np.zeros((max(2, len(self.span)), 4, 3))
            cage[:, 2, 2] = self.scale * np.array(self.span)
            return [net.lattice(cage, domain="chord")]
        if t == "mode":
            if self.mode_field is None or self.mode_field.shape != net.poles.shape:
                raise SettingsError("mode_field shape must match blade control net.")
            return [self.scale * self.mode_field]
        raise SettingsError("Unknown operator: " + t)


def standard():
    """Return the reference sweep, lean, twist and shape variables."""
    return (
        Variable("sweep", "sweep", -0.01, (0, 0, 1)),
        Variable("lean", "lean", 0.008, (0, 2, 0)),
        Variable("twist", "twist", np.deg2rad(1.0)),
        Variable("thickness", "thickness", 0.04, (0.5, 1)),
        Variable("camber", "camber", 0.003, (0.6, 1), peak=0.38),
        Variable("bump", "bump", 0.05, (1, 0.6), peak=0.68),
        Variable("leading", "leading", -0.003),
        Variable("trailing", "trailing", 0.003, (1, 0.25)),
        Variable("ffd", "ffd", 0.001, (0, 1, 1, 0)),
        Variable("cross", "cross", 0.002, (0, 2, 0)),
    )


def finite(x):
    """Convert finite real amplitudes to double precision."""
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise SettingsError("Use finite real numbers")
    return a.astype(float, copy=False)


def elevate(skin, degree):
    """Elevate a two-pole linear rational span exactly in homogeneous coordinates."""
    a = skin.surface
    if a.span.size != 2 or a.span.degree != 1 or degree <= 1:
        return skin
    t = np.linspace(0, 1, degree + 1)[:, None]
    w = (1 - t) * a.weights[0] + t * a.weights[1]
    h = a.control * a.weights[..., None]
    p = ((1 - t[..., None]) * h[0] + t[..., None] * h[1]) / w[..., None]
    span = type(a.span)(np.repeat([0.0, 1.0], degree + 1), degree)
    return replace(skin, surface=replace(a, span=span, control=p, weights=w))


class Design:
    """Bind named reference-frame edits to a sectional Machine.

    Parameters
    ----------
    machine : Machine
        Immutable reference assembly.
    bindings : mapping
        Row/body IDs mapped to sequences of Variable objects. Repeated
        names tie amplitudes across terms and across blade families.
    combine : str
        Legacy bindings add reference fields. Design.on defaults to sequence.
    fixed : mapping, optional
        Hold these amplitudes constant during evaluation and differentiation.

    Examples
    --------
    >>> import paraturbo as pt
    >>> m = pt.read_machine(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> d = pt.Design.standard(m)
    >>> d(d.pack()) is m
    True
    """

    def __init__(self, machine: Machine, bindings, *, fixed=None, combine="add", links=None):
        """Compile the selected fields once per blade."""
        if combine not in ("add", "sequence"):
            raise SettingsError("Choose sequence or add")
        self.combine = combine
        self.machine = machine

        self.parts = {}
        self.bounds = {}
        self.bindings = {}
        layouts = {}
        for key, terms in bindings.items():
            row, body = key.split("/")
            ri = machine.rows.index(machine.row(row))
            bi = machine.rows[ri].bodies.index(machine.rows[ri].body(body))
            ref = machine.rows[ri].bodies[bi]
            skin = cagd.Skin.fit(ref)
            terms = tuple(terms)
            if not terms or len(set(terms)) != len(terms):
                raise SettingsError("Empty or duplicate term")
            skin = elevate(skin, max(3, max(len(v.span) - 1 for v in terms)))
            net = cagd.Net(skin)
            fields = []
            layouts[key] = []
            for v in terms:
                if self.bounds.setdefault(v.name, v.bounds) != v.bounds:
                    raise SettingsError("Inconsistent shared bounds")
                if combine == "sequence" and v.kind == "twist":
                    contrib = [net.twist(v.scale * v.law(net.s), pivot=v.pivot)]
                else:
                    contrib = v.field(net)
                if combine == "add":
                    if v.kind == "twist":
                        for rate in v.angles(net):
                            if rate:
                                layouts[key].extend(((v.name, rate), (v.name, 0.0)))
                    else:
                        layouts[key].append((v.name, 0.0))
                if not any(np.any(f) for f in contrib):
                    raise SettingsError(f"Inactive field: {v.name}")
                fields.extend(contrib)
            self.parts[key] = (ri, bi, cagd.Modes(skin, fields))
            self.bindings[key] = terms
        self._layouts = MappingProxyType({key: tuple(entries) for key, entries in layouts.items()})
        for attr in ("bindings", "bounds", "parts"):
            setattr(self, attr, MappingProxyType(getattr(self, attr)))
        self._bind(fixed, links)

    def _bind(self, fixed, links=None):
        """Reindex amplitudes and proportional links without modifying control nets."""
        self.fixed = dict(fixed or {})
        raw_links = dict(links or {})
        if not self.parts or self.fixed.keys() - self.bounds.keys():
            raise SettingsError("Unknown frozen variable or no target")
        for k, z in self.fixed.items():
            lo, hi = self.bounds[k]
            if finite(z).ndim or not lo <= z <= hi:
                raise SettingsError("Frozen value outside bounds")
            self.fixed[k] = float(z)
        parsed_links = {}
        for dep, spec in raw_links.items():
            if dep not in self.bounds or dep in self.fixed:
                raise SettingsError(f"Invalid linked dependent variable: {dep}")
            if len(spec) == 2:
                master, ratio = spec
                offset = 0.0
            elif len(spec) == 3:
                master, ratio, offset = spec
            else:
                raise SettingsError("Link spec must be (master, ratio[, offset]).")
            if master not in self.bounds or master == dep or master in raw_links:
                raise SettingsError(f"Invalid or chained link master: {master}")
            if not (np.isfinite(ratio) and np.isfinite(offset)):
                raise SettingsError("Link ratio and offset must be finite.")
            parsed_links[dep] = (str(master), float(ratio), float(offset))
        self.links = MappingProxyType(parsed_links)
        self.names = tuple(k for k in self.bounds if k not in self.fixed and k not in self.links)
        if not self.names:
            raise SettingsError("At least one free amplitude required")

        free_idx = {name: i for i, name in enumerate(self.names)}
        self._all_names = (*self.names, *self.fixed, *self.links)
        indices = {name: i for i, name in enumerate(self._all_names)}
        self._maps = {}
        for key, entries in self._layouts.items():
            if not entries:
                continue
            columns = np.array([indices[name] for name, _ in entries])
            rates = np.array([rate for _, rate in entries])
            pairs = np.flatnonzero(rates)
            # Build linear map from free variables to all variables (including links).
            link_mat = np.zeros((len(entries), len(self.names)))
            for row_i, (name, _) in enumerate(entries):
                if name in free_idx:
                    link_mat[row_i, free_idx[name]] = 1.0
                elif name in self.links:
                    master, ratio, _ = self.links[name]
                    if master in free_idx:
                        link_mat[row_i, free_idx[master]] = ratio
            self._maps[key] = (columns, pairs, rates[pairs], link_mat)

        self.fixed = MappingProxyType(self.fixed)
        self._maps = MappingProxyType(self._maps)

    def link(self, dependent: str, master: str, ratio: float = 1.0, offset: float = 0.0):
        """Return a design with ``dependent = offset + ratio * master``."""
        design = copy(self)
        updated = dict(self.links)
        updated[dependent] = (master, float(ratio), float(offset))
        design._bind(self.fixed, updated)
        return design

    def freeze(self, **kw):
        """Return a design with fixed named variables."""
        design = copy(self)
        new_links = {k: v for k, v in self.links.items() if k not in kw}
        design._bind(self.fixed | kw, new_links)
        return design

    def _has_extended_spec(self) -> bool:
        return bool(self.links) or any(
            v._is_extended() for vs in self.bindings.values() for v in vs
        )

    def spec(self):
        """Return a versioned recipe bound to the input fingerprint."""
        def _dump(v):
            d = asdict(v)
            if not v._is_extended():
                for extra in (
                    "span_basis", "chord_law", "chord_basis", "cst_exponents",
                    "span_window", "chord_window", "mode_field",
                ):
                    d.pop(extra, None)
            elif d.get("mode_field") is not None:
                d["mode_field"] = np.asarray(d["mode_field"], dtype=float).tolist()
            return d

        ext = self._has_extended_spec()
        payload = dict(
            schema=(
                "p4/2"
                if ext and self.combine == "add"
                else "sequence/2"
                if ext
                else "p4/1"
                if self.combine == "add"
                else "sequence/1"
            ),
            source=_fingerprint(self.machine),
            case=self.machine.id,
            bindings={k: [_dump(v) for v in vs] for k, vs in self.bindings.items()},
            fixed=dict(self.fixed),
            names=self.names,
            publish=False,
            confidential=True,
        )
        if self.links:
            payload["links"] = {k: list(v) for k, v in self.links.items()}
        return payload

    @classmethod
    def restore(cls, m, spec):
        """Rebuild a recipe on its exact reference assembly."""
        if spec["schema"] not in ("p4/1", "sequence/1", "p4/2", "sequence/2"):
            raise SettingsError("Source or schema mismatch")
        if spec["source"] != _fingerprint(m):
            raise SettingsError("Source or schema mismatch")
        links = {k: tuple(v) for k, v in spec.get("links", {}).items()} or None
        d = cls(
            m,
            {k: [Variable(**t) for t in ts] for k, ts in spec["bindings"].items()},
            fixed=spec["fixed"],
            combine="sequence" if spec["schema"].startswith("sequence/") else "add",
            links=links,
        )
        if d.names != tuple(spec["names"]):
            raise SettingsError("Parameter order changed")
        return d

    def save(self, path, x):
        """Save a portable recipe and amplitudes, without bundling the machine."""
        point = self.vector(x)
        schema = "paraturbo.design/2" if self._has_extended_spec() else "paraturbo.design/1"
        record = dict(
            schema=schema,
            spec=self.spec(),
            x=point.tolist(),
            result=_fingerprint(self(point)),
            publish=False,
            confidential=True,
        )
        return _save_record(path, record)

    @classmethod
    def load(cls, machine, path):
        """Rebuild a design, verify its edited native geometry and return (design, x)."""
        record = _read_record(path, "paraturbo.design/1", "paraturbo.design/2")
        design = cls.restore(machine, record["spec"])
        x = design.vector(record["x"])
        if _fingerprint(design(x)) != record["result"]:
            raise GeometryError("Restored design geometry differs from the saved result.")
        return design, x

    def pack(self, **kw):
        """Pack named amplitudes in design order, defaulting to zero."""
        if kw.keys() - set(self.names):
            raise SettingsError("Unknown or frozen variable")
        return self.vector([kw.get(k, 0.0) for k in self.names])

    @property
    def limits(self):
        """Return lower and upper bounds in optimizer order."""
        return np.array([self.bounds[k] for k in self.names]).T

    def vector(self, x):
        """Validate a single design vector."""
        a = self._batch(x)
        if a.ndim != 1:
            raise SettingsError("Expected one vector in design.names order")
        return a

    def _batch(self, x):
        a = finite(x)
        if not a.size or a.shape[-1:] != (len(self.names),):
            raise SettingsError("Expected (...,p)")
        lo, hi = self.limits
        if np.any((a < lo) | (a > hi)):
            raise SettingsError("Outside design bounds")
        return a

    def _resolve_values(self, x):
        """Map free amplitudes (..., p) into full variable dictionary including links."""
        out = {}
        for i, k in enumerate(self.names):
            out[k] = x[..., i]
        for k, v in self.fixed.items():
            out[k] = np.full(x.shape[:-1], v, dtype=float)
        for dep, (master, ratio, offset) in self.links.items():
            out[dep] = offset + ratio * out[master]
        return out

    def _coordinates(self, key, x, *, derivative=False):
        # The last axis indexes free amplitudes. Each twist contributes two
        # modes per distinct nonzero rate. Frozen terms have no active column.
        columns, pairs, rates, link_mat = self._maps[key]
        if self.fixed or self.links:
            vals = self._resolve_values(x)
            full = np.stack([vals[k] for k in self._all_names], axis=-1)
        else:
            full = x
        c = full[..., columns]
        angles = c[..., pairs] * rates
        c[..., pairs] = np.sin(angles)
        c[..., pairs + 1] = 2 * np.sin(angles / 2) ** 2
        if not derivative:
            return c
        slope = np.ones(len(columns))
        slope[pairs] = np.cos(angles) * rates
        slope[pairs + 1] = np.sin(angles) * rates
        return c, slope[:, None] * link_mat

    def coefficients(self, key, x):
        """Local coordinates and their derivative for geometry and wall sliding."""
        if self.combine != "add":
            raise SettingsError("Sequential edits require a moving tangent basis. Use evaluate().")
        return self._coordinates(key, self.vector(x), derivative=True)

    def _sequence(self, key, x, *, derivative=True):
        """Transport previous displacements and tangent fields in material order."""
        modes = self.parts[key][2]
        net = cagd.Net(modes.skin)
        values = {k: float(v) for k, v in self._resolve_values(x).items()}
        # Slot zero holds displacement. Other slots are its design derivatives.
        state = np.zeros((1 + len(self.names) * derivative, *net.poles.shape))
        free_idx = {k: i for i, k in enumerate(self.names)}
        for term, field in zip(self.bindings[key], modes.fields, strict=True):
            z = values[term.name]
            if term.kind == "twist":
                rate = term.scale * term.law(net.s)
                angle = z * rate
                a, b = net.edges
                arm = state.copy()
                arm[0] += net.poles - (a + term.pivot * (b - a))
                radius = net.reference_radius
                dx = np.sum(arm[..., :2] * net.direction, axis=-1)
                dy = arm[..., 2] * radius
                sn, co = np.sin(angle), np.cos(angle)
                dc = -2 * np.sin(angle / 2) ** 2
                state[..., :2] += (dc * dx - sn * dy)[..., None] * net.direction
                state[..., 2] += (sn * dx + dc * dy) / radius
                field = net.translate(
                    sweep=-rate * (sn * dx[0] + co * dy[0]),
                    lean=rate * (co * dx[0] - sn * dy[0]) / radius,
                )
            elif term.kind == "chord":
                rate = term.scale * term.law(net.s)
                a, b = net.edges
                arm = state.copy()
                arm[0] += net.poles - (a + term.pivot * (b - a))
                dx = np.sum(arm[..., :2] * net.direction, axis=-1)
                dy = arm[..., 2]
                state[..., :2] += (z * rate * dx)[..., None] * net.direction
                state[..., 2] += z * rate * dy
                field = net.translate(sweep=rate * dx[0], lean=rate * dy[0])
            elif term.kind in (
                "thickness", "bump", "le_radius", "te_thickness", "max_thickness_pos"
            ):
                rate = term.scale * term.law(net.s)
                if term.kind == "bump":
                    w = (
                        term._chord_profile(net.u)
                        if term.chord_law is not None
                        else hicks_henne(net.u, term.peak)
                    )
                    rate = rate * w
                elif term.kind == "thickness":
                    rate = rate * term._chord_profile(net.u)
                elif term.kind == "le_radius":
                    m = np.sqrt(np.clip(net.u, 0.0, 1.0)) * (1.0 - net.u) ** 3
                    rate = rate * (m / np.max(np.where(net.u < 1, m, 0.0) + 1e-30))
                elif term.kind == "te_thickness":
                    if not net.skin.has_cap:
                        raise GeometryError("Trailing-edge thickness requires an open TE.")
                    rate = rate * (net.u * net.u * (3.0 - 2.0 * net.u))
                elif term.kind == "max_thickness_pos":
                    m = net.u * (1.0 - net.u) * (1.0 - 2.0 * net.u)
                    rate = rate * (m / max(float(np.max(np.abs(m))), 1e-30))
                poles = state.copy()
                poles[0] += net.poles
                change = net._thickness(poles, rate, term.side)
                state += z * change
                field = change[0]
            else:
                state[0] += z * field
            if derivative:
                if term.name in free_idx:
                    state[1 + free_idx[term.name]] += field
                elif term.name in self.links:
                    master, ratio, _ = self.links[term.name]
                    if master in free_idx:
                        state[1 + free_idx[master]] += ratio * field
        return state

    def normalize(self, x):
        """Map bounded physical amplitudes to [0, 1]."""
        a = self._batch(x)
        lo, hi = self.limits
        return (a - lo) / (hi - lo)

    def denormalize(self, u):
        """Map normalized coordinates [0, 1] back to design amplitudes."""
        a = finite(u)
        if not a.size or a.shape[-1:] != (len(self.names),):
            raise SettingsError("Expected (..., p)")
        lo, hi = self.limits
        return lo + a * (hi - lo)

    def batch(self, X, *, resample=None) -> tuple[Machine, ...]:
        """Evaluate a batch of design vectors into independent immutable Machines."""
        a = self._batch(X)
        return tuple(self.updated(row, resample=resample) for row in a.reshape(-1, len(self.names)))

    def describe_variables(self) -> list[dict]:
        """Return structured metadata for all free, frozen, and linked variables."""
        rows = []
        for name, bnd in self.bounds.items():
            status = (
                "frozen" if name in self.fixed else "linked" if name in self.links else "free"
            )
            entry = {"name": name, "bounds": list(bnd), "status": status}
            if status == "frozen":
                entry["value"] = self.fixed[name]
            elif status == "linked":
                master, ratio, offset = self.links[name]
                entry["link"] = {"master": master, "ratio": ratio, "offset": offset}
            rows.append(entry)
        return rows

    def to_dict(self) -> dict:
        """Return a JSON-serializable summary of this design space."""
        return {
            "machine": self.machine.id,
            "combine": self.combine,
            "targets": list(self.bindings),
            "names": list(self.names),
            "variables": self.describe_variables(),
        }

    def _repr_html_(self) -> str:
        """Compact HTML summary for Jupyter notebooks."""
        items = "".join(
            f"<tr><td><code>{_html.escape(v['name'])}</code></td>"
            f"<td>{_html.escape(v['status'])}</td>"
            f"<td>[{v['bounds'][0]:g}, {v['bounds'][1]:g}]</td></tr>"
            for v in self.describe_variables()
        )
        return (
            f"<div style='font-size:13px'><strong>ParaTurbo Design</strong> "
            f"<code>{_html.escape(self.machine.id)}</code> · combine={self.combine} · "
            f"targets={_html.escape(', '.join(self.bindings))} · free={len(self.names)}"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<thead><tr><th style='text-align:left;padding:2px 8px'>Variable</th>"
            "<th style='text-align:left;padding:2px 8px'>Status</th>"
            "<th style='text-align:left;padding:2px 8px'>Bounds</th></tr></thead>"
            f"<tbody>{items}</tbody></table></div>"
        )

    @classmethod
    def on(cls, machine, *terms, row=0, body=0, combine="sequence", links=None):
        """Apply terms in order on one blade in a fixed material frame."""
        r = machine.row(row)
        return cls(machine, {r.id + "/" + r.body(body).id: terms}, combine=combine, links=links)

    @classmethod
    def standard(cls, machine: Machine, row=0, body=0):
        """Bind the ten reference edits to one row and blade family."""
        return cls.on(machine, *standard(), row=row, body=body, combine="add")

    @classmethod
    def from_pod(cls, machine: Machine, snapshots, *, n_modes: int | None = None, row=0, body=0):
        """Build a reduced-order POD modal design from deformed control-net snapshots."""
        r = machine.row(row)
        b = r.body(body)
        base = cagd.Skin.fit(b)
        mats = []
        for snap in snapshots:
            if isinstance(snap, cagd.Skin):
                mats.append((snap.surface.control - base.surface.control).ravel())
            else:
                mats.append(np.asarray(snap, dtype=float).ravel())
        data = np.vstack(mats)
        data = data - data.mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(data, full_matrices=False)
        k = len(svals) if n_modes is None else min(int(n_modes), len(svals))
        terms = []
        for i in range(k):
            field = (svals[i] / max(np.sqrt(max(len(data) - 1, 1)), 1.0)) * vt[i].reshape(
                base.surface.control.shape
            )
            field[:, -1] = field[:, 0]
            if np.any(field):
                terms.append(Variable(f"pod_{i}", "mode", 1.0, mode_field=field))
        return cls(machine, {f"{r.id}/{b.id}": terms}, combine="add")

    def with_periodicity(self, row: int | str, blade_count: int) -> Machine:
        """Return a Machine with a discrete blade-count change on one row."""
        if not isinstance(blade_count, int) or isinstance(blade_count, bool) or blade_count < 1:
            raise SettingsError("Blade count must be a positive integer.")
        target = self.machine.row(row)
        rows = tuple(
            replace(r, periodicity=blade_count) if r is target else r for r in self.machine.rows
        )
        return replace(self.machine, rows=rows, modified=True)

    def skin(self, key, x):
        """Evaluate the continuous surface of one selected blade."""
        modes = self.parts[key][2]
        point = self.vector(x)
        if self.combine == "sequence":
            return modes.skin.with_delta(self._sequence(key, point, derivative=False)[0])
        return modes.at(self._coordinates(key, point))

    def __call__(self, x) -> Machine:
        """Return a modified Machine. Two-section rows gain interior stations."""
        return self.updated(x)

    def grid(self, key, X, side, s, u):
        """Evaluate a batch on a tensor product of span and chord parameters."""
        a = self._batch(X)
        if self.combine == "sequence":
            grids = [self.skin(key, x).grid(side, s, u) for x in a.reshape(-1, len(self.names))]
            return np.stack(grids).reshape(*a.shape[:-1], *grids[0].shape)
        return self.parts[key][2].grid(self._coordinates(key, a), side, s, u)

    def _key(self, key):
        if key is not None:
            return key
        if len(self.parts) != 1:
            raise ValueError("Specify key for a multi-blade design")
        return next(iter(self.parts))

    def physical(self, *, key=None, span=17, chord=41, gap_mode="specified"):
        """Bind one blade to the machine walls for repeated constrained evaluations."""
        from paraturbo.constraints.flow import PhysicalBlade

        return PhysicalBlade(self, self._key(key), span=span, chord=chord, gap_mode=gap_mode)

    def evaluate(self, x, side, span, chord, *, key=None):
        """Sample paired material points and expose xyz, jvp and vjp.

        Omit key for a single blade family. Use J @ v or J.T @ g for flat
        SciPy vectors. The shaped methods preserve the broadcast point axes.
        """
        from .operators import _DesignMap

        key = self._key(key)
        point = self.vector(x)
        modes = self.parts[key][2]
        if self.combine == "sequence":
            state = self._sequence(key, point)
            modes = cagd.Modes(modes.skin.with_delta(state[0]), state[1:])
            c, matrix = np.zeros(point.size), np.eye(point.size)
        else:
            c, matrix = self._coordinates(key, point, derivative=True)
        s, u = np.broadcast_arrays(span, chord)
        sample = modes.linearize(c, side, s, u)
        return _DesignMap(sample, matrix, point, self.names)

    def linearize(self, key, x, side, s, u):
        """Compatibility spelling for evaluate with an explicit blade key."""
        return self.evaluate(x, side, s, u, key=key)

    def updated(self, x, *, resample=None) -> Machine:
        """Transfer increments to native points or explicitly resample the skin."""
        changes = {}
        for key, (ri, bi, modes) in self.parts.items():
            cur = self.skin(key, x)
            if cur is modes.skin:
                continue
            if resample is not None:
                ns, nu = resample
                if not all(type(z) is int and z >= 4 for z in (ns, nu)):
                    raise ValueError("Need at least four stations per axis")
                change = {
                    side: tuple(
                        cur.grid(
                            side,
                            np.linspace(0, 1, ns),
                            0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nu)),
                        )
                    )
                    for side in ("pressure", "suction")
                }
            else:
                change = modes.skin._transfer(self.machine.rows[ri].bodies[bi], cur)
                if len(modes.skin.stations) == 2:
                    # Resolve interior bow on 16 intervals without moving end stations.
                    interior = np.linspace(0, 1, 17)[1:-1]
                    for side, (first, last) in change.items():
                        sections = cur.grid(side, interior, getattr(cur, side))
                        change[side] = (first, *sections, last)
            changes[ri, bi] = change
        return self.machine._with_bodies(changes)
