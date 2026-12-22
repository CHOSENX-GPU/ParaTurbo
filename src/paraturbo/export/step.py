# SPDX-License-Identifier: MIT
"""ISO 10303-21 AP214 writer for clamped Cartesian NURBS shells.

The serializer has no CAD runtime dependency. An edge is emitted once and
referenced by the two adjacent faces. Input coordinates are metres, file
coordinates use millimetres. Shape approximation is a separate operation.
"""

from __future__ import annotations

import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from paraturbo.cagd.solid import Solid
from paraturbo.errors import GeometryError, SettingsError


def _group(items):
    return "(" + ",".join(map(str, items)) + ")"


def _num(x):
    head, sep, power = str(float(x)).partition("e")
    return head + ("" if "." in head else ".") + ("E" + power if sep else "")


def _axis(basis):
    knots, counts = np.unique(basis.knots, return_counts=True)
    return _group(counts), _group(map(_num, knots))


def _sense(flag):
    return ".T." if flag else ".F."


class _Writer:
    def __init__(self, stream):
        self.out = stream
        self.n = 0
        self.vertices = {}
        self.points = {}
        self.edges = {}
        self.uses = Counter()

    def entity(self, text):
        self.n += 1
        ref = f"#{self.n}"
        self.out.write(f"{ref}={text};\n")
        return ref

    def point(self, p):
        key = tuple(p)
        if key not in self.points:
            value = _group(_num(x * 1000.0) for x in key)
            self.points[key] = self.entity(f"CARTESIAN_POINT('',{value})")
        return self.points[key]

    def vertex(self, p):
        if p not in self.vertices:
            self.vertices[p] = self.entity(f"VERTEX_POINT('',{p})")
        return self.vertices[p]

    def edge(self, line, weights, basis, direction, sense):
        a, b = self.vertex(line[0]), self.vertex(line[-1])
        if a == b:
            raise GeometryError("Split collapsed or closed edges before STEP serialization.")
        key = tuple(sorted((a, b)))
        mult, knots = _axis(basis)
        signature = (tuple(line), tuple(weights), basis.degree, mult, knots)
        if key not in self.edges:
            poles = _group(line)
            data = f"{basis.degree},{poles},.UNSPECIFIED.,.F.,.F."
            args = f"{mult},{knots},.UNSPECIFIED."
            if np.all(weights == 1):
                curve = self.entity(f"B_SPLINE_CURVE_WITH_KNOTS('',{data},{args})")
            else:
                w = _group(map(_num, weights))
                curve = self.entity(
                    f"(BOUNDED_CURVE() B_SPLINE_CURVE({data}) B_SPLINE_CURVE_WITH_KNOTS({args})"
                    f" CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE({w})"
                    " REPRESENTATION_ITEM(''))"
                )
            item = self.entity(f"EDGE_CURVE('',{a},{b},{curve},.T.)")
            self.edges[key] = (signature, item)
        prior, item = self.edges[key]
        if prior != signature:
            raise GeometryError("Adjacent STEP patches do not share the full boundary curve.")
        self.uses[item, bool(direction) == sense] += 1
        return self.entity(f"ORIENTED_EDGE('',*,*,{item},{_sense(direction)})")

    def face(self, patch, sense):
        u, v = patch.span, patch.chord
        m, n = _axis(u), _axis(v)
        p = np.array([[self.point(q) for q in row] for row in patch.control])
        w = patch.weights
        form = f"{u.degree},{v.degree},{_group(map(_group, p))},.UNSPECIFIED.,.F.,.F.,.F."
        knots = f"{m[0]},{n[0]},{m[1]},{n[1]},.UNSPECIFIED."
        if np.all(w == 1):
            surface = self.entity(f"B_SPLINE_SURFACE_WITH_KNOTS('',{form},{knots})")
        else:
            net = _group(_group(map(_num, row)) for row in w)
            surface = self.entity(
                f"(BOUNDED_SURFACE() B_SPLINE_SURFACE({form}) B_SPLINE_SURFACE_WITH_KNOTS({knots})"
                f" GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE({net})"
                " REPRESENTATION_ITEM('') SURFACE())"
            )
        edges = [
            self.edge(p[:, 0], w[:, 0], u, True, sense),
            self.edge(p[-1], w[-1], v, True, sense),
            self.edge(p[:, -1], w[:, -1], u, False, sense),
            self.edge(p[0], w[0], v, False, sense),
        ]
        loop = self.entity(f"EDGE_LOOP('',{_group(edges)})")
        bound = self.entity(f"FACE_OUTER_BOUND('',{loop},{_sense(sense)})")
        return self.entity(f"ADVANCED_FACE('',({bound}),{surface},{_sense(sense)})")

    def write(self, model):
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.out.write(
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Blade solid'),'2;1');\n"
            f"FILE_NAME('blade.step','{stamp}',(''),(''),'ParaTurbo','ParaTurbo','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
        )
        emit = self.entity
        app = emit("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        emit(
            f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,"
            f"{app})"
        )
        context = emit(f"PRODUCT_CONTEXT('',{app},'mechanical')")
        part = emit(f"PRODUCT('Blade','Blade','',({context}))")
        formed = emit(f"PRODUCT_DEFINITION_FORMATION('','',{part})")
        scope = emit(f"PRODUCT_DEFINITION_CONTEXT('part definition',{app},'design')")
        product = emit(f"PRODUCT_DEFINITION('design','',{formed},{scope})")
        shape = emit(f"PRODUCT_DEFINITION_SHAPE('','',{product})")
        mm = emit("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
        angle = emit("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        solid_angle = emit("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
        tolerance = emit(
            f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),{mm},"
            "'distance_accuracy_value','edge coincidence')"
        )
        frame = emit(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT("
            f"({tolerance})) GLOBAL_UNIT_ASSIGNED_CONTEXT(({mm},{angle},{solid_angle}))"
            " REPRESENTATION_CONTEXT('','3D'))"
        )
        faces = [self.face(f, sign) for f, sign in model.oriented_faces]
        if (
            len(self.edges) != 12
            or len(self.vertices) != 8
            or len(self.uses) != 24
            or any(n != 1 for n in self.uses.values())
        ):
            raise GeometryError("Each shared edge must occur in opposite directions exactly once.")
        shell = emit(f"CLOSED_SHELL('',{_group(faces)})")
        solid = emit(f"MANIFOLD_SOLID_BREP('Blade',{shell})")
        representation = emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({solid}),{frame})")
        emit(f"SHAPE_DEFINITION_REPRESENTATION({shape},{representation})")
        emit(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,({part}))")
        self.out.write("ENDSEC;\nEND-ISO-10303-21;\n")


def write_step(solid: Solid, path: str | Path, *, overwrite: bool = False) -> Path:
    """Write a Cartesian solid as a shared-edge STEP AP214 B-Rep.

    Parameters
    ----------
    solid : Solid
        Six compatible clamped surfaces. For an intrinsic skin, approximate
        in Cartesian coordinates first and inspect the fit error in metres.
    path : path_like
        Destination STEP file, using mm units.
    overwrite : bool
        Replace an existing file only when explicitly requested.

    Returns
    -------
    pathlib.Path
        Completed path. The edge audit does not replace a CAD validity check.

    Examples
    --------
    >>> # step_path = pt.export.write_step(solid, "blade.step")
    """
    if not isinstance(solid, Solid):
        raise SettingsError("Pass a Cartesian Solid. Use Solid.approximate(skin) first.")
    path = Path(path)
    if not overwrite and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii", delete=False)
    try:
        with tmp:
            _Writer(tmp).write(solid)
        if overwrite:
            os.replace(tmp.name, path)
        else:
            os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path
