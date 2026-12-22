# SPDX-License-Identifier: MIT
"""Compile geometric programs for a portable, local browser runtime."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paraturbo import cagd
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.readers.geomturbo import _scale_and_axis

from .sensitivity import ring_grid
from .study import Study


def _encoded(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode("ascii")


def _axis(b):
    return {"degree": b.degree, "knots": _encoded(b.knots)}


def _net(surface):
    return {
        "span": _axis(surface.span),
        "chord": _axis(surface.chord),
        "shape": surface.control.shape,
        "control": _encoded(surface.control),
        "weights": None if np.all(surface.weights == 1) else _encoded(surface.weights),
    }


def native_input(study: Study) -> dict:
    """Pack native material coordinates for optional local geomTurbo downloads."""
    src = study.source
    if src.modified or not src._template:
        raise SettingsError("Current-state export needs an unmodified source template.")
    scale = _scale_and_axis(Path("source.geomTurbo"), src._template.decode("utf-8-sig"))
    first = sum(len(r.bodies) for r in src.rows[: study.index])
    return dict(
        publish=False,
        confidential=True,
        sha=src.sha256,
        scale=scale,
        first=first,
        template=base64.b64encode(src._template).decode("ascii"),
        samples=[
            dict(
                span=_encoded(net.skin.stations),
                pressure=_encoded(net.skin.pressure),
                suction=_encoded(net.skin.suction),
                native=None
                if net.skin.source_parameters is None
                else [[_encoded(v) for v in group] for group in net.skin.source_parameters],
            )
            for net in study.nets
        ],
    )


def _factor(a):
    """Choose a representation per component. Keep dense coefficients if rank is high."""
    if not a.any():
        return None, 0.0
    i, j = np.nonzero(a)
    rows, cols = a.shape
    raw = a.size
    if 3 * len(i) < min(rows + cols, raw):
        values = np.column_stack((i, j, a[i, j]))
        return {"sparse": _encoded(values)}, 0.0
    u, s, v = np.linalg.svd(a, full_matrices=False)
    rank = max(1, int(np.count_nonzero(s > np.finfo(float).eps * s[0] * max(a.shape))))
    if rank * (rows + cols) < raw:
        left, right = u[:, :rank] * s[:rank], v[:rank]
        error = float(np.max(abs(a - left @ right)))
        if error <= 8 * np.finfo(float).eps * max(1.0, np.max(abs(a))):
            return dict(rank=rank, left=_encoded(left), right=_encoded(right)), error
    return {"raw": _encoded(a)}, 0.0


def _field(delta):
    fields, err = zip(*(_factor(z) for z in np.moveaxis(delta, -1, 0)), strict=True)
    return {"components": fields, "pole_error": err}


def _spindle(study, op):
    """Store local gap changes on the source ends. Never infer a hardware clearance."""
    axis = op.spindle
    packet = dict(axis=axis.axis.tolist(), point=axis.point.tolist(), angle=op.angle)
    if op.instrument == "spindle":
        s = study.nets[op.family].skin
        p = s.xyz("pressure", np.array([[0.0], [1.0]]), [0.0, 1.0])
        alpha = np.linspace(0, 1, 17)
        coordinates = axis.rotate(p, op.angle * alpha)
        results = []
        for j, wall in enumerate((study.hub, study.shroud)):
            d = cagd.separation(wall, coordinates[:, j], sign=1 - 2 * j)
            results.append(d.distance.tolist())
        packet["ends_m"] = results
    return packet


def _normalize(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError("Provide numerical arrays or JSON-compatible metadata.")


def compressed(record):
    """Encode an inline or external program. Resolve only inside a local runtime."""
    raw = json.dumps(
        record, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_normalize
    ).encode("utf8")
    return {
        "version": 2,
        "compression": "deflate",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data": base64.b64encode(zlib.compress(raw, 6)).decode("ascii"),
    }


@dataclass(frozen=True, slots=True)
class ShowcaseCompiler:
    """Build a self-contained program description for the browser.

    Parameters
    ----------
    span_count, chord_count
        Display grid sizes for each side. Continuous derivatives and ring
        probes operate on the rational surface, not on the display grid.

    Examples
    --------
    >>> # packet = ShowcaseCompiler().compile(study, key="fan")
    """

    span_count: int = 41
    chord_count: int = 161

    def __post_init__(self):
        """Reserve at least three samples on each axis."""
        if not all(type(n) is int and n >= 3 for n in (self.span_count, self.chord_count)):
            raise SettingsError("Use integer display grid counts >= 3.")

    def compile(self, study: Study, *, key="blade", name=None):
        """Build the shared basis, compact program increments and reference observations."""
        if not re.fullmatch("[a-zA-Z0-9_]+", key):
            raise SettingsError("Use a simple alphanumeric scene identifier.")
        src = study.source
        record = dict(
            id="design_" + key,
            origin=key,
            name=name or src.name,
            index=study.index,
            row=study.row.name,
            count=study.count,
            branch="cagd",
            isH=len(study.nets) > 1,
            families=[b.name for b in study.row.bodies],
            shape=(len(study.nets), 2, self.span_count, self.chord_count, 3),
            sha=src.sha256,
            publish=src.publish,
            confidential=src.confidential,
            tests=[],
            nets=[_net(n.skin.surface) for n in study.nets],
            walls=[(src.wall(k) * 1000).tolist() for k in ("hub", "shroud")],
        )
        s = np.linspace(0, 1, self.span_count)
        u = (1 - np.cos(np.linspace(0, np.pi, self.chord_count))) / 2
        base = [
            np.stack([net.skin.grid(side, s, u) for side in ("suction", "pressure")])
            for net in study.nets
        ]
        rows = []
        for j, row in enumerate(src.rows):
            for k, b in enumerate(row.bodies):
                x = np.concatenate(
                    (
                        b.suction[0],
                        np.array([v[-1] for v in b.suction[1:]]),
                        b.suction[-1][-2::-1],
                        np.array([v[0] for v in b.suction[-2:0:-1]]).reshape(-1, 3),
                    )
                )
                path = np.column_stack((x[:, 2], np.hypot(x[:, 0], x[:, 1])))
                rows.append([j, k, row.name, (path * 1000).round(7).tolist()])
        record["rows"] = rows
        for key, op in study.items():
            item = dict(
                key=key,
                title=op.title,
                caption=op.caption,
                family=op.family,
                instrument=op.instrument,
                focus=op.focus,
                detail=op.detail,
            )
            for paired in (False, True) if op.alternate is not None else (False,):
                state = study.skin(key, alternate=paired)
                x = np.stack([state.grid(side, s, u) for side in ("suction", "pressure")])
                distance = np.linalg.norm(x - base[op.family], axis=-1) * 1000
                if not np.all(np.isfinite(distance)) or np.max(distance) <= 0:
                    raise GeometryError(f"{key}: program produced no measurable change.")
                ring = ring_grid(state, study.count, 7, 11)
                i, j, k = np.unravel_index(distance.argmax(), distance.shape)
                proof = dict(
                    peak=float(distance.max()),
                    rms=float(np.sqrt(np.mean(distance**2) / len(study.nets))),
                    peakAt=[op.family, int(i), int(j), int(k)],
                    trace=np.max(distance, axis=(0, 2)).tolist(),
                    ring_m=float(ring.residual_m.max()),
                    b_min=float(ring.b.min()),
                )
                field = op.alternate if paired else op.field
                proof["motion"] = _field(field) if field is not None else _spindle(study, op)
                if paired:
                    item["paired"] = proof
                else:
                    item.update(proof)
            record["tests"].append(item)
        return record
