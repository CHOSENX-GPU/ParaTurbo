# SPDX-License-Identifier: MIT
"""Local-only compilation of the two-row restacking workbench."""

from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path

import numpy as np

from paraturbo.design.stacking import StageStacking
from paraturbo.errors import SettingsError
from paraturbo.geometry.readers.geomturbo import _scale_and_axis

from .compiler import _encoded, compressed


def stage_payload(stage: StageStacking, name: str) -> dict:
    """Prepare the geometry in SI units and a separate trimmed preview in mm.

    Parameters
    ----------
    stage : StageStacking
        Unchanged two-row source. The original bytes are private output.
    name : str
        Display label in the local viewer.
    """
    source = stage.source
    if source.modified or not source._template or len(source.rows) != 2:
        raise SettingsError("Use an original two-row geomTurbo source with its template.")
    text = source._template.decode("utf-8-sig")
    scale = _scale_and_axis(Path("source.geomTurbo"), text)
    if scale != 1.0:
        raise SettingsError("The offline stage editor requires geomTurbo in metres.")
    m = stage.machine
    s = np.linspace(0, 1, 41)
    u = (1 - np.cos(np.linspace(0, np.pi, 161))) / 2
    p = np.stack([m.xyz(i, span=s, chord=u)[::-1] for i in range(2)])
    rows = []
    for frame, raw in zip((stage.rotor, stage.stator), source.rows, strict=True):
        r = frame.row
        rows.append(
            dict(
                name=raw.name,
                rpm=raw.file_rpm,
                omega=raw.omega_rad_s,
                side=int(r.suction_side),
                count=r.blade_count,
                radii=frame.radii,
                hub=_encoded(r.hub.points),
                tip=_encoded(r.casing.points),
                hubGap=r.hub_gap_m,
                tipGap=r.tip_gap_m,
                points=sum(len(x) for x in (*raw.body().suction, *raw.body().pressure)),
            )
        )
    walls = []
    for side in ("hub", "shroud"):
        pts = m.walls[side].points
        extent = np.ptp(p[..., 2])
        region = pts[
            (pts[:, 0] > p[..., 2].min() - 0.12 * extent)
            & (pts[:, 0] < p[..., 2].max() + 0.12 * extent)
        ]
        ix = np.round(np.linspace(0, len(region) - 1, min(len(region), 360))).astype(int)
        walls.append((region[ix] * 1000).tolist())
    return dict(
        name=name,
        row=" / ".join(x.name for x in source.rows),
        sha=source.sha256,
        shape=list(p.shape),
        xyz=_encoded(p * 1000),
        template=base64.b64encode(source._template).decode("ascii"),
        rows=rows,
        count=rows[0]["count"],
        counts=[r["count"] for r in rows],
        walls=walls,
        confidential=True,
        publish=False,
    )


def build_stage(directory, stages, *, results=None, navigation=None):
    """Build a stand-alone, offline geometry editor. Never publish this directory.

    Parameters
    ----------
    directory : path-like
        A dedicated local output folder. The original input bytes are included.
    stages : mapping
        Short alphanumeric keys mapped to (display name, StageStacking).
    results : mapping, optional
        Case summaries keyed by stage, shown only for exact preset matches.
    navigation : mapping, optional
        Relative local file links for the surrounding workbench.
    """
    root = Path(directory)
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    web = Path(__file__).with_name("web")
    index = {
        "publish": False,
        "confidential": True,
        "stages": [],
        "navigation": navigation or {},
    }
    for key, (name, study) in stages.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise SettingsError("Use short alphanumeric keys without spaces.")
        payload = stage_payload(study, name)
        payload.update(id=key, results=(results or {}).get(key, {}))
        data = json.dumps(compressed(payload), separators=(",", ":"))
        (assets / f"record-{key}.js").write_text(
            f'window.STAGES["{key}"]={data};\n', encoding="utf-8"
        )
        index["stages"].append(dict(id=key, name=name))
    if not index["stages"]:
        raise SettingsError("Include at least one stage.")
    for f in web.iterdir():
        if f.suffix in (".css", ".js", ".svg"):
            shutil.copyfile(f, assets / f.name)
    (assets / "inputs.js").write_text(
        f"window.STAGES={{index:{json.dumps(index)}}};\n", encoding="utf-8"
    )
    html = (web / "index.html").read_text(encoding="utf-8").replace("studio/", "assets/")
    html = html.split("<script>window.ATLAS")[0]
    scripts = (
        "inputs",
        "kernel",
        "surface",
        "stage",
        "ui",
        "fallback",
        "plots",
        "view",
        "instruments",
        "restack",
        "fieldview",
        "axial",
    )
    html += "\n".join(f'<script src="assets/{s}.js"></script>' for s in scripts)
    html = html.replace("</head>", '<link rel="stylesheet" href="assets/axial.css">\n</head>')
    path = root / "index.html"
    path.write_text(html + "\n</body></html>\n", encoding="utf-8")
    return path
