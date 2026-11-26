# SPDX-License-Identifier: MIT
"""Read the tabulated position curves and spacing controls of an SST sector."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from paraturbo.errors import ReadError


def read_position_curves(path: Path) -> dict:
    """Read physical hub, shroud and blade-edge positions in metres."""
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    case = cfg["case_definition"]
    if (
        case["coordinate_system"]["axial_axis"] != "+Z"
        or case["coordinate_system"]["length_unit"] != "m"
    ):
        raise ReadError("Position curves must use metres and a downstream +Z axis.")
    geometry = case["geometry"]

    def rows(key):
        with (path.parent / geometry[key]).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    channel = rows("channel_data")
    walls = {
        wall: np.array(
            [
                [float(v["z_global_m"]), float(v["r_m"])]
                for v in channel
                if v["wall"] == wall and v["channel"] == "stage_design"
            ]
        )
        for wall in ("hub", "shroud")
    }
    edges = [r for r in rows("edges_data") if r["row"] == "rotor"]
    edge = {
        k: np.array([float(v[k]) for v in edges])
        for k in ("eta", "le_z_m", "le_r_m", "te_z_m", "te_r_m")
    }
    stations = [float(s["z_global_m"]) for s in case["stations"]]
    return dict(
        walls=walls,
        edge=edge,
        gap=cfg["effective_case"]["gap_m"],
        domain=[case["domain"][k] for k in ("inlet_z_global_m", "outlet_z_global_m")],
        stations=stations,
        spec=cfg["effective_mesh"]["spec"],
        coefficients=cfg["effective_mesh"].get("axial_map_coefficients"),
    )
