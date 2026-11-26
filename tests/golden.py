"""Compute the Rotor 67 reference outputs used to check that refactoring preserves results.

``compute()`` is the only place that touches the public API; when names change during the
refactor it is updated, while the stored arrays in ``tests/fixtures/golden/`` stay fixed.
Regenerate the stored file only with a stated reason::

    python -X utf8 tests/golden.py
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import paraturbo as pt

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden" / "rotor67"
GEOMETRY = ROOT / "data" / "rotor67" / "rotor67.geomTurbo"


def _bulb_case(case):
    from paraturbo.geometry.model import Wall

    hub, casing = case.walls["hub"], case.walls["shroud"]
    nose = hub.points[0, 0] - 0.03
    walls = {
        "hub": Wall(np.vstack(([nose, 0], hub.points))),
        "shroud": Wall(np.vstack(([nose - 0.02, casing.points[0, 1]], casing.points))),
    }
    return replace(case, walls=walls), nose


def compute():
    """Return ``(arrays, structure)`` for the reference Rotor 67 pipeline."""
    arrays, structure = {}, {}
    case = pt.load(GEOMETRY)
    chart = pt.blade_fields(case)
    for key, name in (("z", "z"), ("r", "r"), ("eta", "span"), ("chi", "chord"),
                      ("low", "theta_lower"), ("high", "theta_upper"),
                      ("b", "blockage_factor"), ("n", "normal")):
        arrays[f"fields/{key}"] = getattr(chart, name)
    for key, value in chart.sections().items():
        arrays[f"sections/{key}"] = np.asarray(value)
    skins = chart.reconstruct()
    arrays["skins/lower"] = skins.lower_xyz
    arrays["skins/upper"] = skins.upper_xyz
    arrays["skins/theta"] = skins.theta_rad
    default = pt.grid.s2m(case, skins)
    arrays["s2m/z"], arrays["s2m/r"] = default.z, default.r
    structure["s2m"] = default.interfaces
    controls = pt.grid.s2m(
        case, skins, gap_cells=3, le_strength=0.6, te_strength=0.4,
        stations={"survey": float(default.z[15].mean())},
    )
    arrays["s2m_controls/z"], arrays["s2m_controls/r"] = controls.z, controls.r
    structure["s2m_controls"] = controls.interfaces
    bulb_case, nose = _bulb_case(case)
    bulb = pt.grid.s2m(
        bulb_case, skins, inlet_bulb=True, gap_cells=3, stations={"upstream": nose - 0.012}
    )
    for name, block in bulb.blocks.items():
        arrays[f"bulb/{name}"] = np.asarray(block)
    arrays["bulb/station"] = bulb.station("upstream")
    structure["bulb"] = sorted(bulb.blocks)
    return arrays, structure


def main():
    """Write the reference arrays and structure next to each other."""
    arrays, structure = compute()
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for group, members in groups(arrays).items():
        path = GOLDEN / f"{group}.npz"
        np.savez_compressed(path, **members)
        print(f"{path.name}: {len(members)} arrays, {path.stat().st_size} bytes")
    (GOLDEN / "structure.json").write_text(
        json.dumps(structure, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def groups(arrays):
    """Split arrays into one stored file per prefix so that each file stays below 1 MB."""
    out = {}
    for key, value in arrays.items():
        prefix = key.split("/", 1)[0]
        group = prefix if prefix == "bulb" else "blade_s2m"
        out.setdefault(group, {})[key.replace("/", "__")] = value
    return out


def load():
    """Return the stored reference arrays keyed like ``compute()`` and the structure."""
    arrays = {}
    for path in sorted(GOLDEN.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            arrays.update({k.replace("__", "/", 1): data[k] for k in data.files})
    structure = json.loads((GOLDEN / "structure.json").read_text(encoding="utf-8"))
    return arrays, structure


if __name__ == "__main__":
    main()
