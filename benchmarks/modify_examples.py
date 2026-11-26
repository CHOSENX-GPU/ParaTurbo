# SPDX-License-Identifier: MIT
"""Generate geometry and body-force field modification comparisons for public NASA rows."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import paraturbo as pt
from paraturbo.design.modify import _angles, _section_stream
from paraturbo.fields._cuts import metal_angle
from paraturbo.geometry._cuts import SIDES, row_edges, span_cut
from paraturbo.geometry.model import BladeRow, Machine

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("rotor37", "Rotor 37", 0),
    ("stage35", "Stage 35 stator", 1),
)
CUT_SPANS = np.array([0.05, 0.50, 0.95])
FIELD_SPANS = (0.5, 1.0)


def _style(directory: Path) -> ModuleType:
    script = directory / "scripts/flow_style.py"
    spec = importlib.util.spec_from_file_location("flow_style", script)
    if spec is None or spec.loader is None or not script.is_file():
        raise FileNotFoundError(f"Supply the flow-figures skill root with --style-dir: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cut(row: BladeRow, spans: np.ndarray, chord: np.ndarray) -> dict[str, np.ndarray]:
    return {side: span_cut(row, side, chord[None, :], spans[:, None])[0] for side in SIDES}


def _variations(
    machine: Machine, index: int
) -> tuple[dict[str, tuple[str, object]], dict]:
    row = machine.rows[index]
    _, le, te = row_edges(row, np.array([0.0, 1.0]))
    tip_chord_m = float(te[-1, 0] - le[-1, 0])
    delta_z = -0.05 * tip_chord_m
    sweep_builder = pt.modify(machine, row=index).sweep(
        pt.law.tip(delta_z, start=0.6), units="m"
    )
    dihedral_builder = pt.modify(machine, row=index).dihedral(
        hub=8.0, casing=8.0, units="deg"
    )
    recamber_builder = pt.modify(machine, row=index).recamber(
        le=pt.law.tip(3.0, start=0.8), units="deg"
    )
    return (
        {
            "sweep": ("Tip forward sweep", sweep_builder),
            "dihedral": ("Positive endwall dihedral", dihedral_builder),
            "recamber": ("Tip LE recamber", recamber_builder),
        },
        {
            "tip_axial_chord_m": tip_chord_m,
            "target_tip_le_sweep_m": delta_z,
        },
    )


def _blade_3d(ax, cuts, label: str, color: str, linestyle: str) -> None:
    for xyz in cuts.values():
        z = 1000 * xyz[..., 2]
        x, y = 1000 * xyz[..., 0], 1000 * xyz[..., 1]
        for i in range(0, len(z), 5):
            ax.plot(z[i], y[i], x[i], color=color, ls=linestyle, alpha=0.65)
        for j in (0, len(z[0]) // 2, -1):
            ax.plot(z[:, j], y[:, j], x[:, j], color=color, ls=linestyle, alpha=0.8)
    ax.plot([], [], [], color=color, ls=linestyle, label=label)


def _geometry_panels(fig, grid, machine: Machine, rows: tuple[BladeRow, BladeRow], colors) -> None:
    ax3d = fig.add_subplot(grid[0, :3], projection="3d")
    axzr = fig.add_subplot(grid[0, 3:])
    ax_section = [fig.add_subplot(grid[1, j : j + 2]) for j in (0, 2, 4)]
    trace_span = np.linspace(0, 1, 41)
    wire_span = np.linspace(0, 1, 21)
    wire_chord = np.linspace(0, 1, 81)
    section_chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 301)))
    xyz_extent, axial_edges = [], []
    for row, label, color, linestyle in zip(
        rows,
        ("Baseline", "Modified"),
        colors,
        ("-", "--"),
        strict=True,
    ):
        wire = _cut(row, wire_span, wire_chord)
        _blade_3d(ax3d, wire, label, color, linestyle)
        xyz_extent.extend(xyz.reshape(-1, 3) for xyz in wire.values())
        _, le, te = row_edges(row, trace_span)
        for kind, edge in (("LE", le), ("TE", te)):
            axzr.plot(*((edge * 1000).T), color=color, ls=linestyle, label=f"{kind} {label}")
            axial_edges.extend(edge[:, 0])
        xyz = _cut(row, CUT_SPANS, section_chord)
        angle = _angles(xyz)
        for i, ax in enumerate(ax_section):
            stream = _section_stream(row, float(CUT_SPANS[i]))
            for j, side in enumerate(SIDES):
                q = stream.coordinates(xyz[side][i, :, 2])[1]
                ax.plot(
                    q, angle[side][i], color=color, ls=linestyle, label=label if j == 0 else None
                )
    extent = np.ptp(np.concatenate(xyz_extent), axis=0)
    ax3d.set_box_aspect(extent[[2, 1, 0]])
    ax3d.set(xlabel="z (mm)", ylabel="y (mm)", zlabel="x (mm)", title="Blade wireframe")
    ax3d.yaxis.set_major_locator(MaxNLocator(4))
    ax3d.view_init(elev=22, azim=-57)
    ax3d.legend(loc="upper left", frameon=False)
    zmin, zmax = min(axial_edges), max(axial_edges)
    padding = 0.12 * (zmax - zmin)
    length = np.linspace(zmin - padding, zmax + padding, 181)
    for wall in machine.walls.values():
        z = np.clip(length, wall.points[0, 0], wall.points[-1, 0])
        axzr.plot(z * 1000, wall(z) * 1000, color="0.35", lw=0.65)
    axzr.set(xlabel="z (mm)", ylabel="r (mm)", title="Meridional edge traces")
    axzr.set_aspect("equal", adjustable="box")
    axzr.legend(loc="best", frameon=False, fontsize="x-small", ncol=2)
    for i, ax in enumerate(ax_section):
        ax.set(title=f"{CUT_SPANS[i]:.0%} blade span", xlabel="m′")
        ax.set_aspect("equal", adjustable="box")
    ax_section[0].set_ylabel("θ (rad)")


def _field_panels(fig, grid, before, after, colors) -> dict:
    angle = np.rad2deg(
        metal_angle(after._field, after.normal) - metal_angle(before._field, before.normal)
    )
    blockage = 100 * (after.blockage_factor - before.blockage_factor)
    ax_angle = fig.add_subplot(grid[2, :3])
    ax_blockage = fig.add_subplot(grid[2, 3:])
    for eta, color, linestyle in zip(FIELD_SPANS, colors, ("-", "--"), strict=True):
        j = int(np.flatnonzero(before.span == eta)[0])
        ax_angle.plot(before.chord, angle[j], color=color, ls=linestyle, label=f"{eta:.0%} span")
        ax_blockage.plot(
            before.chord, blockage[j], color=color, ls=linestyle, label=f"{eta:.0%} span"
        )
    for ax, title, unit in (
        (ax_angle, "Metal angle", "Δκ (deg)"),
        (ax_blockage, "Open-pitch fraction", "Δb (percentage points)"),
    ):
        ax.axhline(0, color="0.6", lw=0.5, zorder=0)
        ax.set(xlabel="Axial chord fraction", ylabel=unit, title=title, xlim=(0, 1))
        ax.legend(loc="best", frameon=False)
    measures_before, measures_after = before.sections(), after.sections()
    return {
        "tip_inlet_metal_angle_change_deg": float(
            np.rad2deg(
                measures_after["inlet_metal_angle_rad"][-1]
                - measures_before["inlet_metal_angle_rad"][-1]
            )
        ),
        "mid_inlet_metal_angle_change_deg": float(
            np.rad2deg(
                measures_after["inlet_metal_angle_rad"][2]
                - measures_before["inlet_metal_angle_rad"][2]
            )
        ),
        "max_tip_b_change": float(np.max(np.abs(blockage[-1])) / 100),
        "max_mid_b_change": float(np.max(np.abs(blockage[2])) / 100),
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _max_shift(before_row: BladeRow, after_row: BladeRow) -> float:
    spans = np.array([0.0, 0.5, 1.0])
    chord = np.linspace(0.0, 1.0, 33)
    before = _cut(before_row, spans, chord)
    after = _cut(after_row, spans, chord)
    return float(max(np.max(np.linalg.norm(after[s] - before[s], axis=-1)) for s in SIDES))


def _run(out: Path, style: ModuleType | None) -> dict:
    results = {}
    colors = style.COLORS[:2] if style is not None else ("#0072B2", "#D55E00")
    for case, name, index in CASES:
        geometry = pt.data_path(f"{case}/{case}.geomTurbo")
        machine = pt.load(geometry)
        baseline_row = machine.rows[index]
        baseline = pt.fields.blade_fields(machine, row=index, span_nodes=5, chord_nodes=129)
        variants, targets = _variations(machine, index)
        results[case] = {"geometry": geometry.name, "sha256": _digest(geometry), **targets}
        for key, (title, builder) in variants.items():
            modified = builder.build(check=False)
            report = pt.check(modified, row=index)
            after = pt.fields.blade_fields(modified, row=index, span_nodes=5, chord_nodes=129)
            rows = baseline_row, modified.rows[index]
            context = style.style_context("jot") if style is not None else nullcontext()
            with context:
                width = style.figure_size("jot", double=True)[0] if style is not None else 7.1
                fig = plt.figure(figsize=(width, 9.0), layout="constrained")
                fig.suptitle(f"{name} · {title}")
                grid = fig.add_gridspec(3, 6, height_ratios=(1.25, 0.8, 0.92))
                _geometry_panels(fig, grid, machine, rows, colors)
                metrics = _field_panels(fig, grid, baseline, after, colors)
                stem = f"{case}_{key}"
                for extension in (".pdf", ".png"):
                    fig.savefig(out / f"{stem}{extension}", dpi=300)
                plt.close(fig)
            shift = float(after.z[-1, 0] - baseline.z[-1, 0])
            max_shift = _max_shift(baseline_row, modified.rows[index])
            results[case][key] = {
                "modification": builder.to_dict(),
                "check_valid": bool(report.valid),
                "tip_le_shift_m": shift,
                "max_surface_shift_m": max_shift,
                **metrics,
            }
            target_shift = targets["target_tip_le_sweep_m"]
            if key == "sweep" and (
                shift >= 0 or abs(shift - target_shift) > max(5e-5, 0.02 * abs(target_shift))
            ):
                raise RuntimeError(
                    f"{name} tip LE shift {shift:.6e} m differs from target {target_shift:.6e} m."
                )
            if key == "dihedral" and (not report.valid or max_shift <= 1e-4):
                raise RuntimeError(
                    f"{name} dihedral failed check ({report.failed}) or produced zero motion."
                )
            if key == "recamber" and abs(metrics["tip_inlet_metal_angle_change_deg"] - 3.0) >= 0.25:
                raise RuntimeError(
                    f"{name} tip blade-body inlet angle change deviates from +3 degrees."
                )
            print(stem, json.dumps(metrics), flush=True)
    return results


def main() -> None:
    """Generate PNG and PDF comparisons and a provenance summary.

    Examples
    --------
    Run python benchmarks/modify_examples.py from an editable ParaTurbo checkout.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", "--style-dir", dest="style_dir", type=Path, default=None)
    parser.add_argument(
        "--out",
        "--output",
        dest="output",
        type=Path,
        default=ROOT / "benchmarks/output/modify",
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    style = _style(args.style_dir) if args.style_dir is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    cases = _run(args.output, style)
    summary = {"cases": cases}
    if style is not None:
        summary.update(
            {
                "style": "jot",
                "style_source": str(Path(style.__file__).resolve()),
                "style_sha256": _digest(Path(style.__file__)),
                "profiles_sha256": _digest(style.PROFILE_PATH),
            }
        )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
