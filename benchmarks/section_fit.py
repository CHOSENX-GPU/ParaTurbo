# SPDX-License-Identifier: MIT
"""Benchmark seven camber families and five thickness families on public NASA sections."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from paraturbo import cases
from paraturbo.design.families import _source_targets, compare_families
from paraturbo.design.section import SectionFit, camber, thickness
from paraturbo.geometry.readers.geomturbo import read_sections

_FAMILIES = (
    ("MetalAngleSpline+BSpline", camber.MetalAngleSpline, thickness.BSpline),
    ("DCP+DCP", camber.DCP, thickness.DCP),
    ("SlopeIntegral+DCP", camber.SlopeIntegral, thickness.DCP),
    ("Parabola+DCP", camber.Parabola, thickness.DCP),
    ("MCA+CST", camber.MCA, thickness.CST),
    ("CircularArc+DCA", camber.CircularArc, thickness.DCA),
    ("NACA65Mean+NACA65", camber.NACA65Mean, thickness.NACA65),
)
_SPANS = (0.1, 0.5, 0.9)


def _targets(name: str) -> tuple[list, Path]:
    """Read the historical three original sections selected by mean radius."""
    path = cases.info(name).path()
    return _source_targets(read_sections(path), _SPANS), path


def _plots(
    rows: list[dict], overlays: list[tuple[dict, SectionFit]], output: Path, style: Path | None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    context = nullcontext()
    if style is not None:
        spec = spec_from_file_location(
            "section_benchmark_style", style / "scripts" / "flow_style.py"
        )
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        context = module.style_context("jot")
    with context:
        fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
        families = [label for label, _, _ in _FAMILIES]
        for name, offset, color in zip(
            ("rotor67", "rotor37", "stage35"),
            (-0.19, 0, 0.19),
            ("#0072B2", "#D55E00", "#009E73"),
            strict=True,
        ):
            group = [r for r in rows if r["case"] == name and r["comparison_station"]]
            if not group:
                continue
            values = [
                np.asarray([r["mean_mm"] for r in group if r["family"] == label])
                for label in families
            ]
            med = np.array([np.median(v) for v in values])
            limits = np.array([[min(v) for v in values], [max(v) for v in values]])
            ax.errorbar(
                med,
                np.arange(len(values)) + offset,
                xerr=abs(limits - med),
                fmt="o",
                color=color,
                capsize=2,
                label={"rotor67": "Rotor 67", "rotor37": "Rotor 37", "stage35": "Stage 35 stator"}[
                    name
                ],
            )
        ax.set(
            yticks=np.arange(len(families)),
            yticklabels=[s.replace("+", " / ") for s in families],
            xlabel="Symmetric mean deviation (mm), median and range across stations",
            xscale="log",
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=3)
        fig.savefig(output / "family_comparison_accuracy.png", dpi=240)
        plt.close(fig)
        if not overlays:
            return
        fig = plt.figure(figsize=(7.1, 4.8), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=(1.2, 1))
        for j, idx in enumerate((0, len(overlays) // 2, len(overlays) - 1)):
            row, fit = overlays[idx]
            ax = fig.add_subplot(gs[0, j])
            fit.plot(ax, color="#0072B2", lw=1)
            if j:
                ax.set_ylabel("")
            ax.set_title(f"S{idx:02d}   {100 * row['span']:.0f}% span")
            if not j:
                ax.legend(frameon=False)
        ax = fig.add_subplot(gs[1, :])
        span = [100 * r["span"] for r, _ in overlays]
        for key, label, marker in (
            ("data_to_model_mean_mm", "Data to model", "o"),
            ("model_to_data_mean_mm", "Model to data", "^"),
        ):
            ax.plot(span, [r[key] for r, _ in overlays], marker=marker, label=label)
        ax.set(xlabel="Source section span (%)", ylabel="Mean deviation (mm)", ylim=(0, None))
        ax.legend(frameon=False)
        fig.savefig(output / "rotor67_sections_fit.png", dpi=240)
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Fit public source sections and write measured results and figures.

    Examples
    --------
    python -X utf8 benchmarks/section_fit.py --out benchmarks/output/section_fit
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", "--output", type=Path, default=Path("benchmarks/output/section_fit")
    )
    parser.add_argument("--style", type=Path)
    parser.add_argument("--case", choices=("rotor67", "rotor37", "stage35"), action="append")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, overlays, sources = [], [], {}
    for name in args.case or ("rotor67", "rotor37", "stage35"):
        machine = cases.load(name)
        path = cases.info(name).path()
        sources[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        row = 1 if name == "stage35" else 0
        spans = (0.5,) if name == "stage35" else _SPANS
        runs = [(c, t, True, spans) for _, c, t in _FAMILIES]
        if name in ("rotor67", "rotor37"):
            runs.insert(
                0,
                (
                    camber.MetalAngleSpline,
                    thickness.BSpline,
                    False,
                    None if name == "rotor67" else spans,
                ),
            )
        for c, t, fit_joins, selected in runs:
            comparison = compare_families(
                machine,
                row,
                spans=selected,
                families=[(c, t)],
                section_source="source",
                iterations=args.iterations,
                fit_joins=fit_joins,
            )
            for r, fit in zip(comparison.table(), comparison.fits, strict=True):
                r.update(
                    case=name,
                    row=row,
                    fit_joins=fit_joins,
                    comparison_station=fit_joins,
                )
                rows.append(r)
                if name == "rotor67" and not fit_joins:
                    overlays.append((r, fit))
                print(
                    f"{name} S{r['station']:02d} fit_joins={fit_joins} {fit.summary()}", flush=True
                )
    (args.out / "results.json").write_text(
        json.dumps({"sources": sources, "fits": rows}, indent=2) + "\n", encoding="utf-8"
    )
    header = (
        "| Case | S | Camber + thickness | Fit joins | Sym. mean mm | Max mm | LE mm | TE mm |"
        " Scaled cond(J) | Status |"
    )
    lines = [header, "|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['station']} | {r['family']} | {r['fit_joins']} |"
            f" {r['mean_mm']:.5f} |"
            f" {r['max_mm']:.5f} | {r['le_max_mm']:.5f} | {r['te_max_mm']:.5f} |"
            f" {r['cond_j']:.3g} | {r['status']} |"
        )
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plots(rows, overlays, args.out, args.style)


if __name__ == "__main__":
    main()
