# SPDX-License-Identifier: MIT
"""Command-line entry points for ParaTurbo geometry, meshing and design."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import paraturbo as pt
from paraturbo.geometry.model import Machine
from paraturbo.grid import BulbMesh, MeridionalMesh
from paraturbo.recipes import _baseline, _recipe_kind
from paraturbo.results import _read_yaml

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_YAML = (".yaml", ".yml")
_EXPORT_SUFFIXES = {
    "geomturbo": ".geomTurbo",
    "yaml": ".yaml",
    "cturbobfm": ".csv",
    "su2_bfm": ".table",
    "vtk": ".vts",
}


def _target(target: str, *, recipes: bool = False) -> Machine | MeridionalMesh | BulbMesh:
    path = Path(target).expanduser()
    if path.is_file():
        if recipes and path.suffix.lower() in _YAML:
            data = _read_yaml(path)
            if "paraturbo" in data and (
                "kind" in data or "type" in data or "rows" not in data
            ):
                return pt.replay(path)
        return pt.load(path)
    if path.exists() or path.suffix or path.name != target or target in (".", ".."):
        raise pt.ReadError(f"Cannot read {target!r}; supply an existing geometry or YAML file.")
    return pt.load_case(target)


def _machine(target: str, *, recipes: bool = False) -> Machine:
    machine = _target(target, recipes=recipes)
    if not isinstance(machine, Machine):
        raise pt.SettingsError("Supply a blade geometry target or a modification recipe.")
    return machine


def _save_plot(path: Path, draw: Callable[[], Figure]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise pt.SettingsError("Install paraturbo[review] to use --plot.") from exc

    fig = draw()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)


def _plot_mesh(mesh: MeridionalMesh | BulbMesh) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    if isinstance(mesh, BulbMesh):
        blocks = [(block[..., 0], block[..., 1]) for block in mesh.blocks.values()]
    else:
        blocks = [(mesh.z, mesh.r)]
    for z, r in blocks:
        ax.plot(z, r, color="C0", linewidth=0.5)
        ax.plot(z.T, r.T, color="C0", linewidth=0.5)
    ax.set(xlabel="Axial position (m)", ylabel="Radius (m)", aspect="equal")
    return fig


def _cases(args: argparse.Namespace) -> None:
    cases = pt.list_cases(include_private=args.include_private)
    rows = [("name", "kind", "rows", "description")]
    rows.extend((case.name, case.kind, str(case.rows), case.title) for case in cases)
    name_width, kind_width, count_width, _ = (
        max(map(len, column)) for column in zip(*rows, strict=True)
    )
    for name, kind, count, description in rows:
        print(f"{name:<{name_width}}  {kind:<{kind_width}}  {count:>{count_width}}  {description}")


def _info(args: argparse.Namespace) -> None:
    print(_machine(args.target).summary())


def _fit(args: argparse.Namespace) -> None:
    result = pt.fit(
        _machine(args.target), row=args.row, camber=args.camber, thickness=args.thickness,
        le=args.le, te=args.te, spans=args.spans,
    )
    print(result.summary())
    if args.output is not None:
        writer = result.blade if args.blade_only else result
        writer.to_yaml(args.output)
    if args.blade_out is not None:
        result.blade.to_yaml(args.blade_out)
    if args.plot is not None:
        _save_plot(args.plot, result.plot)


def _modify(args: argparse.Namespace) -> None:
    data = _read_yaml(args.recipe)
    if _recipe_kind(data) == "s2m":
        raise pt.SettingsError("Use the s2m command for an S2m recipe.")
    output = args.output
    if output is not None and output.suffix.lower() not in (".geomturbo", *_YAML):
        raise pt.ExportError("Choose a .geomTurbo, .yaml or .yml modification output.")
    baseline = None
    if args.no_check or args.plot is not None:
        baseline = _baseline(data, args.recipe.parent)
        data = {**data, "baseline": baseline}
        if args.no_check:
            data["check"] = False
        machine = pt.replay(data)
    else:
        machine = pt.replay(args.recipe)
    assert isinstance(machine, Machine)
    print(machine.summary())
    checks = machine.metadata.get("checks")
    if data.get("check", True) and isinstance(checks, Mapping):
        for warning in checks.get("warnings", ()):
            print(f"Warning: {warning}")
    if output is not None:
        if output.suffix.lower() == ".geomturbo":
            pt.export.write_geomturbo(machine, output)
        else:
            pt.export.write_yaml(machine, output, format=args.yaml_format)
    if args.plot is not None:
        assert baseline is not None
        result = pt.compare(baseline, machine, row=data.get("row", 0))
        _save_plot(args.plot, result.plot)


def _compare(args: argparse.Namespace) -> None:
    result = pt.compare(_machine(args.baseline), _machine(args.candidate), row=args.row)
    print(result.summary())
    if args.output is not None:
        result.to_yaml(args.output)
    if args.plot is not None:
        _save_plot(args.plot, result.plot)


def _export_path(args: argparse.Namespace) -> Path:
    suffix = ".vtm" if args.blade_skins else _EXPORT_SUFFIXES[args.format]
    name = Path(args.target).stem + suffix
    if args.output is None:
        return Path(name)
    path = Path(args.output).expanduser()
    if (
        path.is_dir() or args.output.endswith(("/", "\\"))
        or (args.format == "cturbobfm" and not path.suffix and not path.exists())
    ):
        return path / name
    return path


def _export(args: argparse.Namespace) -> None:
    if args.blade_skins and args.format != "vtk":
        raise pt.SettingsError("Use --blade-skins with --format vtk.")
    path = _export_path(args)
    if not args.overwrite and path.exists():
        raise pt.ExportError(f"{path} already exists; choose another output or use --overwrite.")
    if args.blade_skins and not args.overwrite and path.with_suffix("").exists():
        raise pt.ExportError(f"Choose an output with an unused VTK block directory for {path}.")
    machine = _machine(args.target, recipes=True)
    if args.format == "geomturbo":
        pt.export.write_geomturbo(machine, path)
    elif args.format == "yaml":
        pt.export.write_yaml(machine, path, format=args.yaml_format)
    else:
        fields = pt.blade_fields(machine, row=args.row)
        if args.format == "su2_bfm":
            pt.export.write_su2_bfm_table(path, fields, overwrite=args.overwrite)
        elif args.blade_skins:
            pt.export.write_vtk(path, fields.reconstruct())
        else:
            if len(machine.rows) > 1:
                # The nodal sampler requires one field chart for each meshed row.
                machine = Machine(machine.name, machine.walls, (machine.rows[args.row],))
            mesh = pt.grid.s2m(machine)
            sampled = pt.fields.sample_on_mesh(machine, fields, mesh)
            if args.format == "cturbobfm":
                pt.export.write_cturbobfm(path, sampled)
            else:
                pt.export.write_vtk(path, mesh, fields=sampled)
    print(f"Wrote {path}")


def _s2m(args: argparse.Namespace) -> None:
    target = _target(args.target, recipes=True)
    mesh = pt.grid.s2m(target) if isinstance(target, Machine) else target
    print(pt.grid.s2m_quality(mesh).summary())
    if args.output is not None:
        pt.export.write_vtk(args.output, mesh)
    if args.plot is not None:
        _save_plot(args.plot, lambda: _plot_mesh(mesh))


def _doe(args: argparse.Namespace) -> None:
    vector = pt.DesignVector.from_yaml(args.vector)
    result = vector.sample(args.n, method=args.method, seed=args.seed, check=not args.no_check)
    print(result.summary())
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_npz(args.output / "doe.npz", include_surfaces=args.surfaces)
    result.to_yaml(args.output / "doe.yaml")
    if args.plot is not None:
        _save_plot(args.plot, result.plot)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser for the ParaTurbo command line.

    Returns
    -------
    argparse.ArgumentParser
        Parser with a required subcommand.

    Examples
    --------
    >>> build_parser().parse_args(["info", "rotor37"]).target
    'rotor37'
    """
    parser = argparse.ArgumentParser(prog="paraturbo", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    cases = commands.add_parser("cases", help="list registered cases")
    cases.add_argument("--include-private", action="store_true")
    cases.set_defaults(run=_cases)

    info = commands.add_parser("info", help="summarize machine geometry")
    info.add_argument("target", help="case name or geometry file")
    info.set_defaults(run=_info)

    fit = commands.add_parser("fit", help="fit a parametric blade")
    fit.add_argument("target", help="case name or geometry file")
    fit.add_argument("--row", type=int, default=0, help="zero-based blade row")
    fit.add_argument("--camber", default="metal_angle_spline")
    fit.add_argument("--thickness", default="bspline")
    fit.add_argument("--le", default="ellipse")
    fit.add_argument("--te", default="auto", help="trailing-edge family (default: source topology)")
    fit.add_argument("--spans", nargs="+", type=float, help="ordered span fractions")
    fit.add_argument("-o", "--output", type=Path, help="fit result YAML")
    fit.add_argument("--blade-only", action="store_true", help="write only the blade to -o")
    fit.add_argument("--blade-out", type=Path, help="write a separate blade YAML")
    fit.add_argument("--plot", type=Path, help="output figure")
    fit.set_defaults(run=_fit)

    modify = commands.add_parser("modify", help="replay a geometry modification recipe")
    modify.add_argument("recipe", type=Path)
    modify.add_argument("-o", "--output", type=Path, help=".geomTurbo, .yaml or .yml output")
    modify.add_argument("--plot", type=Path, help="baseline comparison figure")
    modify.add_argument("--no-check", action="store_true", help="skip design checks")
    modify.add_argument("--yaml-format", choices=("paraturbo", "turbogeom"), default="paraturbo")
    modify.set_defaults(run=_modify)

    compare = commands.add_parser("compare", help="compare two machines")
    compare.add_argument("baseline", help="baseline case name or geometry file")
    compare.add_argument("candidate", help="candidate case name or geometry file")
    compare.add_argument("--row", type=int, default=0, help="zero-based blade row")
    compare.add_argument("-o", "--output", type=Path, help="comparison YAML")
    compare.add_argument("--plot", type=Path, help="comparison figure")
    compare.set_defaults(run=_compare)

    export = commands.add_parser("export", help="write geometry, solver inputs or VTK")
    export.add_argument("target", help="case name, geometry file or modification recipe")
    export.add_argument("--format", required=True, choices=_EXPORT_SUFFIXES)
    export.add_argument("--row", type=int, default=0, help="zero-based row for solver and VTK data")
    export.add_argument("-o", "--output", help="output file or directory")
    export.add_argument("--overwrite", action="store_true", help="replace an existing output")
    export.add_argument("--yaml-format", choices=("paraturbo", "turbogeom"), default="paraturbo")
    export.add_argument("--blade-skins", action="store_true", help="write VTK blade skins (.vtm)")
    export.set_defaults(run=_export)

    s2m = commands.add_parser("s2m", help="build and measure a meridional mesh")
    s2m.add_argument("target", help="case name, geometry file or S2m recipe")
    s2m.add_argument("-o", "--output", type=Path, help="mesh VTK file (.vts or .vtm)")
    s2m.add_argument("--plot", type=Path, help="mesh figure")
    s2m.set_defaults(run=_s2m)

    doe = commands.add_parser("doe", help="sample a design vector")
    doe.add_argument("vector", type=Path, help="design vector YAML")
    doe.add_argument("-n", type=int, default=100, help="sample count")
    doe.add_argument("--method", choices=("lhs", "sobol", "random"), default="lhs")
    doe.add_argument("--seed", type=int, default=1)
    doe.add_argument("-o", "--output", type=Path, default=Path("doe"), help="output directory")
    doe.add_argument("--no-check", action="store_true", help="skip design checks")
    doe.add_argument("--surfaces", action="store_true", help="include blade surfaces in the NPZ")
    doe.add_argument("--plot", type=Path, help="sampling figure")
    doe.set_defaults(run=_doe)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return its shell exit status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the program name. None reads from the command line.

    Returns
    -------
    int
        Zero for success or help, two for invalid arguments, input or output.

    Examples
    --------
    >>> main(["info", "rotor37"])
    Machine rotor37: ...
    ...
    0
    """
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        args.run(args)
    except (pt.ParaTurboError, OSError, ValueError) as exc:
        print(f"paraturbo {args.command}: {exc}", file=sys.stderr)
        return 2
    return 0
