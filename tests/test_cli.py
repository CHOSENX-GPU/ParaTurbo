# SPDX-License-Identifier: MIT
"""Smoke tests for the command-line interface and its exchanged files."""

import os
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import yaml

import paraturbo as pt
from paraturbo.cli import main
from paraturbo.design.blade import ParametricBlade
from paraturbo.geometry.model import Machine, Wall

ROOT = Path(__file__).resolve().parents[1]


def _run(capsys, command, *args):
    assert main([command, *map(str, args)]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert captured.out.strip()
    return captured.out


def _yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _png(path):
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    from matplotlib import pyplot as plt

    assert plt.get_backend().lower() == "agg"
    assert not plt.get_fignums()


def _grid(path, extent):
    root = ET.parse(path).getroot()
    assert root.attrib["type"] == "StructuredGrid"
    assert root.find("StructuredGrid").attrib["WholeExtent"] == extent
    return root


def test_cases(monkeypatch, capsys):
    case = next(case for case in pt.list_cases(include_private=False) if case.name == "rotor37")
    private = replace(case, name="example-local", tier="private")
    monkeypatch.setattr(
        pt, "list_cases", lambda *, include_private: [case, private] if include_private else [case],
    )
    lines = _run(capsys, "cases").splitlines()
    assert lines[0].split() == ["name", "kind", "rows", "description"]
    assert lines[1].startswith(f"{case.name}  {case.kind}  ")
    assert lines[1].endswith(f"{case.rows}  {case.title}")
    assert len(lines) == 2
    assert "example-local" in _run(capsys, "cases", "--include-private")


@pytest.mark.parametrize("target", ["rotor37", pt.data_path("rotor37/rotor37.geomTurbo")])
def test_info(target, capsys):
    assert "36 blades" in _run(capsys, "info", target)


def test_fit(tmp_path, capsys):
    report, blade, plot = (tmp_path / name for name in ("fit.yaml", "blade.yaml", "fit.png"))
    result = _run(
        capsys, "fit", "rotor67", "--row", 0, "--camber", "metal_angle_spline",
        "--thickness", "bspline", "--le", "ellipse", "--te", "round", "--spans", 0.25, 0.75,
        "-o", report, "--blade-out", blade, "--plot", plot,
    )
    assert "2 sections converged" in result
    config = _yaml(report)["config"]
    assert "channel" in config
    assert ParametricBlade.from_yaml(blade).to_dict() == config["blade"]
    _png(plot)


@pytest.fixture
def small_machine():
    duct = Machine(
        "small",
        {"hub": Wall([[-0.16, 0.32], [0.24, 0.32]]),
         "shroud": Wall([[-0.16, 0.48], [0.24, 0.48]])},
        (),
    )
    return ParametricBlade(chord=0.07, blade_count=19).build(
        duct, n_span=5, n_chord=25, edge_points=7,
    )


@pytest.fixture
def recipe(tmp_path, small_machine):
    machine = replace(small_machine, metadata={**small_machine.metadata, "checks": None})
    baseline = pt.export.write_yaml(machine, tmp_path / "geometry" / "base.yaml")
    modifier = pt.modify(machine).sweep(0.05, units="mm")
    path = tmp_path / "recipe.yaml"
    data = modifier.to_dict()
    data["baseline"] = {"path": os.path.relpath(baseline, tmp_path)}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_fit_default_preserves_cut_in_external_geometry(tmp_path, small_machine, capsys):
    from paraturbo.design import SectionLaws
    from paraturbo.design.section import BSpline, Cut

    duct = replace(small_machine, rows=())
    machine = ParametricBlade(
        SectionLaws(thickness=BSpline(t_out=0.025), te=Cut()), chord=0.07
    ).build(duct, n_span=5)
    source = pt.export.write_yaml(machine, tmp_path / "cut.yaml")
    result, blade = tmp_path / "fit.yaml", tmp_path / "blade.yaml"
    _run(capsys, "fit", source, "--spans", 0.5, "-o", result, "--blade-out", blade)
    assert isinstance(ParametricBlade.from_yaml(blade).sections.te, Cut)
    assert np.isfinite(_yaml(result)["summary"]["deviation"]["cap_max_m"])


def test_modify(tmp_path, recipe, capsys):
    path, plot = tmp_path / "modified.geomTurbo", tmp_path / "modified.png"
    assert "Machine" in _run(
        capsys, "modify", recipe, "--no-check", "-o", path, "--plot", plot,
    )
    assert pt.load(path).rows[0].blade_count == 19
    _png(plot)
    snapshot = tmp_path / "modified.yml"
    _run(capsys, "modify", recipe, "-o", snapshot)
    expected = pt.replay(recipe)
    np.testing.assert_array_equal(
        pt.load(snapshot).rows[0].surface.samples["pressure"],
        expected.rows[0].surface.samples["pressure"],
    )


def test_compare(tmp_path, capsys):
    candidate = pt.data_path("rotor37/rotor37.geomTurbo")
    report, plot = tmp_path / "comparison.yaml", tmp_path / "comparison.png"
    assert "rotor37" in _run(
        capsys, "compare", "rotor37", candidate, "--row", 0, "-o", report, "--plot", plot,
    )
    assert _yaml(report)["summary"]
    _png(plot)


@pytest.mark.parametrize(
    ("fmt", "suffix"),
    [("geomturbo", ".geomTurbo"), ("yaml", ".yaml"), ("cturbobfm", ".csv"),
     ("su2_bfm", ".table"), ("vtk", ".vts")],
)
def test_export(fmt, suffix, tmp_path, small_machine, capsys):
    output = tmp_path / "export"
    target = "rotor37"
    if fmt == "yaml":
        target = pt.export.write_yaml(small_machine, tmp_path / "small.yaml")
    path = output / f"{Path(target).stem}{suffix}"
    assert str(path) in _run(capsys, "export", target, "--format", fmt, "-o", f"{output}/")
    if fmt in ("geomturbo", "yaml"):
        assert pt.load(path).rows[0].blade_count == (19 if fmt == "yaml" else 36)
    elif fmt == "cturbobfm":
        with path.open(encoding="ascii") as stream:
            assert [stream.readline().strip() for _ in range(3)] == ["NI=101", "NJ=41", "NK=1"]
            columns = stream.readline().strip().split(",")
            data = np.loadtxt(stream, delimiter=",")
        assert data.shape == (101 * 41, len(columns))
        assert set(data[:, columns.index("numberBlades")]) == {0, 36}
    elif fmt == "su2_bfm":
        assert pt.export.su2_bfm_table_entry(path)["donor_shape"] == [33, 129]
        assert main(["export", "rotor37", "--format", fmt, "-o", str(path)]) == 2
        assert "--overwrite" in capsys.readouterr().err
        _run(capsys, "export", "rotor37", "--format", fmt, "-o", path, "--overwrite")
    else:
        grid = _grid(path, "0 100 0 40 0 0")
        data = grid.find(".//PointData/DataArray[@Name='blade_present']")
        assert set(np.fromstring(data.text, sep=" ")) == {0, 1}


def test_export_recipe_and_snapshot(tmp_path, recipe, capsys):
    snapshot, manifest = tmp_path / "snapshot.yaml", tmp_path / "manifest.yaml"
    _run(capsys, "export", recipe, "--format", "yaml", "-o", snapshot)
    _run(capsys, "export", snapshot, "--format", "yaml", "--yaml-format", "turbogeom", "-o", manifest)
    assert _yaml(manifest)["turbogeom"] == 1
    assert pt.load(manifest).rows[0].blade_count == 19
    assert "19 blades" in _run(capsys, "info", snapshot)


def test_export_blade_skins_and_row(tmp_path, capsys):
    path = tmp_path / "skins.vtm"
    _run(capsys, "export", "stage35", "--format", "vtk", "--row", 1, "--blade-skins", "-o", path)
    sets = ET.parse(path).getroot().findall(".//DataSet")
    assert {item.attrib["name"] for item in sets} == {"lower", "upper"}
    for item in sets:
        _grid(tmp_path / item.attrib["file"], "0 32 0 128 0 0")


def test_s2m(tmp_path, capsys):
    recipe = tmp_path / "mesh.yaml"
    recipe.write_text(
        "paraturbo: 1\nkind: s2m\ncase: rotor37\nsettings: {axial_nodes: 31, span_nodes: 11}\n",
        encoding="utf-8",
    )
    mesh, plot = tmp_path / "mesh.vts", tmp_path / "mesh.png"
    summary = _run(capsys, "s2m", recipe, "-o", mesh, "--plot", plot)
    assert "cells" in summary and "300" in summary
    _grid(mesh, "0 30 0 10 0 0")
    _png(plot)
    assert "4000" in _run(capsys, "s2m", "rotor37")


def test_doe(tmp_path, small_machine, capsys):
    vector = pt.DesignVector.modification(small_machine, laws=("sweep",), stations=1)
    source = vector.to_yaml(tmp_path / "vector.yaml")
    output = tmp_path / "doe"
    plot = output / "samples.png"
    summary = _run(
        capsys, "doe", source, "-n", 4, "--method", "sobol", "--seed", 11,
        "--no-check", "--surfaces", "-o", output, "--plot", plot,
    )
    assert "sobol DOE" in summary and "4/4 valid" in summary
    records = _yaml(output / "doe.yaml")
    with np.load(output / "doe.npz", allow_pickle=False) as npz:
        assert npz["x"].shape == (4, 1)
        np.testing.assert_array_equal(npz["x"], records["arrays"]["x"])
        assert npz["surfaces"].shape == (4, 2, 17, 33, 3)
        assert np.isfinite(npz["surfaces"]).all()
    assert records["summary"]["valid"] == 4
    _png(plot)


@pytest.mark.parametrize(
    ("args", "diagnostic"),
    [
        (["info", "nonexistent_case_xyz"], "nonexistent_case_xyz"),
        (["info", "missing.yaml"], "existing geometry or YAML"),
        (["export", "rotor37", "--format", "invalid"], "invalid choice"),
        (["export", "missing.geomTurbo", "--format", "yaml"], "existing geometry or YAML"),
        (["export", "rotor37", "--format", "yaml", "--blade-skins"], "--format vtk"),
        (["doe", "missing.yaml"], "readable UTF-8 YAML"),
    ],
)
def test_errors(args, diagnostic, capsys):
    assert main(args) == 2
    err = capsys.readouterr().err
    assert diagnostic in err and "Traceback" not in err


def test_invalid_recipe_and_output(tmp_path, recipe, capsys):
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("broken: [", encoding="utf-8")
    assert main(["modify", str(invalid)]) == 2
    assert "readable UTF-8 YAML" in capsys.readouterr().err
    assert main(["modify", str(recipe), "-o", str(tmp_path / "out.csv")]) == 2
    assert ".geomTurbo, .yaml or .yml" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "expected"),
    [(["cases"], "rotor37"), (["--help"], "paraturbo"), (["info", "rotor37"], "36 blades")],
)
def test_module_entry_point(tmp_path, args, expected):
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "paraturbo", *args],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, encoding="utf-8", timeout=15, check=True,
    )
    assert expected in run.stdout
    assert not run.stderr


def test_console_entry_point():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert project["scripts"]["paraturbo"] == "paraturbo.cli:main"
