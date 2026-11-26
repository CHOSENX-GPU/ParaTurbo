import builtins
from dataclasses import replace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields.forward import row_edges
from paraturbo.grid.ops.metrics import nonadjacent_intersections


def test_tam_is_optional(monkeypatch):
    real_import = builtins.__import__

    def without_tam(name, *args, **kwargs):
        if name.split(".")[0] == "turboautomesh":
            raise ModuleNotFoundError("No module named 'turboautomesh'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tam)
    with pytest.raises(SettingsError, match="Install TurboAutoMesh separately"):
        pt.grid.flow_path_tam(None)


def _assert_traces_and_clearances(machine, mesh, gap_cells):
    for k, row in enumerate(machine.rows):
        first = mesh.interfaces[f"row{k}.LE"]
        last = mesh.interfaces[f"row{k}.TE"]
        lo = mesh.clearance_indices.get(f"row{k}.hub", 0)
        hi = mesh.clearance_indices.get(f"row{k}.tip", mesh.z.shape[1] - 1)
        core = np.linspace(0., 1., hi - lo + 1)
        _, le, te = row_edges(row, core)
        for i, edge in ((first, le), (last, te)):
            np.testing.assert_array_equal(mesh.z[i, lo:hi+1], edge[:, 0])
            np.testing.assert_array_equal(mesh.r[i, lo:hi+1], row.radius(edge[:, 0], core))

        rows = slice(first, last + 1)
        for gap, index, want, wall, clearance in (
            (row.hub_gap_m, lo, gap_cells, row.hub, slice(None, lo)),
            (row.tip_gap_m, hi, mesh.z.shape[1] - 1 - gap_cells, row.shroud, slice(hi+1, None)),
        ):
            if gap is None or max(gap) == 0:
                continue
            assert index == want
            np.testing.assert_allclose(mesh.r[rows, index], wall(mesh.z[rows, index]),
                                       rtol=0, atol=2e-12)
            radii, z = mesh.r[rows, clearance], mesh.z[rows, clearance]
            assert np.all(radii < wall(z) if index == lo else radii > wall(z))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["rotor67", "rotor37", "stage35", "tuda_glr"])
def test_public_automatic_tam_flowpath(name, request):
    pytest.importorskip("turboautomesh")
    machine = request.getfixturevalue(f"{name}_machine")
    mesh = pt.grid.flow_path_tam(machine, span_nodes=31)
    assert isinstance(mesh, pt.grid.MeridionalMesh)
    assert mesh.z.shape[1] == 31
    assert pt.grid.s2m_quality(mesh).min_signed_area_m2 > 0
    assert nonadjacent_intersections({"annulus": np.stack((mesh.z, mesh.r), axis=-1)}).count == 0
    for k in range(len(machine.rows) - 1):
        assert mesh.interfaces[f"row{k}.downstream"] == mesh.interfaces[f"row{k+1}.upstream"]
    if name == "tuda_glr":
        assert mesh.z[0].min() >= machine.metadata["domain"]["z_in"]
    _assert_traces_and_clearances(machine, mesh, 3)


def test_explicit_counts_and_varying_clearances(stage35_machine):
    pytest.importorskip("turboautomesh")
    from turboautomesh.operators.flowpath import FlowPathConfig

    machine = stage35_machine
    rotor, stator = machine.rows
    _, le, te = row_edges(stator, np.array([0., 1.]))
    hub_gap = (0.00067, 0.00082)
    hub = machine.hub.offset(hub_gap, (le[0, 0], te[0, 0]), 1)
    stator = replace(stator, hub_gap_m=hub_gap, walls={**stator.walls, "hub": hub})
    _, le, te = row_edges(rotor, np.array([0., 1.]))
    tip_gap = (0.00035, 0.00045)
    casing = machine.shroud.offset(tip_gap, (le[-1, 0], te[-1, 0]), -1)
    rotor = replace(rotor, tip_gap_m=tip_gap, walls={**rotor.walls, "shroud": casing})
    machine = replace(machine, rows=(rotor, stator))
    requested = (24, 36, 22, 36, 25)
    mesh = pt.grid.flow_path_tam(
        machine, requested, 31, config=FlowPathConfig(use_elliptic=False), gap_cells=4,
    )
    boundaries = [mesh.interfaces[label] for label in
                  ("inlet", "row0.LE", "row0.TE", "row1.LE", "row1.TE", "outlet")]
    assert tuple(np.diff(boundaries) + 1) == requested
    assert mesh.z.shape == (sum(requested) - len(requested) + 1, 31)
    _assert_traces_and_clearances(machine, mesh, 4)

    with pytest.raises(SettingsError, match="one axial count"):
        pt.grid.flow_path_tam(machine, (24, 36, 25))
    with pytest.raises(SettingsError, match="Increase span_nodes"):
        pt.grid.flow_path_tam(machine, span_nodes=4)

    closing_stator = replace(stator, hub_gap_m=(0.00067, 0.))
    closing_machine = replace(machine, rows=(rotor, closing_stator))
    with pytest.raises(GeometryError, match="clearance closes at one edge"):
        pt.grid.flow_path_tam(closing_machine)
