# SPDX-License-Identifier: MIT
"""Parametric turbomachinery geometry. Start with read(), study() or explore().

Use design, cagd and export for specialized operations.
Public imports resolve on first use. No array library, GUI or
file registry is initialized by importing the top-level package alone.
"""

from importlib import import_module

_MODULES = (
    "optimization",
    "cagd",
    "cases",
    "design",
    "export",
    "fields",
    "geometry",
    "grid",
    "law",
    "plot",
    "turbo",
)
_OBJECTS = {
    "PhysicalBlade": "constraints.flow.PhysicalBlade",
    "Design": "design.parametric.Design",
    "Variable": "design.parametric.Variable",
    "ActiveSubspaceResult": "design.subspace.ActiveSubspaceResult",
    "BFMJacobianResult": "design.bfm_sensitivity.BFMJacobianResult",
    "CheckLimits": "design.checks.CheckLimits",
    "CheckReport": "design.checks.CheckReport",
    "Comparison": "design.compare.Comparison",
    "ConstraintConflictError": "errors.ConstraintConflictError",
    "DOEResult": "design.vector.DOEResult",
    "DesignVector": "design.vector.DesignVector",
    "DomainContract": "interfaces.delivery.DomainContract",
    "ExportError": "errors.ExportError",
    "ExportReport": "interfaces.delivery.ExportReport",
    "FitResult": "design.fit3d.FitResult",
    "GeometryError": "errors.GeometryError",
    "InvalidDesignError": "errors.InvalidDesignError",
    "JacobianResult": "design.sensitivity.JacobianResult",
    "MeshingError": "errors.MeshingError",
    "ModalBasis": "design.vector.ModalBasis",
    "ModificationResult": "design.builder.ModificationResult",
    "ParaTurboError": "errors.ParaTurboError",
    "PointSet": "design.pointset.PointSet",
    "ReadError": "errors.ReadError",
    "SettingsError": "errors.SettingsError",
    "SobolevMetric": "design.sensitivity.SobolevMetric",
    "active_subspace": "design.subspace.active_subspace",
    "add_splitter": "design.multi_blade.add_splitter",
    "assemble_tandem_row": "design.multi_blade.assemble_tandem_row",
    "bfm_jacobian": "design.bfm_sensitivity.bfm_jacobian",
    "blade_fields": "fields.blade_fields",
    "check": "design.checks.check",
    "check_adjoint_consistency": "design.sensitivity.check_adjoint_consistency",
    "chord_coverage_ratio": "design.multi_blade.chord_coverage_ratio",
    "compare": "design.compare.compare",
    "compare_families": "design.families.compare_families",
    "data_path": "_data.data_path",
    "equivalent_solidity": "design.multi_blade.equivalent_solidity",
    "explore": "_workbench.explore",
    "export_turboautomesh": "interfaces.delivery.export_turboautomesh",
    "export_turbobfm": "interfaces.delivery.export_turbobfm",
    "family_blade_fields": "fields.family_blade_fields",
    "fit": "design.fit3d.fit",
    "jacobian": "design.sensitivity.jacobian",
    "linearize": "design.operators.linearize",
    "list_cases": "cases.list_cases",
    "load": "geometry.load",
    "load_case": "cases.load",
    "match_surface": "design.matching.match_surface",
    "modify": "design.builder.modify",
    "read": "geometry.read",
    "read_machine": "geometry.sectional.read_machine",
    "Machine": "geometry.machine.Machine",
    "reconstruct": "fields.reconstruct",
    "replay": "io.recipes.replay",
    "sobolev_metric": "design.sensitivity.sobolev_metric",
    "sobolev_smooth_surface": "design.sensitivity.sobolev_smooth_surface",
    "split_to_tandem": "design.multi_blade.split_to_tandem",
    "study": "_workbench.study",
    "surface_jvp": "design.sensitivity.surface_jvp",
    "surface_vjp": "design.sensitivity.surface_vjp",
    "sweep_lean": "design.builder.sweep_lean",
}
__all__ = sorted(("__version__", *_MODULES, *_OBJECTS))


def __getattr__(name: str):
    """Load and cache a requested public symbol without eager numerical imports."""
    if name == "__version__":
        from pathlib import Path

        package = Path(__file__).resolve().parent
        project = package.parents[1] / "pyproject.toml"
        if package.parent.name == "src" and project.is_file():
            import tomllib

            value = tomllib.loads(project.read_text("utf8"))["project"]["version"]
        else:
            from importlib.metadata import version

            value = version(__name__)
    elif name in _MODULES or name in {"delivery", "flow", "interference", "recipes", "results"}:
        value = import_module("." + name, __name__)
    elif name in _OBJECTS:
        package, _, symbol = _OBJECTS[name].rpartition(".")
        value = getattr(import_module("." + package, __name__), symbol)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include unresolved public names in interactive completion."""
    return sorted(set(__all__).union(globals()))
