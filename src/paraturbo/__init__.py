# SPDX-License-Identifier: MIT
"""Blade geometry, body-force geometry fields and S2m grids for axial turbomachines.

The usual path is::

    import paraturbo as pt

    machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    fields = pt.blade_fields(machine)          # blockage factor, camber normal, ...
    skins = fields.reconstruct()               # blade surfaces back from the fields
    s2m = pt.grid.s2m(machine, skins)          # meridional mesh

Subpackages: :mod:`paraturbo.geometry`, :mod:`paraturbo.fields`, :mod:`paraturbo.grid`,
:mod:`paraturbo.export`, :mod:`paraturbo.turbo`, :mod:`paraturbo.plot` and
:mod:`paraturbo.cases`.
"""

from paraturbo import cases, design, export, fields, geometry, grid, law, plot, turbo
from paraturbo._data import data_path
from paraturbo._version import __version__
from paraturbo.cases import list_cases
from paraturbo.cases import load as load_case
from paraturbo.delivery import DomainContract, ExportReport, export_turboautomesh, export_turbobfm
from paraturbo.design.bfm_sensitivity import BFMJacobianResult, bfm_jacobian
from paraturbo.design.builder import ModificationResult, modify, sweep_lean
from paraturbo.design.checks import CheckLimits, CheckReport, check
from paraturbo.design.compare import Comparison, compare
from paraturbo.design.families import compare_families
from paraturbo.design.fit3d import FitResult, fit
from paraturbo.design.multi_blade import (
    add_splitter,
    assemble_tandem_row,
    chord_coverage_ratio,
    equivalent_solidity,
    split_to_tandem,
)
from paraturbo.design.pointset import PointSet
from paraturbo.design.sensitivity import (
    JacobianResult,
    SobolevMetric,
    check_adjoint_consistency,
    jacobian,
    sobolev_metric,
    sobolev_smooth_surface,
    surface_jvp,
    surface_vjp,
)
from paraturbo.design.subspace import ActiveSubspaceResult, active_subspace
from paraturbo.design.vector import DesignVector, DOEResult, ModalBasis
from paraturbo.errors import (
    ConstraintConflictError,
    ExportError,
    GeometryError,
    InvalidDesignError,
    MeshingError,
    ParaTurboError,
    ReadError,
    SettingsError,
)
from paraturbo.fields import blade_fields, family_blade_fields, reconstruct
from paraturbo.geometry import load
from paraturbo.recipes import replay

__all__ = [
    "ActiveSubspaceResult",
    "BFMJacobianResult",
    "CheckLimits",
    "CheckReport",
    "Comparison",
    "ConstraintConflictError",
    "DOEResult",
    "DesignVector",
    "DomainContract",
    "ExportError",
    "ExportReport",
    "FitResult",
    "GeometryError",
    "InvalidDesignError",
    "JacobianResult",
    "MeshingError",
    "ModalBasis",
    "ModificationResult",
    "ParaTurboError",
    "PointSet",
    "ReadError",
    "SettingsError",
    "SobolevMetric",
    "__version__",
    "active_subspace",
    "add_splitter",
    "assemble_tandem_row",
    "bfm_jacobian",
    "blade_fields",
    "cases",
    "check",
    "check_adjoint_consistency",
    "chord_coverage_ratio",
    "compare",
    "compare_families",
    "data_path",
    "design",
    "equivalent_solidity",
    "export",
    "export_turboautomesh",
    "export_turbobfm",
    "family_blade_fields",
    "fields",
    "fit",
    "geometry",
    "grid",
    "jacobian",
    "law",
    "list_cases",
    "load",
    "load_case",
    "modify",
    "plot",
    "reconstruct",
    "replay",
    "sobolev_metric",
    "sobolev_smooth_surface",
    "split_to_tandem",
    "surface_jvp",
    "surface_vjp",
    "sweep_lean",
    "turbo",
]
