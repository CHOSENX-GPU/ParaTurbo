# SPDX-License-Identifier: MIT
"""Parametric blade design."""

from .bfm_sensitivity import BFMJacobianResult, bfm_jacobian
from .blade import (
    DualCSTBlade,
    ParametricBlade,
    ParametricModel,
    SectionLaws,
    SuctionThicknessBlade,
)
from .builder import Modifier
from .bumps import BSplineBump, BumpModifier, HicksHenneBump
from .channel import Channel, ChannelProtocol, RowGap, RowLayout, WallCurve
from .checks import CheckLimits, CheckReport, check
from .compare import Comparison
from .conventions import flow_to_machine, machine_to_flow, rotation_sign
from .families import FamilyComparison, compare_families
from .ffd import FFDModifier
from .field_blade import FieldBlade
from .fit3d import FitResult, StageError, fit
from .matching import MatchStep, SurfaceMatch, match_surface
from .modify import BladeModifier, CompositeModifier, EngineeringModifier, Modification
from .multi_blade import (
    add_splitter,
    assemble_tandem_row,
    chord_coverage_ratio,
    equivalent_solidity,
    split_to_tandem,
)
from .operators import SurfaceLinearization, linearize
from .pointset import PointSet
from .reduction import randomized_svd
from .section import (
    CurvatureSpline,
    Deviation,
    DualCSTSection,
    Section,
    SectionFit,
    SectionGeometry,
    SectionProperties,
    StreamSurface,
    SuctionThicknessSection,
    fit_section,
)
from .sensitivity import (
    JacobianResult,
    SobolevMetric,
    check_adjoint_consistency,
    jacobian,
    sobolev_metric,
    sobolev_smooth_surface,
    surface_jvp,
    surface_vjp,
)
from .spanlaw import SpanLaw
from .stacking import Compensation, StackingLaw, StageStacking
from .subspace import ActiveSubspaceResult, active_subspace
from .vector import DesignVector, DOEResult, ModalBasis

__all__ = [
    "ActiveSubspaceResult",
    "BFMJacobianResult",
    "BSplineBump",
    "BladeModifier",
    "BumpModifier",
    "Channel",
    "ChannelProtocol",
    "CheckLimits",
    "CheckReport",
    "Comparison",
    "Compensation",
    "CompositeModifier",
    "CurvatureSpline",
    "DOEResult",
    "DesignVector",
    "Deviation",
    "DualCSTBlade",
    "DualCSTSection",
    "EngineeringModifier",
    "FFDModifier",
    "FamilyComparison",
    "FieldBlade",
    "FitResult",
    "HicksHenneBump",
    "JacobianResult",
    "MatchStep",
    "ModalBasis",
    "Modification",
    "Modifier",
    "ParametricBlade",
    "ParametricModel",
    "PointSet",
    "RowGap",
    "RowLayout",
    "Section",
    "SectionFit",
    "SectionGeometry",
    "SectionLaws",
    "SectionProperties",
    "SobolevMetric",
    "SurfaceLinearization",
    "SurfaceMatch",
    "SpanLaw",
    "StackingLaw",
    "StageStacking",
    "StageError",
    "StreamSurface",
    "SuctionThicknessBlade",
    "SuctionThicknessSection",
    "WallCurve",
    "active_subspace",
    "add_splitter",
    "assemble_tandem_row",
    "bfm_jacobian",
    "check",
    "check_adjoint_consistency",
    "chord_coverage_ratio",
    "compare_families",
    "equivalent_solidity",
    "fit",
    "fit_section",
    "flow_to_machine",
    "jacobian",
    "linearize",
    "match_surface",
    "machine_to_flow",
    "randomized_svd",
    "rotation_sign",
    "sobolev_metric",
    "sobolev_smooth_surface",
    "split_to_tandem",
    "surface_jvp",
    "surface_vjp",
]
