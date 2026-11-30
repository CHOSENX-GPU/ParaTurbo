# SPDX-License-Identifier: MIT
"""Two-dimensional blade design and inverse fitting."""

from . import camber, edges, thickness
from .camber import DCP as DCPCamber
from .camber import (
    MCA,
    Camber,
    CircularArc,
    CurvatureSpline,
    MetalAngleSpline,
    NACA65Mean,
    Parabola,
    SlopeIntegral,
)
from .direct import DualCSTSection, SuctionThicknessSection
from .edges import Circle, CurvatureContinuous, CurvatureSlopeContinuous, Cut, Ellipse, Round, Sharp
from .fit import Deviation, SectionFit, fit_section
from .section import Section, SectionGeometry, SectionProperties, StreamSurface
from .thickness import CST, DCA, NACA65, BSpline, SmoothPeak, Thickness
from .thickness import DCP as DCPThickness

__all__ = [
    "BSpline",
    "CST",
    "Camber",
    "Circle",
    "CircularArc",
    "CurvatureContinuous",
    "CurvatureSlopeContinuous",
    "CurvatureSpline",
    "Cut",
    "DCA",
    "DCPCamber",
    "DCPThickness",
    "Deviation",
    "DualCSTSection",
    "Ellipse",
    "MCA",
    "MetalAngleSpline",
    "NACA65",
    "NACA65Mean",
    "Parabola",
    "Round",
    "Section",
    "SectionFit",
    "SectionGeometry",
    "SectionProperties",
    "Sharp",
    "SlopeIntegral",
    "SmoothPeak",
    "StreamSurface",
    "SuctionThicknessSection",
    "Thickness",
    "camber",
    "edges",
    "fit_section",
    "thickness",
]
