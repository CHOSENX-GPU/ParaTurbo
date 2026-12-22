# SPDX-License-Identifier: MIT
"""Blade geometry: readers, the machine data model, fitted surfaces and meridians."""

from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.azimuth import AzimuthalShear
from paraturbo.geometry.fit import BladeSurface, TrailingEdge
from paraturbo.geometry.loft import SectionLoft
from paraturbo.geometry.meridional import MeridionalSurface, meridian
from paraturbo.geometry.model import AxialMachine, BladeFamily, BladeRow, Machine, Wall
from paraturbo.geometry.readers import (
    load,
    read_igg_polylines,
    read_sections,
    read_turbogrid,
    read_yaml,
)
from paraturbo.geometry.source import GeometrySource, SourceBody, SourceRow, WallSegment
from paraturbo.geometry.stream import StreamSurface, meridional_distance
from paraturbo.geometry.validation import (
    GeometryIssue,
    contour_self_intersections,
    inspect_row_geometry,
)

from .sectional import read_machine as read

__all__ = [
    "AxialMachine",
    "AzimuthalShear",
    "BladeFamily",
    "BladeRow",
    "BladeSurface",
    "GeometryIssue",
    "GeometrySource",
    "Machine",
    "MeridionalSurface",
    "SectionLoft",
    "SourceBody",
    "SourceRow",
    "StreamSurface",
    "TrailingEdge",
    "Wall",
    "WallSegment",
    "contour_self_intersections",
    "inspect_row_geometry",
    "load",
    "meridian",
    "meridional_distance",
    "read",
    "read_igg_polylines",
    "read_sections",
    "read_turbogrid",
    "read_yaml",
    "span_cut",
]
