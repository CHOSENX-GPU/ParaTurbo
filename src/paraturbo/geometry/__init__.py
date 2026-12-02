# SPDX-License-Identifier: MIT
"""Blade geometry: readers, the machine data model, fitted surfaces and meridians."""

from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.fit import BladeSurface, TrailingEdge
from paraturbo.geometry.meridional import MeridionalSurface, meridian
from paraturbo.geometry.model import BladeFamily, BladeRow, Machine, Wall
from paraturbo.geometry.readers import (
    load,
    read_igg_polylines,
    read_sections,
    read_turbogrid,
    read_yaml,
)
from paraturbo.geometry.stream import StreamSurface, meridional_distance
from paraturbo.geometry.validation import (
    GeometryIssue,
    contour_self_intersections,
    inspect_row_geometry,
)

__all__ = [
    "BladeFamily",
    "BladeRow",
    "BladeSurface",
    "GeometryIssue",
    "Machine",
    "MeridionalSurface",
    "StreamSurface",
    "TrailingEdge",
    "Wall",
    "contour_self_intersections",
    "inspect_row_geometry",
    "load",
    "meridian",
    "meridional_distance",
    "read_igg_polylines",
    "read_sections",
    "read_turbogrid",
    "read_yaml",
    "span_cut",
]
