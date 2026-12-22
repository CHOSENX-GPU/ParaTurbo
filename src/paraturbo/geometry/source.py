# SPDX-License-Identifier: MIT
"""Legacy constructor spellings backed by the native Machine data model."""

from dataclasses import replace

from .machine import Blade, Machine, Row
from .machine import Segment as WallSegment

__all__ = ["GeometrySource", "SourceRow", "SourceBody", "WallSegment"]

_UNSET = object()


class SourceBody(Blade):
    """Accept the historic suction-first argument order without duplicating arrays."""

    __slots__ = ()

    def __init__(
        self, name, suction, pressure, tip_gap_m, hub_gap_m, extensions, te_hint=None, *, id="b0"
    ):
        """Map legacy arguments to the common blade layout."""
        super().__init__(id, name, pressure, suction, tip_gap_m, hub_gap_m, extensions, te_hint)


class SourceRow(Row):
    """Adapt original motion keywords, including dataclasses.replace calls."""

    __slots__ = ()

    def __init__(
        self,
        name=None,
        blade_count=None,
        file_rpm=_UNSET,
        omega_rad_s=_UNSET,
        motion_source="pending",
        bodies=(),
        *,
        id=None,
        label=None,
        periodicity=None,
        source_rpm=None,
        omega_z_rad_s=None,
    ):
        """Keep file motion separate from the selected operating speed."""
        from .sectional import _ids

        if name is not None:
            id = _ids([name])[0]
            label = name if name != id else None
        if len({b.id for b in bodies}) != len(bodies):
            bodies = tuple(replace(b, id=f"b{i}") for i, b in enumerate(bodies))
        super().__init__(
            id,
            periodicity if blade_count is None else blade_count,
            bodies,
            omega_z_rad_s if omega_rad_s is _UNSET else omega_rad_s,
            source_rpm if file_rpm is _UNSET else file_rpm,
            motion_source,
            label,
        )


class GeometrySource(Machine):
    """Compatibility constructor for original geomTurbo data and its template."""

    __slots__ = ()

    def __init__(
        self,
        name=None,
        rows=(),
        hub=(),
        shroud=(),
        sha256=None,
        publish=False,
        confidential=False,
        modified=False,
        _template=b"",
        *,
        id=None,
        origin_sha256="",
    ):
        """Preserve the source constructor and normalize row identifiers once."""
        from .sectional import _ids

        ids = _ids([r.name for r in rows])
        rows = tuple(
            r if r.id == key else replace(r, id=key, label=r.name)
            for r, key in zip(rows, ids, strict=True)
        )
        super().__init__(
            id if name is None else name,
            hub,
            shroud,
            rows,
            origin_sha256 if sha256 is None else sha256,
            publish,
            confidential,
            modified,
            _template,
        )
