# SPDX-License-Identifier: MIT
"""Studies bind a measured row and its immutable geometric programs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
from itertools import chain
from types import MappingProxyType

from paraturbo import cagd
from paraturbo.geometry.machine import Machine

from .fits import fit_programs
from .modes import mode_programs
from .motion import mechanical_programs, shape_programs
from .program import Program
from .sensitivity import response_programs


def _refined(body):
    skin = cagd.Skin.fit(body)
    net = skin.surface
    # With two material sections, a spanwise bump on the two end poles
    # would vanish. Knot insertion increases design freedom, not fit data.
    while net.span.size < 7:
        spans = net.span.greville
        lo, hi = max(zip(spans[:-1], spans[1:], strict=True), key=lambda p: p[1] - p[0])
        net = net.insert(0, (lo + hi) / 2)
    return replace(skin, surface=net)


class Study(Mapping[str, Program]):
    """Study a single measured row using common intrinsic coordinates.

    Parameters
    ----------
    source : Machine
        Result of paraturbo.read(). Input coordinates are never altered.
    row : int or str
        Index or native row identifier. Secondary bodies retain their phase.

    Examples
    --------
    >>> # study = Study(pt.read(case), row=0)
    >>> # edited = study.skin("B01", amplitude=.7)
    """

    def __init__(self, source: Machine, row: int | str = 0):
        """Construct the row and its programs on the same reference basis."""
        self.source = source
        self.row = source.row(row)
        self.index = source.rows.index(self.row)
        self.nets = tuple(cagd.Net(_refined(b)) for b in self.row.bodies)
        self.count = self.row.blade_count
        net = self.nets[0]
        gap = self.row.bodies[0].tip_gap_m
        self.shroud = cagd.Meridian.interpolate(source.wall("shroud"))
        self.hub = cagd.Meridian.interpolate(source.wall("hub"))
        gap_m = None if gap is None else (gap[0] + gap[1]) / 2
        entries = chain(
            fit_programs(net),
            shape_programs(net, self.count),
            mechanical_programs(self.nets, self.count),
            mode_programs(net),
            response_programs(net, self.count, wall=self.shroud, gap=gap_m),
        )
        self._programs = MappingProxyType({p.key: p for p in entries})

    def __getitem__(self, key):
        """Look up the complete parameterized experiment."""
        return self._programs[key]

    def __iter__(self) -> Iterator[str]:
        """Yield identifiers in presentation order."""
        return iter(self._programs)

    def __len__(self):
        """Count primary programs, excluding paired alternatives."""
        return len(self._programs)

    def skin(self, key, amplitude=1.0, *, alternate=False):
        """Return a new skin or an exact rigid pose without any refitting."""
        op = self[key]
        return op.apply(self.nets[op.family].skin, amplitude, alternate=alternate)

    def modified(self, key, amplitude=1.0, *, alternate=False):
        """Transport only the change to original source stations for geomTurbo export.

        These coordinates preserve original source ordering. Between native
        samples, use skin() for continuous evaluation and Cartesian STEP fitting.
        """
        op = self[key]
        model = self.skin(key, amplitude, alternate=alternate)
        origin = self.nets[op.family].skin
        if model is origin:
            return self.source
        body = self.row.bodies[op.family]
        if isinstance(model, cagd.Pose):
            updates = {
                side: tuple(model.spindle.rotate(p, model.angle) for p in getattr(body, side))
                for side in ("pressure", "suction")
            }
        else:
            updates = origin._transfer(body, model)
        return self.source._with_bodies({(self.index, op.family): updates})
