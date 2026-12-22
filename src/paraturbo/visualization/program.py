# SPDX-License-Identifier: MIT
"""Reusable, side-effect-free study programs on measured blade geometry."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paraturbo.cagd import Pose, Skin, Spindle
from paraturbo.cagd.spline import _array, _frozen
from paraturbo.errors import SettingsError


@dataclass(frozen=True, slots=True, eq=False)
class Program:
    """A named continuous geometric experiment on one blade family.

    Parameters
    ----------
    key, title, caption
        Stable engine-independent identifier and short user-facing labels.
    field : ndarray, optional
        Displacement of intrinsic poles at amplitude 1, in m, m and rad.
    family : int
        Zero-based index of the moving family.
    spindle, angle
        Optional exact spatial rotation in rad instead of a pole edit.
    alternate : ndarray, optional
        A second net field using the same baseline and sampling.
    focus, instrument, detail
        Preferred edge or whole section, displayed quantity and measured metadata.

    Examples
    --------
    >>> # p = study["B01"]
    >>> # xyz = p.xyz(skin, .5, "pressure", span, chord)
    """

    key: str
    title: str
    caption: str
    field: NDArray | None = None
    family: int = 0
    spindle: Spindle | None = None
    angle: float = 0.0
    alternate: NDArray | None = None
    focus: Literal["full", "le", "te"] = "full"
    instrument: str = "shape"
    detail: dict = dataclass_field(default_factory=dict)

    def __post_init__(self):
        """Select exactly one kind of motion."""
        if (self.field is None) == (self.spindle is None):
            raise SettingsError("Choose either a pole field or an exact spindle rotation.")
        if self.spindle is not None:
            if self.alternate is not None:
                raise SettingsError("A spindle cannot carry an alternate pole edit.")
            object.__setattr__(self, "angle", float(_array(self.angle, "rotation", ())))
        else:
            field = _array(self.field, "pole edit")
            if field.ndim != 3 or field.shape[-1] != 3:
                raise SettingsError("Use pole increments of shape (span, contour, 3).")
            object.__setattr__(self, "field", _frozen(field))
            if self.alternate is not None:
                alt = _array(self.alternate, "alternate pole edit", field.shape)
                object.__setattr__(self, "alternate", _frozen(alt))

    def apply(self, skin: Skin, amplitude=1.0, *, alternate=False) -> Skin | Pose:
        """Map one finite real amplitude to a new chart or an exact rigid pose."""
        if not isinstance(alternate, (bool, np.bool_)):
            raise SettingsError("Select an alternate using a Boolean flag.")
        if alternate and self.alternate is None:
            raise SettingsError("The selected program has no paired alternative.")
        t = float(_array(amplitude, "amplitude", ()))
        if not t:
            return skin
        if self.spindle is not None:
            return Pose(skin, self.spindle, t * self.angle)
        return skin.with_delta(t * (self.alternate if alternate else self.field))

    def xyz(self, skin: Skin, amplitude, side, span, chord, *, alternate=False):
        """Evaluate the actual surface. Angles are applied after cylindrical embedding."""
        return self.apply(skin, amplitude, alternate=alternate).grid(side, span, chord)
