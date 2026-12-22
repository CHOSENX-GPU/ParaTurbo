# SPDX-License-Identifier: MIT
"""Meridional overview of a machine and its trimmed rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from paraturbo.geometry._cuts import row_edges
from paraturbo.geometry.model import AxialMachine

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def plot_machine(machine: AxialMachine, ax: Axes | None = None, **kw) -> Figure:
    """Plot the channel and blade rows in metres, passing kwargs to the row polygons.

    Examples
    --------
    >>> import paraturbo as pt
    >>> fig = plot_machine(pt.cases.load("rotor67"), alpha=.3)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    for name, wall in machine.walls.items():
        ax.plot(*wall.points.T, label="casing" if name == "shroud" else name)
    for row in machine.rows:
        _, le, te = row_edges(row, np.linspace(0, 1, 21))
        hub = np.linspace(le[0, 0], te[0, 0], 65)
        tip = np.linspace(te[-1, 0], le[-1, 0], 65)
        polygon = np.vstack(
            (
                le[::-1],
                np.column_stack((hub, row.hub(hub))),
                te,
                np.column_stack((tip, row.casing(tip))),
            )
        )
        ax.fill(*polygon.T, **{"alpha": 0.35, "label": row.name, **kw})
    ax.set(xlabel="z (m)", ylabel="r (m)", aspect="equal")
    ax.legend()
    return ax.figure
