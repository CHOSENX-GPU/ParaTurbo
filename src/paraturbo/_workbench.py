# SPDX-License-Identifier: MIT
"""Small bridges from public numerical objects to optional interactive views."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .errors import SettingsError
from .geometry import read
from .geometry.machine import Machine as GeometrySource

if TYPE_CHECKING:
    from paraturbo.visualization import Study
    from paraturbo.visualization.html import View


def sectional_source(target) -> GeometrySource:
    """Resolve an unmodified source, path or registered name, in that order."""
    if isinstance(target, GeometrySource):
        return target
    if not isinstance(target, (str, Path)):
        raise SettingsError("Use a source from pt.read(), a file path, or a registered case.")
    path = Path(target).expanduser()
    if path.exists() or path.name != str(target) or path.suffix:
        return read(path)
    from .geometry.sectional import _registered

    return _registered(str(target), allow_yaml=False)


def study(source, row: int | str = 0) -> Study:
    """Create a reproducible set of intrinsic blade modifications.

    Parameters
    ----------
    source : str, path-like or GeometrySource
        Registered case, geomTurbo, manifest or the result of pt.read().
    row : int or str
        Zero-based index or row name. Each program starts from the same baseline.

    Returns
    -------
    Study
        Mapping from experiment IDs to immutable programs. Use skin() for the
        continuous model and modified() to transport the edit to the native file.

    Examples
    --------
    >>> import paraturbo as pt
    >>> series = pt.study("rotor67")
    >>> "B01" in series
    True
    >>> series.modified("B01", amplitude=0) is series.source
    True
    """
    from paraturbo.visualization import Study

    return Study(sectional_source(source), row=row)


def explore(source, row: int | str = 0, *, mode="blade", output=None, title=None) -> View:
    """Build a self-contained interactive view for Jupyter or a local browser.

    Parameters
    ----------
    source : str, path-like, GeometrySource, Study, mapping or StageStacking
        Measured geometry, registered case or prepared experiment. For a
        multi-machine view pass a mapping from labels to cases or studies.
    row : int or str
        Zero-based index or row name for the single-row editor.
    mode : {'blade', 'stage'}
        One blade row with a parameter sweep or a two-row sweep and bow editor.
    output : path-like, optional
        Save one portable HTML file. The file includes the source geometry.
    title : str, optional
        Displayed machine name.

    Returns
    -------
    View
        Displays inline in a trusted notebook. Call save(path) for an HTML file.

    Examples
    --------
    >>> import paraturbo as pt
    >>> view = pt.explore("stage35", mode="stage")
    >>> view.title
    'stage35'
    """
    from paraturbo.visualization.html import build

    result = build(source, row=row, mode=mode, title=title)
    if output is not None:
        result.save(output)
    return result
