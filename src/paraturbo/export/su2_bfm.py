# SPDX-License-Identifier: MIT
"""Write blade fields as an SU2_BFM ``TABLE`` geometry file (legacy ten-field format 1.0.0).

The layout follows the TABLE reader of the SU2_BFM fork
(``SU2_CFD/src/numerics/bfm/table_geometry.cpp``): an eight-entry header, then one
``<radial section>`` per span station with one line per chord station. SU2_BFM also
needs a case file and an inventory that registers this file's SHA-256; those describe
a particular run and are produced in the SU2_BFM workflow, using :func:`su2_bfm_table_entry`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from paraturbo.errors import ExportError
from paraturbo.fields.forward import chart_gradient
from paraturbo.grid.ops.metrics import cell_fields

FORMAT = "legacy_ten_fields"
FORMAT_VERSION = "1.0.0"
VARIABLES = (
    "1:axial_coordinate 2:radial_coordinate 3:n_ax 4:n_tang 5:n_rad 6:blockage_factor "
    "7:dblockage_daxial 8:dblockage_dradial 9:x_LE 10:axial_chord"
)


def _edge_filled(normal: np.ndarray) -> np.ndarray:
    """Copy the nearest defined chord normal onto merged edge nodes (never used by SU2_BFM)."""
    if normal.ndim != 3 or normal.shape[-1] != 3 or normal.shape[1] < 2:
        raise ExportError("Supply TABLE normals with shape (span, chord >= 2, 3).")
    out = normal.copy()
    if not np.isfinite(out[:, 1:-1]).all():
        raise ExportError("The normal field is undefined away from the blade edges.")
    for j, k in ((0, 1), (-1, -2)):
        bad = ~np.isfinite(out[:, j]).all(axis=-1)
        out[bad, j] = out[bad, k]
    if not np.isfinite(out).all():
        raise ExportError("Supply at least one finite normal per chordwise line.")
    return out


def table_columns(fields) -> np.ndarray:
    """Return the ten TABLE columns on the (span, chord) chart.

    Parameters
    ----------
    fields : BladeFields

    Returns
    -------
    numpy.ndarray, shape (span, chord, 10)
        z and r (m), normal (axial, tangential, radial), blockage factor, its axial and
        radial derivative (1/m), leading-edge axial position and axial chord (m) of the
        span station.
    """
    z, r, b = fields.z, fields.r, fields.blockage_factor
    span, chi = fields.span, fields.chord
    if (z.ndim != 2 or min(z.shape) < 2 or r.shape != z.shape or b.shape != z.shape
            or fields.normal.shape != (*z.shape, 3)):
        raise ExportError("Supply matching TABLE coordinates, blockage and normals on a 2-D chart.")
    if (span.shape != (z.shape[0],) or chi.shape != (z.shape[1],)
            or any(not np.isfinite(x).all() or np.any(np.diff(x) <= 0) for x in (span, chi))):
        raise ExportError("TABLE span and chord stations must be finite and strictly increasing.")
    if any(not np.isfinite(x).all() for x in (z, r, b)):
        raise ExportError("TABLE coordinates and blockage must be finite.")
    if np.any(np.diff(z, axis=1) <= 0) or np.any(np.diff(r, axis=0) <= 0):
        raise ExportError(
            "TABLE needs increasing axial coordinates along chord and radii along span."
        )
    x_le = np.broadcast_to(z[:, :1], z.shape)
    chord = np.broadcast_to(z[:, -1:] - z[:, :1], z.shape)
    if np.any(r <= 0) or np.any((b <= 0) | (b > 1)):
        raise ExportError("TABLE needs positive radius and axial chord and 0 < b <= 1.")
    if not np.isfinite(fields.normal[b < 1]).all():
        raise ExportError("TABLE normals must be finite inside the metal.")
    normal = _edge_filled(fields.normal)
    if np.any(np.abs(np.linalg.norm(normal, axis=-1) - 1) > 1e-8):
        raise ExportError("TABLE normals must have unit length within 1e-8. Recompute the fields.")
    jacobian = cell_fields(np.stack((z.T, r.T), axis=-1), orientation=1)["folded"].T
    invalid = np.argwhere(~np.isfinite(jacobian) | (jacobian <= 0))
    if len(invalid):
        j, i = invalid[0]
        raise ExportError(
            f"TABLE cell (span={j}, chord={i}) has a nonpositive Jacobian. Check chart geometry."
        )
    try:
        gradient = chart_gradient(z, r, b, span, chi)
    except np.linalg.LinAlgError as exc:
        raise ExportError("TABLE chart gradients are singular. Check chart geometry.") from exc
    if not np.isfinite(gradient).all():
        raise ExportError("TABLE blockage gradients must be finite. Check chart geometry.")
    return np.stack(
        (z, r, normal[..., 0], normal[..., 1], normal[..., 2], b,
         gradient[..., 0], gradient[..., 1], x_le, chord),
        axis=-1,
    )


def write_su2_bfm_table(path: str | os.PathLike, fields, *, overwrite: bool = False) -> Path:
    """Write one blade row's fields as an SU2_BFM TABLE file.

    Parameters
    ----------
    path : str or os.PathLike
        Output file. Parent directories are created.
    fields : BladeFields
        Fields of one row from :func:`paraturbo.blade_fields`.
    overwrite : bool, optional
        Replace an existing TABLE file. Recompute its inventory hash after replacing it.

    Returns
    -------
    pathlib.Path
        The written file.

    Raises
    ------
    ExportError
        The file exists with overwrite disabled, or the TABLE cannot be written.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import paraturbo as pt
    >>> fields = pt.blade_fields(pt.cases.load("rotor67"))
    >>> out = pt.export.write_su2_bfm_table(pathlib.Path(tempfile.mkdtemp()) / "r67.dat", fields)
    >>> out.read_text().splitlines()[3]
    '[number of blade rows]'
    """
    path = Path(path)
    exists = f"{path.name} exists. Use overwrite=True to replace it and update its hash."
    if path.exists() and not overwrite:
        raise ExportError(exists)
    columns = table_columns(fields)
    n_span, n_chord = columns.shape[:2]
    header = {
        "[version inputfile]": FORMAT_VERSION,
        "[number of blade rows]": 1,
        "[row blade count]": fields.blade_count,
        "[rotation factor]": 1,
        "[number of tangential locations]": 1,
        "[number of data entries in chordwise direction]": n_chord,
        "[number of data entries in spanwise direction]": n_span,
        "[variable names]": VARIABLES,
    }
    lines = ["<header>"]
    for key, value in header.items():
        lines += [key, str(value)]
    lines += ["</header>", "<data>", "<blade row>", "<tang section>"]
    for j in range(n_span):
        lines.append("<radial section>")
        lines += [" ".join(f"{v:.17g}" for v in columns[j, i]) for i in range(n_chord)]
        lines.append("</radial section>")
    lines += ["</tang section>", "</blade row>", "</data>"]
    content = "\n".join(lines) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            staged = None
            try:
                with NamedTemporaryFile(
                    mode="w", dir=path.parent, encoding="ascii", newline="\n", delete=False
                ) as stream:
                    staged = Path(stream.name)
                    stream.write(content)
                staged.replace(path)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
        else:
            with path.open("x", encoding="ascii", newline="\n") as stream:
                stream.write(content)
    except FileExistsError as exc:
        raise ExportError(exists) from exc
    except OSError as exc:
        raise ExportError(f"Cannot write {path}. Check the TABLE destination.") from exc
    return path


def su2_bfm_table_entry(path: str | os.PathLike) -> dict:
    """Return the inventory fields SU2_BFM checks for a TABLE file.

    Parameters
    ----------
    path : str or os.PathLike
        A file written by :func:`write_su2_bfm_table`.

    Returns
    -------
    dict
        ``sha256``, ``format``, ``format_version`` and ``donor_shape`` (span, chord), to be
        placed with the run's case id and gap in the ``scheme_A.files`` inventory list.
    """
    data = Path(path).read_bytes()
    lines = data.decode("ascii").splitlines()
    span = int(lines[lines.index("[number of data entries in spanwise direction]") + 1])
    chord = int(lines[lines.index("[number of data entries in chordwise direction]") + 1])
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "donor_shape": [span, chord],
    }
