# SPDX-License-Identifier: MIT
"""Versioned local files for the intrinsic chart. No Python objects in the archive."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from paraturbo.errors import ExportError, ReadError, SettingsError

from .skin import Skin
from .spline import Basis, Surface

_SPEC = "paraturbo.skin/1"
_UNITS = ["m", "m", "rad"]
_PAYLOAD = "control.npz"


def _pack(skin):
    op = skin.surface
    data = dict(
        control=op.control,
        weights=op.weights,
        span_knots=op.span.knots,
        chord_knots=op.chord.knots,
        degree=np.array([op.span.degree, op.chord.degree], dtype=np.int64),
        stations=skin.stations,
        pressure=skin.pressure,
        suction=skin.suction,
    )
    if skin.source_parameters is not None:
        rows = [line for side in skin.source_parameters for line in side]
        data.update(
            fractions=np.concatenate(rows),
            offsets=np.cumsum([0, *map(len, rows)], dtype=np.int64),
        )
    return data


def _native(data):
    if "fractions" not in data and "offsets" not in data:
        return None
    n = len(data["stations"])
    off, v = data["offsets"], data["fractions"]
    if (
        off.shape != (2 * n + 1,)
        or off.dtype.kind != "i"
        or v.ndim != 1
        or off[0] != 0
        or off[-1] != len(v)
        or np.any(off[1:] <= off[:-1])
    ):
        raise ReadError("Invalid ragged station offsets.")
    lines = np.split(v, off[1:-1])
    return tuple(lines[:n]), tuple(lines[n:])


def _digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def save(skin, directory, source_sha256):
    """Store coordinates and their basis together in a fresh directory."""
    target = Path(directory).expanduser()
    if target.exists():
        raise ExportError("Choose a new directory for the control net.")
    if source_sha256 is not None and (
        not isinstance(source_sha256, str) or not re.fullmatch("[a-f0-9]{64}", source_sha256)
    ):
        raise SettingsError("Use the lowercase SHA-256 digest of the input or omit it.")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as scratch:
            tmp = Path(scratch) / "model"
            tmp.mkdir()
            np.savez_compressed(tmp / _PAYLOAD, **_pack(skin))
            with (tmp / _PAYLOAD).open("rb") as stream:
                checksum = _digest(stream)
            lines = [
                f'schema = "{_SPEC}"',
                'coordinates = ["z", "r", "theta"]',
                'units = ["m", "m", "rad"]',
                f'file = "{_PAYLOAD}"',
                f'sha256 = "{checksum}"',
                "publish = false",
                "confidential = true",
            ]
            if source_sha256 is not None:
                lines.append(f'source_sha256 = "{source_sha256}"')
            (tmp / "skin.toml").write_text("\n".join(lines) + "\n", encoding="utf8")
            tmp.rename(target)
    except OSError as exc:
        raise ExportError(f"Cannot save a new control net at {target}: {exc}") from exc
    return target / "skin.toml"


def load(path):
    """Check the schema and digest before reconstructing any surface."""
    manifest = Path(path).expanduser()
    if manifest.is_dir():
        manifest /= "skin.toml"
    try:
        meta = tomllib.loads(manifest.read_text(encoding="utf8"))
        if (
            meta["schema"] != _SPEC
            or meta["coordinates"] != ["z", "r", "theta"]
            or meta["units"] != _UNITS
            or meta["file"] != _PAYLOAD
        ):
            raise ReadError("Unexpected skin schema, payload name, axis order or units.")
        with (manifest.parent / _PAYLOAD).open("rb") as stream:
            if _digest(stream) != meta["sha256"]:
                raise ReadError("Control net SHA-256 mismatch. Check the associated skin.toml.")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                data = {name: archive[name] for name in archive.files}
        p, q = data["degree"]
        net = Surface(
            Basis(data["span_knots"], p),
            Basis(data["chord_knots"], q),
            data["control"],
            data["weights"],
        )
        return Skin(net, data["stations"], data["pressure"], data["suction"], _native(data))
    except ReadError:
        raise
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as exc:
        raise ReadError(f"Cannot load the control net from {manifest}: {exc}") from exc
