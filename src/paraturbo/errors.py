# SPDX-License-Identifier: MIT
"""Report invalid inputs and failed preprocessing operations."""

import sys


def _ascii_text(text: str) -> str:
    """Escape non-ASCII characters in console text while preserving the input value."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


class ParaTurboError(ValueError):
    """Base class of all errors raised by ParaTurbo; a ValueError subclass."""

    def __str__(self) -> str:
        """Preserve text on Unicode streams and escape it for limited consoles."""
        message = BaseException.__str__(self)
        for stream in (sys.stdout, sys.stderr):
            encoding = getattr(stream, "encoding", None)
            if encoding:
                try:
                    message.encode(encoding)
                except (UnicodeEncodeError, LookupError):
                    return _ascii_text(message)
        return message


class SettingsError(ParaTurboError):
    """Identify an incompatible grid setting or physical parameter."""


class GeometryError(ParaTurboError):
    """Identify invalid metal surfaces or channel coordinates."""


class InvalidDesignError(ParaTurboError):
    """Identify a modified machine that fails a hard design check."""


class MeshingError(ParaTurboError):
    """Identify a grid construction that violates its physical constraints."""


class ConstraintConflictError(MeshingError):
    """Identify a mesh budget incompatible with its spacing constraints."""


class ExportError(ParaTurboError):
    """Identify an incomplete or unsupported solver input."""


class ReadError(ParaTurboError):
    """Identify an unreadable file or a missing solver quantity."""
