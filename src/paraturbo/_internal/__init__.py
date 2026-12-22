# SPDX-License-Identifier: MIT
"""Internal helpers without a stable interface."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def readonly(value: ArrayLike) -> NDArray:
    """Copy numeric data into immutable storage, preserving shape and dtype."""
    a = np.asarray(value)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
