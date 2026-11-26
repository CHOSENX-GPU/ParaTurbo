# SPDX-License-Identifier: MIT
"""Check blade Mach number with both directions of rotation."""

import numpy as np
import pytest

from paraturbo.turbo import compute_tip_mach_number, compute_tip_mach_number_real


@pytest.mark.parametrize("speed_unit", ["rpm", "omega"])
@pytest.mark.parametrize("sign", [1, -1])
def test_tip_mach_numbers_use_speed_magnitude(speed_unit: str, sign: int) -> None:
    rpm, radius, sound_speed = 16043.0, 0.25, 342.0
    omega = 2 * np.pi * rpm / 60
    spin = {speed_unit: sign * (rpm if speed_unit == "rpm" else omega)}
    mach = compute_tip_mach_number(r_ref=radius, **spin)
    mach_real = compute_tip_mach_number_real(r_ref=radius, soundspeed=sound_speed, **spin)
    assert mach == pytest.approx(omega * radius / np.sqrt(1.4 * 287 * 288.15))
    assert mach_real == pytest.approx(omega * radius / sound_speed)
    assert mach > 0 and mach_real > 0
