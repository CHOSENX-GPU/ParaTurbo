import numpy as np

import paraturbo as pt


def test_directional_derivative():
    design = pt.Design.standard(pt.read("rotor67"))
    x = design.pack(sweep=0.4, twist=-0.2)
    strip = design.physical(span=13, chord=33)
    h = 1e-4
    fd = (strip(x + h * x).xyz - strip(x - h * x).xyz) / (2 * h)
    result = strip(x)
    np.testing.assert_allclose(result.jvp(x), fd, atol=1e-10, rtol=1e-5)
    np.testing.assert_allclose(x @ result.vjp(fd), np.sum(result.jvp(x) * fd), atol=1e-14)
