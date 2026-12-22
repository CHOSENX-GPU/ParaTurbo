import numpy as np

import paraturbo as pt


def test_replay(tmp_path):
    machine = pt.read("rotor67")
    design = pt.Design.standard(machine)
    x = design.pack(sweep=0.4, twist=-0.2)
    file = tmp_path / "design.json"
    design.save(file, x)
    other, y = pt.Design.load(machine, file)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(
        other.physical(span=13, chord=33)(y).xyz,
        design.physical(span=13, chord=33)(x).xyz,
        rtol=0,
        atol=1e-14,
    )
