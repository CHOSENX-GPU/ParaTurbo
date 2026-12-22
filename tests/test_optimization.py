import numpy as np

import paraturbo as pt
from paraturbo.optimization import Problem


def test_inverse_design():
    design = pt.Design.standard(pt.read("rotor67"))
    x = design.pack(sweep=0.4, twist=-0.2)
    strip = design.physical(span=13, chord=33)
    target = strip(x).xyz.copy()
    problem = Problem(strip, 0 * x, area_min=0.96, thickness_min=0.96)

    def objective(vector, sample):
        delta = sample.xyz - target
        scale = 1e6 / (delta.size // 3)
        return float(scale * np.sum(delta**2)), sample.vjp(2 * scale * delta)

    result = problem.solve(0 * x, objective=objective, method="SLSQP")
    assert result.success and not problem.verify(result.x).contacts
    assert result.history[-1]["value"] < 1e-5
