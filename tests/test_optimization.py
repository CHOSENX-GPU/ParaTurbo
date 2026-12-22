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


def test_viewer_tradeoff_and_surrogate_replay():
    from paraturbo.design.functionals import curvature_smoothness_functional
    from paraturbo.visualization.server import Viewer

    viewer = Viewer()
    strip = viewer.strip("rotor67", 0, 0)
    x = strip.design.pack(sweep=0.4)
    payload = dict(name="rotor67", row=0, body=0, x=x.tolist(), minimum=0.95)
    target = strip(x).xyz

    def score(point):
        surface = strip(point)
        loss = 1e6 * np.mean(np.sum((surface.xyz - target) ** 2, axis=-1))
        energy = curvature_smoothness_functional(point, surface)[0] * 1e6
        return loss, energy

    front = viewer.evaluate("/pareto", payload)
    points = np.asarray(front["values"])
    assert len(points) >= 2
    assert (np.diff(points[:, 0]) > 0).all() and (np.diff(points[:, 1]) < 0).all()
    np.testing.assert_allclose([score(z) for z in front["x"]], points, atol=1e-12)
    for model in ("rbf", "kriging"):
        run = viewer.evaluate("/surrogate", dict(payload, model=model, axes=[0, 2], n_samples=24))
        assert run["actual"] < run["best_value"]
        np.testing.assert_allclose(score(run["candidate"])[0], run["actual"], atol=1e-12)
        np.testing.assert_array_equal(np.delete(run["candidate"], [0, 2]), np.delete(x, [0, 2]))
