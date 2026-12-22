from paraturbo.visualization.server import Viewer


def test_verified_export():
    payload = dict(name="rotor67", row=0, body=0, x=[0.4] + [0.0] * 9)
    report = Viewer().evaluate("/verified", payload)
    assert report["file"] and report["gap"] <= 0.5e-6
