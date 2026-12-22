import paraturbo as pt


def test_bundled_geometry():
    catalog = pt.cases.Catalog()
    assert len(list(catalog)) == 6
    machines = [catalog.read(name) for name in catalog]
    assert sum(len(m.rows) for m in machines) == 35
    assert sum(m.total_bodies for m in machines) == 37

def test_signed_speed_about_z():
    """N100 uses a shared shaft, with zero speed only on stationary rows."""
    machine = pt.read("nasa_74a")
    assert [round(row.rpm, 4) for row in machine.rows] == [
        0, 16042.3, 0, 16042.3, 0, 16042.3, 0
    ]
    assert pt.read("stage35").row().rpm == -17188.7
    assert pt.read("rotor37").row().rpm == -17188.7
