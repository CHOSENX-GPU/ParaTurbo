import paraturbo as pt


def test_rotor_contacts():
    design = pt.Design.standard(pt.read("rotor67"))
    strip = design.physical(span=13, chord=33)
    assert not strip.check(design.pack(sweep=0.4, twist=-0.2)).contacts
