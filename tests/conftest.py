# SPDX-License-Identifier: MIT
"""Shared reference machines for tests that do not mutate case geometry."""

import pytest

from paraturbo.cases import load
from paraturbo.fields import BladeFields, BladeSkins, blade_fields
from paraturbo.geometry import Machine
from paraturbo.grid import MeridionalMesh, s2m


@pytest.fixture(scope="session")
def rotor67_machine() -> Machine:
    """Load the bundled rotor67 geometry once per test session."""
    return load("rotor67")


@pytest.fixture(scope="session")
def rotor37_machine() -> Machine:
    """Load the bundled rotor37 geometry once per test session."""
    return load("rotor37")


@pytest.fixture(scope="session")
def stage35_machine() -> Machine:
    """Load the bundled stage35 geometry once per test session."""
    return load("stage35")


@pytest.fixture(scope="session")
def tuda_glr_machine() -> Machine:
    """Load the bundled tuda_glr geometry once per test session."""
    return load("tuda_glr")


@pytest.fixture(scope="session")
def rotor67_fields(rotor67_machine: Machine) -> BladeFields:
    """Sample the reference Rotor 67 blade fields once per session."""
    return blade_fields(rotor67_machine)


@pytest.fixture(scope="session")
def rotor67_skins(rotor67_fields: BladeFields) -> BladeSkins:
    """Reconstruct the reference Rotor 67 metal once per session."""
    return rotor67_fields.reconstruct()


@pytest.fixture(scope="session")
def rotor67_legacy_mesh(rotor67_machine: Machine, rotor67_skins: BladeSkins) -> MeridionalMesh:
    """Build the default legacy mesh once for read-only comparisons and exports."""
    return s2m(rotor67_machine, rotor67_skins)
