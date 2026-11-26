import hashlib
import shutil

import pytest

import paraturbo as pt
from paraturbo.errors import ReadError

PUBLIC = ["rotor67", "rotor67_closed", "rotor37", "stage35", "tuda_glr"]


def test_every_bundled_file_matches_its_checksum():
    data = pt.data_path("README.md").parent
    sums = sorted(data.glob("*/SHA256SUMS"))
    assert {p.parent.name for p in sums} == {"rotor67", "rotor37", "stage35", "tuda_glr"}
    count = 0
    for path in sums:
        for line in path.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == digest, name
            count += 1
    assert count == 291


@pytest.mark.parametrize("name", PUBLIC)
def test_public_cases_load_with_declared_rows(name, monkeypatch, tmp_path):
    monkeypatch.setenv("PARATURBO_PRIVATE_CASES", str(tmp_path))
    case = pt.cases.info(name)
    assert case.tier == "bundled" and case.sha256 is not None and case.licence
    assert len(pt.cases.load(name).rows) == case.rows


def test_private_registry_is_merged_and_checked(monkeypatch, tmp_path):
    source = pt.data_path("rotor67/rotor67.geomTurbo")
    shutil.copyfile(source, tmp_path / "demo.geomTurbo")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / "registry.yaml").write_text(
        f"cases:\n  demo:\n    rows: 1\n    geometry: demo.geomTurbo\n    sha256: {digest}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PARATURBO_PRIVATE_CASES", str(tmp_path))
    names = [c.name for c in pt.cases.list_cases()]
    assert names[: len(PUBLIC)] == PUBLIC and names[-1] == "demo"
    assert "demo" not in [c.name for c in pt.cases.list_cases(include_private=False)]
    assert pt.cases.info("demo").tier == "private"
    assert pt.cases.load("demo").rows[0].blade_count == 22
    with (tmp_path / "demo.geomTurbo").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ReadError, match="SHA-256"):
        pt.cases.load("demo")


def test_private_entries_need_a_checksum_and_cannot_shadow(monkeypatch, tmp_path):
    monkeypatch.setenv("PARATURBO_PRIVATE_CASES", str(tmp_path))
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "cases:\n  nosum:\n    rows: 1\n    geometry: nosum.geomTurbo\n", encoding="utf-8"
    )
    with pytest.raises(ReadError, match="sha256"):
        pt.cases.list_cases()
    registry.write_text(
        "cases:\n  rotor37:\n    rows: 1\n    geometry: x\n    sha256: 0\n", encoding="utf-8"
    )
    with pytest.raises(ReadError, match="replace a public case"):
        pt.cases.list_cases()
    registry.unlink()
    with pytest.raises(KeyError, match="available"):
        pt.cases.info("nope")
