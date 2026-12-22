"""Build the static viewer with the same Python sources as the installed package."""

import json
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(exist_ok=True, parents=True)
CASES = ("stage35", "rotor37", "rotor67", "nasa_hecc", "nasa_74a", "ge_e3")


def bundle(name, files):
    """Use explicit paths so the research catalog cannot enter Pages."""
    with ZipFile(OUT / name, "w", ZIP_DEFLATED) as archive:
        for path, label in files:
            archive.write(path, label)


pkg = ROOT / "src/paraturbo"
bundle(
    "core.zip",
    ((p, p.relative_to(pkg.parent)) for p in pkg.rglob("*") if p.suffix in {".py", ".yaml"}),
)
for key in CASES:
    folder = ROOT / "data" / key
    bundle(
        key + ".zip",
        (
            (p, p.relative_to(folder))
            for p in folder.rglob("*")
            if p.is_file() and p.name != "README.md"
        ),
    )
shutil.copytree(
    ROOT / "examples",
    OUT / "examples",
    dirs_exist_ok=True,
    ignore=shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__"),
)
for name in ("worker.js", "bridge.py", "formats.html"):
    shutil.copyfile(ROOT / "web" / name, OUT / name)
page = (ROOT / "ParaTurbo.html").read_text("utf8")
assert set(json.loads(page.split("const D = ")[1].split(";\n")[0])["names"]) == set(CASES)
shutil.copyfile(ROOT / "docs/assets/logo.svg", OUT / "logo.svg")
shutil.copyfile(ROOT / "data/rotor67/source/rotor67.geomTurbo", OUT / "rotor67.geomTurbo")
for key in CASES:
    assert (OUT / (key + ".zip")).stat().st_size > 0
style = (ROOT / "web/site.css").read_text("utf8")
scripts = "\n".join((ROOT / "web" / name).read_text("utf8")
                    for name in ("workspace.js", "site.js"))
page = page.replace(
    "</head>",
    '<link rel="icon" href="logo.svg">'
    f"<style>{style}</style><script>{scripts}</script></head>",
)
(OUT / "index.html").write_text(page, encoding="utf8")
