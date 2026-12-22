# SPDX-License-Identifier: MIT
"""Inline the same tested HTML assets for an offline notebook or local file."""

from __future__ import annotations

import base64
import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from paraturbo._workbench import sectional_source
from paraturbo._workbench import study as prepare_study
from paraturbo.design.stacking import StageStacking
from paraturbo.errors import SettingsError

from .compiler import ShowcaseCompiler, compressed, native_input
from .stage import build_stage
from .study import Study

_WEB = Path(__file__).with_name("web")


@dataclass(frozen=True, slots=True)
class View:
    """Local interactive view containing a copy of the input geometry.

    Parameters
    ----------
    title : str
        Human-readable machine name.
    html : str
        Offline HTML payload. Treat it as private whenever the input is private.
    """

    title: str
    html: str = field(repr=False)

    def save(self, path) -> Path:
        """Save this local document as a UTF-8 HTML file."""
        p = Path(path).expanduser()
        if p.suffix.lower() not in (".html", ".htm"):
            raise SettingsError("Use an .html or .htm output path.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.html, encoding="utf-8")
        return p

    def _repr_html_(self):
        """Isolate scripts, keyboard focus, styles and downloads from the notebook."""
        caption = html.escape(self.title, quote=True)
        body = html.escape(self.html, quote=True)
        return (
            f'<iframe title="{caption}" sandbox="allow-scripts allow-downloads" '
            'style="border:0;width:100%;height:780px;max-height:92vh" '
            f'srcdoc="{body}"></iframe>'
        )


def _inline(document, scripts):
    icon = base64.b64encode((_WEB / "mark.svg").read_bytes()).decode("ascii")
    image = "data:image/svg+xml;base64," + icon

    def style(match):
        return "<style>" + (_WEB / match[1]).read_text(encoding="utf-8") + "</style>"

    def script(match):
        key = match[1]
        body = scripts.get(key)
        if body is None:
            body = (_WEB / key).read_text(encoding="utf-8")
        return "<script>" + body.replace("</script", "<\\/script") + "</script>"

    doc = re.sub(r'<link rel="stylesheet" href="(?:assets|studio)/([\w.-]+)">', style, document)
    doc = re.sub(r'<script src="(?:assets|viewer|studio)/([\w.-]+)"></script>', script, doc)
    return re.sub(r"(assets|studio)/mark\.svg", image, doc)


def _blade(source, title, row):
    many = isinstance(source, Mapping) and not isinstance(source, Study)
    if many and not source:
        raise SettingsError("Supply at least one measured geometry.")
    entries = source.items() if many else ((title, source),)
    data, labs = {}, []
    for i, (label, target) in enumerate(entries):
        if many and (not isinstance(label, str) or not label.strip()):
            raise SettingsError("Use nonempty display names for the collection.")
        study = target if isinstance(target, Study) else prepare_study(target, row)
        name = label or study.source.name
        key = f"blade_{i}" if many else "blade"
        record = ShowcaseCompiler().compile(study, key=key, name=name)
        if isinstance(target, str) and re.fullmatch(r"[A-Za-z0-9_-]+", target):
            if not Path(target).exists():
                record["registry"] = target
        native = bool(not study.source.modified and study.source._template)
        record["canExport"] = native
        labs.append(
            dict(
                id=record["id"],
                origin=key,
                name=name,
                caption=f"{len(study)} 个方案",
                choices=[{k: a[k] for k in ("key", "title", "peak")} for a in record["tests"]],
            )
        )
        data[record["id"]] = compressed(record)
        if native:
            data["native_" + key] = compressed(native_input(study))
    ws = dict(
        cases=[],
        labs=labs,
        home=labs[0]["id"] + "/B01",
        publish=False,
        confidential=True,
    )
    data["workspace"] = ws
    # Keep user-supplied labels out of HTML and script syntax.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    scripts = {"workspace.js": f"Object.assign(window.ATLAS, {payload});"}
    caption = (title or "ParaTurbo") if many else name
    return View(caption, _inline((_WEB / "index.html").read_text(encoding="utf-8"), scripts))


def build(source, *, row=0, mode="blade", title=None):
    """Construct an isolated view without launching a server or a browser."""
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise SettingsError("Supply a nonempty display title.")
    if isinstance(source, StageStacking):
        mode = "stage"
    if mode == "blade":
        return _blade(source, title, row)
    if mode != "stage":
        raise SettingsError("Select mode='blade' or mode='stage'.")
    stage = source if isinstance(source, StageStacking) else StageStacking(sectional_source(source))
    name = title or stage.source.name
    with TemporaryDirectory() as folder:
        p = build_stage(folder, {"stage": (name, stage)})
        assets = p.parent / "assets"
        setup = (assets / "inputs.js").read_text(encoding="utf-8").replace("<", "\\u003c")
        setup += (assets / "record-stage.js").read_text(encoding="utf-8")
        doc = _inline(p.read_text(encoding="utf-8"), {"inputs.js": setup})
    return View(name, doc)
