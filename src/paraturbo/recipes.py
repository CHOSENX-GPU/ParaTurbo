# SPDX-License-Identifier: MIT
"""Replay versioned blade modification and meridional mesh recipes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import yaml

from paraturbo import cases
from paraturbo.design.builder import (
    _STAGE_KEYS,
    CompositeModifier,
    Modifier,
    _checked,
    _operation_from_record,
)
from paraturbo.design.checks import _check_limits
from paraturbo.errors import ParaTurboError, ReadError, SettingsError
from paraturbo.geometry import load
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.grid import (
    BulbMesh,
    FlowConditions,
    FlowPathConfig,
    GapSpacing,
    MeridionalMesh,
    WallSpacing,
    s2m,
)
from paraturbo.results import _read_yaml

_MODIFIERS = ("engineering", "modify", "bumps", "ffd", "composite")


def _recipe_kind(data: Mapping) -> str:
    if not isinstance(data, Mapping) or type(data.get("paraturbo")) is not int:
        raise SettingsError("Supply a YAML mapping with 'paraturbo: 1' and a recipe kind.")
    if data["paraturbo"] != 1:
        raise SettingsError("Set the recipe schema version to 'paraturbo: 1'.")
    kind = data.get("kind", data.get("type"))
    if kind not in (*_MODIFIERS, "s2m"):
        raise SettingsError("Choose recipe kind 'engineering', 'modify', 'bumps', 'ffd', "
                            "'composite' or 's2m'.")
    return kind


def _validate_recipe_keys(data: Mapping, kind: str) -> None:
    allowed = {"paraturbo", "kind", "type", "baseline", "case", "path", "check"}
    if kind == "s2m":
        allowed.add("settings")
    else:
        allowed.update(("row", "limits"))
        if kind in ("engineering", "modify") and "settings" not in data:
            allowed.update((*_STAGE_KEYS, "operations", "stages"))
        elif kind == "composite":
            allowed.add("operations")
        elif kind in ("bumps", "ffd") and "settings" not in data:
            allowed.update(("args", "kwargs"))
        else:
            allowed.add("settings")
    unknown = data.keys() - allowed
    if unknown:
        keys = ", ".join(sorted(map(repr, unknown)))
        raise SettingsError(f"Unknown top-level {kind} recipe key(s): {keys}. Check the spelling.")


def _snapshot(data: Mapping) -> Machine:
    if type(data.get("paraturbo")) is not int or data["paraturbo"] != 1 or data.get("units") != "m":
        raise ReadError("Supply a paraturbo: 1 baseline snapshot with units: m.")
    try:
        rows = []
        for spec in data["rows"]:
            record = dict(spec)
            fitted = record.pop("surface")
            surface = BladeSurface.from_samples(
                fitted["span"], fitted["chord"], fitted["samples"], fitted["te_type"]
            )
            for layer in fitted["displacements"]:
                surface = surface.with_displacement(
                    layer["delta"], span=layer["span"], chord=layer["chord"]
                )
            walls = {key: Wall(points) for key, points in record.pop("walls").items()}
            rows.append(BladeRow(surface=surface, walls=walls, **record))
        sources = tuple({key: tuple(np.asarray(a, float) for a in arrays)
                         for key, arrays in record.items()} for record in data["source_sections"])
        return Machine(data["name"], {key: Wall(points) for key, points in data["walls"].items()},
                       tuple(rows), data["metadata"], sources)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ReadError(
            f"Correct the fitted geometry and source sections in the baseline: {exc}"
        ) from exc


def _baseline(data: Mapping, base_dir: str | Path | None = None) -> Machine:
    if "baseline" not in data and "case" in data:
        source = {"case": data["case"]}
    elif "baseline" not in data and "path" in data:
        source = {"path": data["path"]}
    else:
        source = data.get("baseline")
    if isinstance(source, Machine):
        return source
    if isinstance(source, str):
        source = {"path" if Path(source).suffix else "case": source}
    if not isinstance(source, Mapping):
        raise SettingsError("Supply a baseline snapshot, {'case': name} or {'path': file}.")
    if "paraturbo" in source:
        return _snapshot(source)
    if set(source) == {"case"} and isinstance(source["case"], str):
        return cases.load(source["case"])
    if set(source) == {"path"} and isinstance(source["path"], (str, Path)):
        path = Path(base_dir or ".") / source["path"]
        if path.suffix.lower() in (".yaml", ".yml"):
            return Machine.from_yaml(path)
        return load(path)
    raise SettingsError("Use a baseline snapshot, a registered case name, or a geometry path.")


def _spacing(data, factory, *, structured: bool = False):
    if data is None or isinstance(data, factory):
        return data
    if structured and isinstance(data, (tuple, list)):
        return tuple(_spacing(x, factory, structured=True) for x in data)
    if isinstance(data, Mapping):
        if structured and not (set(data) & factory.__dataclass_fields__.keys()):
            return {key: _spacing(value, factory, structured=True) for key, value in data.items()}
        return factory(**data)
    raise SettingsError(f"Supply a mapping of {factory.__name__} constructor settings.")


def _mesh(machine: Machine, settings: Mapping) -> MeridionalMesh | BulbMesh:
    if not isinstance(settings, Mapping):
        raise SettingsError("Supply a mapping of keyword settings for the s2m recipe.")
    options = dict(settings)
    for key, factory, structured in (
        ("endwalls", WallSpacing, True), ("clearances", GapSpacing, True),
        ("flow", FlowConditions, False), ("flowpath_config", FlowPathConfig, False),
    ):
        if key in options:
            options[key] = _spacing(options[key], factory, structured=structured)
    if options.get("bulb_seed") is not None:
        options["bulb_seed"] = {key: np.asarray(value)
                                for key, value in options["bulb_seed"].items()}
    return s2m(machine, **options)


def replay(recipe_or_path: Mapping | str | Path) -> Machine | MeridionalMesh | BulbMesh:
    """Replay a `paraturbo: 1` recipe from a mapping, UTF-8 YAML file, or YAML text.

    The recipe names a `kind` and a baseline. Modifier recipes accept a
    zero-based `row`, a boolean `check`, and named check `limits`.
    Engineering recipes use `Modifier.to_dict()` records, with either leading
    engineering laws and trailing operations or an ordered `stages` sequence.
    Bump and FFD recipes carry constructor `args`/`kwargs` or `settings`.
    Composite recipes contain ordered `operations`. S2m recipes pass `settings`
    to the mesher. Geometry paths are relative to the recipe file when supplied.

    Examples
    --------
    >>> m = replay({"paraturbo": 1, "kind": "modify", "case": "rotor37", "check": False})
    >>> len(m.rows)
    1
    """
    base_dir = None
    if isinstance(recipe_or_path, str) and "\n" in recipe_or_path:
        try:
            data = yaml.safe_load(recipe_or_path)
        except yaml.YAMLError as exc:
            raise ReadError("Correct the YAML syntax of the recipe.") from exc
    elif isinstance(recipe_or_path, (str, Path)):
        base_dir = Path(recipe_or_path).parent
        data = _read_yaml(recipe_or_path)
    else:
        data = recipe_or_path
    kind = _recipe_kind(data)
    _validate_recipe_keys(data, kind)
    check = data.get("check", True)
    if type(check) is not bool:
        raise SettingsError("Set recipe 'check' to true or false.")
    limits = _check_limits(data["limits"]) if "limits" in data else None
    try:
        if kind in ("engineering", "modify") and "settings" not in data:
            return Modifier.from_dict(data, base_dir=base_dir).build(check=check, limits=limits)
        machine = _baseline(data, base_dir)
        if kind == "s2m":
            return _mesh(machine, data.get("settings", {}))
        op = {**data, "kind": kind}
        if kind in ("bumps", "ffd") and "settings" not in data:
            op = {"kind": kind, "args": data.get("args", ()), "kwargs": data.get("kwargs", {})}
        operation = _operation_from_record(op)
        row = data.get("row", 0)
        modified = CompositeModifier((operation,)).apply(machine, row=row)
        return _checked(modified, row, check, limits=limits)
    except ParaTurboError:
        raise
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        raise SettingsError(f"Correct the settings in the {kind} recipe: {exc}") from exc
