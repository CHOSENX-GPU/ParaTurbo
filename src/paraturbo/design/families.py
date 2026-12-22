# SPDX-License-Identifier: MIT
"""Compare camber and thickness models on the same physical or source sections."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
import yaml
from numpy.typing import NDArray

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.model import AxialMachine

from .section import SectionFit, camber, edges, fit_section
from .section import thickness as widths
from .section.direct import DualCSTSection
from .section.fit import _check_width_edge, _direct_family

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_CAMBERS = (
    camber.MetalAngleSpline,
    camber.DCP,
    camber.SlopeIntegral,
    camber.Parabola,
    camber.MCA,
    camber.CircularArc,
    camber.NACA65Mean,
    camber.CurvatureSpline,
)
_WIDTHS = (widths.BSpline, widths.DCP, widths.CST, widths.DCA, widths.NACA65, widths.SmoothPeak)
_Family = str | type


def _resolve(value: _Family, choices: tuple[type, ...]) -> type:
    for cls in choices:
        if value is cls or (
            isinstance(value, str) and value.replace("_", "").casefold() == cls.__name__.casefold()
        ):
            return cls
    raise GeometryError(
        f"Unknown family {value!r}. Choose from {[cls.__name__ for cls in choices]}."
    )


@dataclass(frozen=True)
class _Target:
    station: int | None
    span: float
    radius: float
    points: NDArray
    hints: NDArray


def _target(ps: NDArray, ss: NDArray, span: float, station: int | None) -> _Target:
    # Orient both sides from LE to TE before unwrapping relative to the same LE.
    ps, ss = (p if p[0, 2] < p[-1, 2] else p[::-1] for p in (ps, ss))
    xyz = np.vstack((ps, ss))
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    radius = float(r.mean())
    z = xyz[:, 2]
    # Both sides share one meridional arc-length origin, including any
    # local turnback of a rounded edge.
    support, idx, inv = np.unique(z, return_inverse=True, return_index=True)
    length = np.r_[0.0, np.cumsum(np.hypot(np.diff(support), np.diff(r[idx])))]
    m = length[inv] - length[inv[0]]
    theta = np.arctan2(xyz[:, 1], xyz[:, 0])
    # Wrap the first sample onto the same branch on both sides even across +/-pi.
    phase = np.angle(np.exp(1j * (theta - theta[0])))
    angle = np.r_[np.unwrap(phase[: len(ps)]), np.unwrap(phase[len(ps) :])]
    p, s = np.split(np.column_stack((m, r * angle)), [len(ps)])
    return _Target(
        station, float(span), radius, np.vstack((p, s[::-1])), (p[[0, -1]] + s[[0, -1]]) / 2
    )


def _source_targets(source: dict, spans: Sequence[float] | None) -> list[_Target]:
    pairs = list(zip(source["pressure"], source["suction"], strict=True))
    radii = np.array([np.hypot(*np.vstack(pair)[:, :2].T).mean() for pair in pairs])
    extent = np.ptp(radii)
    fractions = (radii - radii.min()) / extent if extent else np.zeros_like(radii)
    indices = (
        range(len(pairs))
        if spans is None
        else dict.fromkeys(int(np.argmin(abs(fractions - s))) for s in spans)
    )
    return [_target(*pairs[i], fractions[i], i) for i in indices]


@dataclass(frozen=True, repr=False)
class FamilyComparison:
    """Fits and scalar records in station-major order.

    Distances in table records use mm and percent fitted chord. Unprefixed
    errors are symmetric. The two directions have equal weight.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> c = compare_families(load("rotor37"), spans=[.5], families=["parabola"])
    >>> len(c.table())
    1
    """

    machine: str
    row: int
    section_source: str
    fits: tuple[SectionFit, ...]
    _records: tuple[dict, ...]

    def table(self) -> list[dict]:
        """Return independent per-station scalar records (mm, % chord, s).

        Examples
        --------
        With a completed result::

            first_station = comparison.table()[0]
        """
        return [record.copy() for record in self._records]

    def summary(self) -> str:
        """Report converged fit count and the range of symmetric mean errors in mm.

        Examples
        --------
        With a completed result::

            print(comparison.summary())
        """
        means = [r["mean_mm"] for r in self._records]
        return (
            f"{self.machine} row {self.row}: {sum(f.converged for f in self.fits)}/"
            f"{len(means)} converged, symmetric mean {min(means):.4f}–{max(means):.4f} mm"
        )

    def __repr__(self) -> str:
        """Display the number of completed fits and measured accuracy."""
        return f"FamilyComparison({self.summary()})"

    def plot(self, ax: "Axes | None" = None, **kw: object) -> "Figure":
        """Plot symmetric mean error (mm) against span (%) by family pair.

        Examples
        --------
        With a completed result::

            fig = comparison.plot(linewidth=1)
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for family in dict.fromkeys(r["family"] for r in self._records):
            rows = sorted(
                (r for r in self._records if r["family"] == family), key=lambda r: r["span"]
            )
            ax.plot(
                [100 * r["span"] for r in rows],
                [r["mean_mm"] for r in rows],
                **{"label": family, "marker": "o", **kw},
            )
        ax.set(xlabel="Span (%)", ylabel="Symmetric mean deviation (mm)")
        ax.legend()
        return ax.figure

    def to_dict(self) -> dict:
        """Serialize compact measurements, excluding geometry and point arrays.

        Examples
        --------
        With a completed result::

            rows = comparison.to_dict()["records"]
        """
        return {
            "machine": self.machine,
            "row": self.row,
            "section_source": self.section_source,
            "records": self.table(),
        }

    def to_yaml(self, path: str | Path) -> None:
        """Save the compact comparison as UTF-8 YAML.

        Examples
        --------
        With a completed result::

            comparison.to_yaml("comparison.yaml")
        """
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def compare_families(
    machine: AxialMachine,
    row: int = 0,
    *,
    spans: Sequence[float] | None = None,
    families: Sequence[_Family | tuple[_Family, _Family]] | None = None,
    thickness: _Family | Sequence[_Family] = "bspline",
    section_source: Literal["physical", "source"] = "physical",
    iterations: int = 100,
    samples: int = 101,
    global_start: bool | Literal["auto"] = "auto",
    tolerance: float = 1e-6,
    fit_joins: bool = False,
) -> FamilyComparison:
    """Fit each requested camber/thickness pair to identical planar samples.

    Parameters
    ----------
    machine, row : Machine, int
        Current machine and zero-based blade row.
    spans : sequence of float, optional
        Physical fractions in [0, 1]. With source data, select nearest original
        mean-radius stations and record their actual fractions. None selects
        all source stations or equally spaced physical cuts at the row's span count.
    families : sequence, optional
        Camber names/classes, explicit (camber, thickness) pairs, or direct
        section families ("dual_cst", "suction_thickness"). Defaults to all
        eight camber families.
    thickness : str, type or sequence
        Combine each standalone camber choice with each thickness choice.
        DualCST uses its own weights and is fitted once per target.
    section_source : {"physical", "source"}
        Cut the current trimmed metal, or use provenance polylines.
        Both use meridional arc length and local radius times relative azimuth.
    iterations, samples, global_start, tolerance, fit_joins
        Controls passed to fit_section for each independent fit.

    Returns
    -------
    FamilyComparison
        Fits, symmetric and directional errors, edge locations, conditioning and runtime.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> c = compare_families(load("rotor67"), spans=[.5], families=["metal_angle_spline"])
    >>> c.table()[0]["span"]
    0.5
    """
    if (
        not isinstance(machine, AxialMachine)
        or type(row) is not int
        or not 0 <= row < len(machine.rows)
    ):
        raise GeometryError("Supply a Machine and an existing zero-based blade row.")
    blade = machine.rows[row]
    try:
        eta = None if spans is None else np.asarray(spans, dtype=float)
    except (ValueError, TypeError) as exc:
        raise GeometryError("Supply a sequence of numeric span fractions in [0, 1].") from exc
    if eta is not None and (eta.ndim != 1 or not len(eta) or not np.all((eta >= 0) & (eta <= 1))):
        raise GeometryError("Supply one or more finite span fractions in [0, 1].")
    choices = _CAMBERS if families is None else families
    if isinstance(choices, (str, type)):
        choices = [choices]
    thicknesses = [thickness] if isinstance(thickness, (str, type)) else thickness
    pairs = []
    tail = _resolve(blade.te_type, (edges.Round, edges.Cut, edges.Sharp))
    for item in choices:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise GeometryError("Supply explicit family pairs as (camber, thickness).")
            raw = [item]
        else:
            raw = (
                [(item, None)]
                if _direct_family(item) is DualCSTSection
                else [(item, width) for width in thicknesses]
            )
        for c, t in raw:
            direct = _direct_family(c)
            if direct is DualCSTSection:
                if t is not None:
                    raise SettingsError("Choose standalone DualCST; it uses tied CST weights.")
                pairs.append((direct, None))
            else:
                law = _resolve(t, _WIDTHS)
                _check_width_edge(law, tail)
                pairs.append((direct or _resolve(c, _CAMBERS), law))
    if not pairs:
        raise GeometryError("Choose at least one camber and thickness pair.")

    if section_source == "source":
        try:
            source = machine.source_sections(row)
        except (KeyError, ValueError) as exc:
            raise GeometryError(
                "No source sections for this row. Use section_source='physical'."
            ) from exc
        targets = _source_targets(source, eta)
    elif section_source == "physical":
        if eta is None:
            eta = np.linspace(0, 1, len(blade.surface.span))
        u = (1 - np.cos(np.linspace(0, np.pi, 129))) / 2
        targets = [
            _target(*(span_cut(blade, side, u, e)[0] for side in ("pressure", "suction")), e, None)
            for e in eta
        ]
    else:
        raise GeometryError("Choose section_source='physical' or 'source'.")

    fits, records = [], []
    for target in targets:
        for c, t in dict.fromkeys(pairs):
            start = perf_counter()
            camber_name = c.__name__.removesuffix("Section")
            thickness_name = camber_name if t is None else t.__name__
            fit = fit_section(
                target.points,
                c,
                t or widths.BSpline,
                edge_hints=target.hints,
                iterations=iterations,
                samples=samples,
                global_start=global_start,
                tolerance=tolerance,
                fit_joins=fit_joins,
                te=tail if _direct_family(c) else None,
            )
            record = {
                "span": target.span,
                "station": target.station,
                "radius_m": target.radius,
                "camber": camber_name,
                "thickness": thickness_name,
                "family": camber_name if t is None else f"{camber_name}+{thickness_name}",
                "status": fit.status,
                "converged": fit.converged,
                "cond_j": fit.cond_j,
                "cond_j_geometry": fit.diagnostics["cond_j_geometry"],
                "cond_j_geometry_before_release": fit.diagnostics["cond_j_geometry_before_release"],
                "n_active": len(fit.diagnostics["stages"][-1]["parameters"]),
                "nfev": fit.iterations,
                "n_params": len(fit.parameter_names),
                "seconds": perf_counter() - start,
                "le_max_mm": fit.le_max_m * 1e3,
                "te_max_mm": fit.te_max_m * 1e3,
                "le_station": fit.le_station,
                "te_station": fit.te_station,
            }
            for prefix, d in (
                ("", fit.symmetric),
                ("data_to_model_", fit.deviation),
                ("model_to_data_", fit.model_to_data),
            ):
                record.update(
                    {
                        prefix + key: value
                        for key, value in (
                            ("mean_mm", d.mean * 1e3),
                            ("rms_mm", d.rms * 1e3),
                            ("max_mm", d.maximum * 1e3),
                            ("mean_percent", d.mean_percent),
                            ("rms_percent", d.rms_percent),
                            ("max_percent", d.max_percent),
                        )
                    }
                )
            fits.append(fit)
            records.append(record)
    return FamilyComparison(machine.name, row, section_source, tuple(fits), tuple(records))
