# SPDX-License-Identifier: MIT
"""Physical ring and face response programs, on fixed meridional query points."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar

from paraturbo import cagd
from paraturbo.errors import GeometryError

from .program import Program


def ring_grid(skin, count, ns=9, nu=13):
    """Build an interior grid with material seeds and fixed physical (z, r) targets."""
    s = np.linspace(0.12, 0.88, ns)[:, None]
    u = np.linspace(0.13, 0.87, nu)[None, :]
    x = skin.surface(s, u)
    y = skin.surface(s, skin.end - u)
    p = np.stack(np.broadcast_arrays(s, u), axis=-1)
    seed = np.stack((p, p * [1.0, -1.0] + [0.0, skin.end]), axis=-2)
    return cagd.intersect(skin, (x[..., :2] + y[..., :2]) * 0.5, count, seed=seed)


def clearance_test(skin, count, wall, gap):
    """Resolve a fixed face crossing the offset shroud at the midchord foot."""
    mid = (skin.surface(1.0, 0.5)[:2] + skin.surface(1.0, skin.end - 0.5)[:2]) / 2
    t = np.linspace(0, 1, 513)
    i = np.argmin(np.linalg.norm(wall.at(t).point - mid, axis=1))

    def distance(x):
        return float(np.sum((wall.at(x).point - mid) ** 2))

    result = minimize_scalar(
        distance,
        method="bounded",
        bounds=(t[max(0, i - 2)], t[min(len(t) - 1, i + 2)]),
        options={"xatol": 1.0e-14},
    )
    if not result.success:
        raise GeometryError("The midchord wall foot could not be determined.")
    xi = result.x
    pos = wall.at(xi)
    edge = pos.point - np.array([[4 * gap], [0.0]]) * pos.normal

    def face(delta):
        cut = cagd.TrimLine(wall, gap + delta, -1)
        return cagd.open_face(skin, count, edge, upper=cut, seeds=(0.5, xi))

    offsets = np.linspace(0.0, 1.0e-6, 9)
    faces = [face(t) for t in offsets]
    base = faces[0]
    adjoint = base.vjp().gaps[1]
    forward = base.jvp(np.zeros_like(skin.surface.control), gaps=[0.0, 1.0])
    if not np.isfinite(forward) or not forward:
        raise GeometryError("The requested face has no measurable clearance response.")
    geometry = dict(
        cut_zr_m=edge.tolist(),
        gap_m=gap,
        wall_parameter=xi,
        area_m2=[v.area for v in faces],
        offsets_m=offsets.tolist(),
        cut_fraction=[v.interval[1] for v in faces],
        normal=pos.normal.tolist(),
        forward_m=forward,
        reverse_m=adjoint,
        adjoint_rel=abs(forward - adjoint) / abs(forward),
    )
    return pos.normal, geometry


def _step(net, count, ring, gb, gn):
    """Smooth the pole gradient, fix the seam and require positive predicted response."""
    adj = ring.vjp(gb, gn)
    radius = net.poles[..., 1]
    direction = adj.control.copy()
    direction[..., 2] /= radius**2
    width = (max(0.5, len(net.s) * 0.05), max(0.5, net.t.shape[1] * 0.018), 0.0)
    direction = gaussian_filter(direction, sigma=width, mode="nearest")
    direction[:, [0, -1]] = 0.0
    # Common physical scale for angular and linear pole directions.
    physical = direction.copy()
    physical[..., 2] *= radius
    scale = np.max(np.linalg.norm(physical, axis=-1))
    if scale <= 0:
        raise GeometryError("A zero sensitivity cannot define a direction.")
    direction *= 0.0005 * np.median(net.chord) / scale
    derivative = ring.jvp(direction)
    fwd = float(np.sum(gb * derivative.b) + np.sum(gn * derivative.normal))
    rev = float(np.sum(adj.control * direction))
    if not fwd > 0:
        raise GeometryError("The regularized direction failed the directional derivative check.")

    def objective(op):
        return float(np.sum(gb * op.b) + np.sum(gn * op.normal))

    start = objective(ring)
    for step in range(12):
        trial = direction * 2.0**-step
        try:
            moved = cagd.intersect(
                net.skin.with_delta(trial), ring.query, count, seed=ring.parameters
            )
        except GeometryError:
            continue
        delta = objective(moved) - start
        if delta >= 0.5 * fwd * 2.0**-step:
            return trial, dict(
                initial=start,
                improvement=delta,
                predicted=fwd * 2.0**-step,
                adjoint_rel=abs(fwd - rev) / abs(fwd),
                backtracks=step,
            )
    raise GeometryError("No acceptable local step. Check the regularity of the selected rings.")


def response_programs(net, count, *, wall=None, gap=None):
    """Seven measured responses. Prescribed loads are geometric, not flow adjoints."""
    ring = ring_grid(net.skin, count)
    delta = net.thickness(0.035 * (1 - net.s**2))
    yield Program(
        "E01", "圆环求交", "在子午面选点，查看压力面和吸力面的两个交点", delta, instrument="ring"
    )
    c = net.translate(lean=0.006 * np.sin(np.pi * net.s) * np.sin(np.pi * net.u) ** 2)
    back = np.linalg.norm(ring.reconstruct() - cagd.cartesian(ring.mapping.jet.value), axis=-1)
    yield Program(
        "E02",
        "由开口还原叶面",
        "保留中弧相位和两侧次序，由通流比还原交点",
        c,
        instrument="inverse",
        detail=dict(recovery_m=float(back.max())),
    )
    grid = np.linspace(-1, 1, ring.b.shape[0])[:, None]
    u = np.linspace(-1, 1, ring.b.shape[1])[None, :]
    weight = np.exp(-3 * (grid**2 + u**2))
    weight /= weight.sum()
    for i, (name, about, index) in enumerate(
        (
            ("周向通流比", "增加中展附近的加权周向通流比", None),
            ("轴向法矢分量", "增大局部中弧单位法矢的轴向分量", 0),
            ("径向法矢分量", "增大局部中弧单位法矢的径向分量", 2),
            ("最窄开口", "通过平滑最小值改善开口较小的区域", "ks"),
        ),
        3,
    ):
        load = np.zeros_like(ring.normal)
        g = np.zeros_like(ring.b)
        if index is None:
            g = weight
        elif index == "ks":
            g = cagd.ks(ring.b, 0.005, minimum=True).gradient
        else:
            load[..., index] = weight
        step, detail = _step(net, count, ring, g, load)
        yield Program(f"E0{i}", name, about, step, instrument="adjoint", detail=detail)

    if gap is not None and gap > 0 and wall is not None:
        n, detail = clearance_test(net.skin, count, wall, gap)
        # The pole field illustrates a one-micrometre normal displacement.
        # The integration itself moves the trim on the original skin.
        field = np.zeros_like(net.poles)
        field[..., :2] = -1.0e-6 * net.s[..., None] ** 6 * n
        yield Program(
            "E07",
            "叶尖间隙",
            "固定控制面，间隙增加 1 μm。色图显示对应的法向位移",
            field,
            instrument="gap",
            detail=detail,
        )
    else:
        # No measured tip gap is assigned to a shrouded or unlabelled blade.
        delta = net.translate(lean=0.004 * net.s**3)
        yield Program(
            "E07", "叶尖偏转", "观察叶尖角度变化对中弧法矢的影响", delta, instrument="ring"
        )
