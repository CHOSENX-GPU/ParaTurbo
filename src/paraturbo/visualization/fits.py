# SPDX-License-Identifier: MIT
"""Inverse representations and exact endpoint constraints in the intrinsic chart."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu
from scipy.special import comb

from paraturbo.cagd import Net
from paraturbo.errors import GeometryError

from .program import Program


def _basis(x, degree):
    j = np.arange(degree + 1)
    return comb(degree, j) * x[:, None] ** j * (1 - x[:, None]) ** (degree - j)


def _least_squares(basis, data):
    coeff = np.linalg.lstsq(basis, data.T, rcond=None)[0]
    return (basis @ coeff).T


def _angle_fit(net: Net, camber: bool):
    """Fit an interior residual with both end angles exactly anchored."""
    skin = net.skin
    axis = skin.surface.chord
    u = np.unique(net.u)
    t = np.r_[u, skin.end - u]
    xyz = skin.surface.control
    basis = BSpline.design_matrix(t, axis.knots, axis.degree)
    p, s = np.split((basis @ xyz[..., 2].T).T, 2, axis=1)

    def endpoint(y):
        return (1 - u) * y[:, :1] + u * y[:, -1:]

    b = u * (1 - u)
    if camber:
        center = (s + p) * 0.5
        half = (s - p) * 0.5
        c = endpoint(center) + _least_squares(_basis(u, 6) * b[:, None], center - endpoint(center))
        h = endpoint(half) + _least_squares(
            _basis(u, 6) * np.sqrt(b)[:, None], half - endpoint(half)
        )
        fit = (c - h, c + h)
    else:
        # Independent angular sides have the same number of free coefficients.
        mat = _basis(u, 6) * np.sqrt(b)[:, None]
        fit = tuple(endpoint(v) + _least_squares(mat, v - endpoint(v)) for v in (p, s))
    samples = np.zeros_like(xyz[..., 2])
    for k, sign in enumerate((1, -1)):
        cols = net.t[0] <= 1.0 if sign > 0 else net.t[0] >= skin.end - 1
        index = np.searchsorted(u, net.u[0, cols])
        samples[:, cols] = (fit[k] - (p, s)[k])[:, index]
    a = BSpline.design_matrix(net.t[0], axis.knots, axis.degree)
    field = splu(a.tocsc()).solve(samples.T).T
    # Preserve the value and the first two derivatives at both joins. A fit
    # with fixed position alone can reverse the entering tangent of a thin nose.
    # Blend the correction over the outer 8% of each side in Greville space.
    edges = np.unique([0., 1., skin.end-1, skin.end])
    fixed = np.zeros(axis.size,dtype=bool)
    for side in ("left","right"):
        for derivative in (0,1,2):
            fixed |= np.any(axis.matrix(edges,derivative,limit=side)!=0,axis=0)
    width = .08
    x = np.clip(np.minimum(net.u,1-net.u)/width,0,1)
    field *= x**3 * (10+x*(-15+6*x))
    field[:,fixed] = 0.
    return net.translate(lean=field)


def _seam(net: Net, order: int):
    """Minimum-norm change of the endpoint poles enforcing C1/C2/C3 in the chart."""
    a = net.skin.surface.chord
    if a.degree < order or a.size < 2 * order + 2 or not np.all(net.skin.surface.weights == 1):
        raise GeometryError("Use an unweighted cubic net with enough free seam controls.")
    d = np.stack([a.matrix(0, j) - a.matrix(net.skin.end, j) for j in range(1, order + 1)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    c = net.poles
    # Both seam poles (0 and -1) are fixed. Mirroring i gives -1-i.
    adjacent = np.arange(1, order + 1)
    free = np.r_[adjacent, -1 - adjacent]
    rhs = np.einsum("ij,sjk->isk", d, c - c[:, :1], optimize=True)
    correction = -np.linalg.lstsq(d[:, free], rhs.reshape(order, -1), rcond=None)[0]
    field = np.zeros_like(c)
    field[:, free] = correction.reshape(len(free), len(c), 3).swapaxes(0, 1)
    jets = np.einsum("ij,sjk->isk", d, c + field - c[:, :1], optimize=True)
    return field, dict(order=order, before=float(abs(rhs).max()), after=float(abs(jets).max()))


def _chordal(net: Net):
    """Translate each polar control by the midpoint loss between adjacent span anchors."""
    x = net.poles
    r, t = x[..., 1], x[..., 2]
    half = 0.5 * (r[:-1] + r[1:])
    # Difference of squares avoids catastrophic loss on nearly aligned anchors.
    chord = (
        np.hypot(
            r[:-1] * np.cos(t[:-1]) + r[1:] * np.cos(t[1:]),
            r[:-1] * np.sin(t[:-1]) + r[1:] * np.sin(t[1:]),
        )
        * 0.5
    )
    loss = r[:-1] * r[1:] * np.sin(0.5 * np.diff(t, axis=0)) ** 2 / (half + chord)
    field = np.zeros_like(x)
    field[:-1, :, 1] -= 0.5 * loss
    field[1:, :, 1] -= 0.5 * loss
    field[[0, -1], :, 1] *= 2
    return field, float(loss.max())


def fit_programs(net: Net):
    """Yield seven real alternative fits or endpoint modifications."""
    yield Program(
        "A01",
        "中弧线与厚度",
        "分别拟合周向中弧线和半厚度，固定两端角度",
        _angle_fit(net, True),
        instrument="fit",
    )
    yield Program(
        "A02",
        "双面拟合",
        "压力面和吸力面各用 7 个系数，保留前尾缘",
        _angle_fit(net, False),
        instrument="fit",
    )
    d, loss = _chordal(net)
    yield Program(
        "A03",
        "弦割缩径",
        "比较相邻控制点在笛卡尔坐标和柱坐标下的中点半径",
        d,
        instrument="fit",
        detail=dict(midpoint_loss_m=loss),
    )
    for k in range(1, 4):
        delta, info = _seam(net, k)
        yield Program(
            "A0" + str(k + 3),
            f"前缘 C{k} 接合",
            [
                "在前缘匹配两侧的一阶导数",
                "保留一阶连续，同时匹配二阶导数",
                "将两侧前三阶导数约束到相同值",
            ][k - 1],
            delta,
            focus="le",
            instrument="comb",
            detail=info,
        )
    # Local control over the approach to a sharp, round or finite trailing edge.
    t = np.clip((net.u - 0.77) / 0.23, 0.0, 1.0)
    tail = t**3 * (10 + t * (-15 + 6 * t))
    yield Program(
        "A07",
        "尾缘过渡",
        "后 23% 弦段逐渐增加周向半厚度，最大增幅 6%",
        net.thickness(0.06 * tail),
        focus="te",
        instrument="comb",
    )
