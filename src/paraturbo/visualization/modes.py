# SPDX-License-Identifier: MIT
"""Paired displacement modes from the same localized pole perturbations."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from paraturbo.cagd import Net, hicks_henne
from paraturbo.cagd.skin import _embed_jvp
from paraturbo.design.sensitivity import _surface_fe
from paraturbo.errors import GeometryError

from .program import Program


def _population(net):
    """Construct a deterministic basis of localized span and chord perturbations."""
    fields = []
    for s in (0.15, 0.5, 0.85):
        for u in (0.09, 0.27, 0.5, 0.72, 0.91):
            shape = hicks_henne(net.s, s, 2) * hicks_henne(net.u, u, 5)
            fields.append(net.translate(lean=shape * net.chord / net.reference_radius))
            fields.append(net.translate(sweep=shape * net.chord))
    return np.stack(fields)


def _motion(net, fields, nspan=17, nchord=65):
    """Exact Cartesian derivative of the cylindrical embedding at the baseline."""
    s = np.linspace(0, 1, nspan)
    u = (1 - np.cos(np.linspace(0, np.pi, nchord))) / 2
    y = net.skin.surface
    chart = np.stack([y.grid(s, t) for t in (u, net.skin.end - u)])
    velocity = np.stack([y.grid(s, t, control=fields) for t in (u, net.skin.end - u)], axis=1)
    xyz = np.stack([net.skin.grid(k, s, u) for k in ("pressure", "suction")])
    return xyz, _embed_jvp(chart, velocity)


def _modal_pairs(net, n=6):
    source = _population(net)
    xyz, velocity = _motion(net, source)
    fe = _surface_fe(xyz, True)
    count = len(source)
    v = velocity.reshape(count, -1, 3)
    degrees = fe.average @ v.transpose(1, 0, 2).reshape(len(fe.gid), -1)
    modes = degrees.reshape(len(degrees), count, 3)

    # All Gram matrices act in the snapshot coefficient space. No mesh-square
    # dense operator is formed, even for a high resolution input blade.
    def gram(matrix):
        q = (matrix @ degrees).reshape(modes.shape)
        x = np.einsum("nij,nkj->ik", modes, q, optimize=True)
        return (x + x.T) / 2

    m, k = gram(fe.mass), gram(fe.stiffness)
    ell = 0.065 * np.median(net.chord)
    h = m + ell**2 * k
    smoothed = np.linalg.solve(h, m)
    metric = smoothed.T @ h @ smoothed
    flat = v.reshape(count, -1)
    euclidean = flat @ flat.T
    amplitude = 0.004 * np.median(net.chord)
    columns = []
    for matrix, pull in ((euclidean, None), (metric, smoothed)):
        eig, q = eigh((matrix + matrix.T) / 2)
        if eig[-n] <= np.finfo(float).eps * eig[-1] * count:
            raise GeometryError("Increase the rank of the localized mode population.")
        a = q[:, -n:][:, ::-1]
        if pull is not None:
            a = pull @ a
        columns.append((a, eig[::-1] / eig.sum()))

    def shape(a):
        y = (a @ flat).reshape(-1, 3)
        a = a * (amplitude / np.max(np.linalg.norm(y, axis=-1)))
        rough = np.sqrt((a @ k @ a) / (a @ m @ a))
        return np.einsum("i,ijkl->jkl", a, source, optimize=True), float(rough)

    (p, power), (q, regular) = columns
    for i in range(n):
        vector = p[:, i]
        if vector[abs(vector).argmax()] < 0:
            vector = -vector
        h1 = q[:, i]
        if vector @ m @ h1 < 0:
            h1 = -h1
        a, r = shape(vector)
        b, t = shape(h1)
        yield (
            a,
            b,
            dict(
                rank=i + 1,
                snapshots=count,
                length_m=ell,
                raw_roughness_m_inv=r,
                smooth_roughness_m_inv=t,
                raw_fraction=power[i],
                smooth_fraction=regular[i],
                peak_rate_m=amplitude,
            ),
        )


def mode_programs(net: Net):
    """Yield localized FFD, a Hicks–Henne perturbation and six actual mode pairs."""
    grid = np.zeros((4, 6, 3))
    grid[2, 1, 2] = 0.035
    grid[1, 4, 2] = -0.018
    yield Program(
        "D01",
        "周向控制笼",
        "改变两个周向控制点，保持前缘接缝",
        net.lattice(grid),
        instrument="cage",
        detail={"lattice": grid.tolist()},
    )
    lattice = np.zeros((4, 6, 3))
    scale = float(np.median(net.chord))
    lattice[1:-1, 2:4, :2] = 0.027 * scale * net.direction[len(net.s) // 2, 0]
    yield Program(
        "D02",
        "流向控制笼",
        "沿中展子午弦方向移动四个控制点",
        net.lattice(lattice),
        instrument="cage",
        detail={"lattice": lattice.tolist()},
    )
    bump = hicks_henne(net.u, 0.27, 4) * hicks_henne(net.s, 0.72, 3)
    yield Program(
        "D03",
        "Hicks–Henne 扰动",
        "中心设在 27% 弦向和 72% 展向，沿周向移动",
        net.translate(lean=0.004 * bump * net.chord / net.reference_radius),
    )
    for i, (a, b, info) in enumerate(_modal_pairs(net), 4):
        yield Program(
            f"D0{i}",
            f"第 {i - 3} 阶形状模态",
            "同一组局部扰动，比较欧氏 POD 和 H¹ 平滑后的模态",
            a,
            alternate=b,
            instrument="mode",
            detail=info,
        )
