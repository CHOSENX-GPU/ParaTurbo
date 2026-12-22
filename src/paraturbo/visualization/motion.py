# SPDX-License-Identifier: MIT
"""Dimensioned shape, stacking and virtual actuation studies."""

from __future__ import annotations

import numpy as np

from paraturbo.cagd import Net, Spindle, hicks_henne

from .program import Program


def _step(x):
    a = np.clip(x, 0.0, 1.0)
    return a**3 * (10.0 + a * (-15.0 + 6.0 * a))


def _turning(net: Net, angle, inlet):
    # Differentiate the local metal angle near either edge, with zero
    # position and zero slope at the inner edge of the support.
    le, te = net.edges
    r = net.reference_radius
    beta = np.arctan2(r * (te - le)[..., 2], net.chord)
    tangent = np.tan(beta + angle) - np.tan(beta)
    x = net.u if inlet else 1 - net.u
    delta = x * (1 - _step(x / 0.32)) * (1 if inlet else -1)
    return net.translate(lean=delta * tangent * net.chord / r)


def shape_programs(net: Net, count: int):
    """Ten positive or negative engineering changes, measured on actual poles."""
    s, u = net.s, net.u
    c, r = net.chord, net.reference_radius
    pitch = 2 * np.pi / count
    outer = _step((s - 0.55) / 0.45)
    bow = 16 * (s * (1 - s)) ** 2
    bend = (1 - _step(s / 0.32)) - _step((s - 0.68) / 0.32)
    yield Program(
        "B01",
        "叶尖前掠",
        "外侧 45% 展向前掠，叶尖移动当地子午弦长的 2.5%",
        net.translate(sweep=-0.025 * c * outer),
    )
    yield Program(
        "B02",
        "反弯",
        "叶根与叶尖分别向相反方向移动 1.5% 节距",
        net.translate(lean=0.015 * pitch * bend),
    )
    yield Program(
        "B03",
        "中展正弯",
        "中展沿正周向偏移 2% 节距，两端不动",
        net.translate(lean=0.02 * pitch * bow),
    )
    yield Program(
        "B04",
        "安装角",
        "以 40% 子午弦长为轴，叶根 −0.6°，叶尖 +1.2°",
        net.twist(np.deg2rad(-0.6 + 1.8 * s), pivot=0.4),
    )
    le, te = net.edges
    beta = np.arctan2(r * (te - le)[..., 2], c)
    # Use the measured downstream chord direction as a declared flow-angle proxy.
    displacement = 0.016 * c * outer
    yield Program(
        "B05",
        "叶尖二面角",
        "用叶弦方向近似流向，在局部切面内沿法向移动",
        net.translate(sweep=-displacement * np.sin(beta), lean=displacement * np.cos(beta) / r),
    )
    yield Program(
        "B06",
        "叶根进口角",
        "前 32% 弦段调整角度，叶根设定增量 1.2°",
        _turning(net, np.deg2rad(1.2) * (1 - _step(s / 0.57)), True),
        focus="le",
    )
    yield Program(
        "B07",
        "中展出口角",
        "后 32% 弦段调整角度，中展设定增量 −1.5°",
        _turning(net, np.deg2rad(-1.5) * bow, False),
        focus="te",
    )
    yield Program(
        "B08",
        "吸力面增厚",
        "以 35% 弦长为中心，吸力侧半厚度增加 8%",
        net.thickness(0.08 * bow * hicks_henne(u, 0.35), side="suction"),
    )
    yield Program("B09", "展向厚度", "叶根增厚 5%，叶尖减薄 2%", net.thickness(0.05 - 0.07 * s))
    yield Program(
        "B10",
        "尾缘偏转",
        "从 72% 弦长开始，向负周向偏转 0.7°",
        net.translate(lean=np.deg2rad(-0.7) * bow * _step((u - 0.72) / 0.28)),
        focus="te",
    )


def mechanical_programs(nets, count):
    """Virtual spindles and relative assembly changes. No installed axis is inferred."""
    net = nets[0]
    for i, fraction in enumerate((0.25, 0.5, 0.75), 1):
        pivot = Spindle.through_skin(net.skin, fraction)
        yield Program(
            f"C0{i}",
            ["前置转轴", "中置转轴", "后置转轴"][i - 1],
            f"连接根、尖 {fraction:.0%} 弦向的中点作为虚拟转轴，转动 3°",
            spindle=pivot,
            angle=np.deg2rad(3.0),
            instrument="spindle",
            detail=dict(chord=fraction),
        )
    if len(nets) > 1:
        yield Program(
            "C04",
            "分流叶相位",
            "主叶不动，分流叶沿正周向转动 2% 节距",
            nets[1].translate(lean=0.02 * 2 * np.pi / count),
            family=1,
        )
    else:
        yield Program(
            "C04",
            "整排相位",
            "绕机器轴转动 10% 节距，检查周期复制",
            spindle=Spindle([0, 0, 0], [0, 0, 1]),
            angle=0.1 * 2 * np.pi / count,
        )
    s, c = net.s, net.chord
    yield Program(
        "C05",
        "叶根收缩",
        "向流道内收缩当地子午弦长的 0.4%，向中展平滑过渡",
        net.translate(transverse=0.004 * c * (1 - _step(s / 0.34))),
    )
    yield Program(
        "C06",
        "叶尖修短",
        "在叶尖向内收缩当地子午弦长的 0.3%",
        net.translate(transverse=-0.003 * c * _step((s - 0.7) / 0.3)),
    )
    if len(nets) > 1:
        n = nets[1]
        yield Program(
            "C07",
            "分流叶前缘后移",
            "分流叶入口后移 2% 子午弦长，尾缘保持不动",
            n.translate(sweep=0.02 * n.chord * (1 - _step(n.u / 0.65))),
            family=1,
            focus="le",
        )
    else:
        yield Program(
            "C07",
            "端区串动",
            "控制点轴向偏移从叶根到叶尖线性过渡",
            _axial(net, 0.015 * c * (2 * s - 1)),
        )


def _axial(net, x):
    v = np.zeros_like(net.poles)
    v[..., 0] = x
    return v
