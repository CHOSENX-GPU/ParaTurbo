# SPDX-License-Identifier: MIT
"""Build offline lessons with the same public API as a Python session."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from paraturbo.cases import Catalog
from paraturbo.design.parametric import Design

# Display name, row, body, variable, control scale, unit, title, observation.
LESSONS = {
    "stage35": (
        "Stage 35",
        "R1",
        0,
        "sweep",
        1,
        "%",
        "叶尖前掠",
        "正值使叶尖向上游移动。比较叶根和叶尖，观察掠量如何沿叶高增加。",
    ),
    "nasa_hecc": (
        "NASA HECC",
        "R1",
        1,
        "lean",
        0.8,
        "%",
        "分流叶片弯曲",
        "只改分流叶片。切到中部截面，观察正周向位移。主叶片不参与改型。",
    ),
    "rotor37": (
        "Rotor 37",
        "R1",
        0,
        "thickness",
        4,
        "%",
        "周向厚度",
        "比较两侧叶面的移动方向。正值增厚，叶根控制量是叶尖的一半。",
    ),
    "rotor67": (
        "Rotor 67",
        "R1",
        0,
        "twist",
        1,
        "°",
        "截面扭转",
        "观察前缘与尾缘的相对移动。转角相同，各点到转轴的距离不同。",
    ),
    "nasa_74a": (
        "NASA 74A",
        "R2",
        0,
        "bump",
        5,
        "%",
        "第二级局部增厚",
        "只改第二级转子。增厚函数在 68% 弦向参数处达到峰值，向两端衰减。",
    ),
    "ge_e3": (
        "GE E3",
        "R10",
        0,
        "sweep",
        1,
        "%",
        "末级转子后掠",
        "负值使叶尖向下游移动。对照 Stage 35，判断掠量的符号如何改变方向。",
    ),
}


def sample(machine, row, body, variable):
    """Return exact physical samples for each selectable amplitude."""
    design = Design.standard(machine, row, body)
    strip = design.physical(span=17, chord=41)
    frames = []
    for level in range(-10, 11):
        result = strip(design.pack(**{variable: level / 10}))
        residual = np.max(np.abs(result.gap_m - result.target_m))
        frames.append(dict(points=(result.xyz * 1000).tolist(), residual=float(residual)))
    return frames


EXERCISES = {
    "stage35": (
        "叶尖与叶根的轴向位移相差多少？",
        "print('Root / tip mean dz [mm]', shift[[0, -1], ..., 2].mean(axis=(1, 2)))",
    ),
    "nasa_hecc": (
        "分流叶片移动后，主叶片的原始点是否保持不变？",
        """changed = design(x)
for side in ('pressure', 'suction'):
    old = getattr(machine.row().body(0), side)
    new = getattr(changed.row().body(0), side)
    np.testing.assert_array_equal(np.vstack(old), np.vstack(new))""",
    ),
    "rotor37": (
        "对比配对采样点之间的距离。它与法向厚度有何区别？",
        """def separation(r):
    return 1000*np.linalg.norm(r.xyz[:, 0]-r.xyz[:, 1], axis=-1)
print('Mid-chord change [mm]', (separation(edited)-separation(base))[:, 20])""",
    ),
    "rotor67": (
        "中部截面哪个位置最接近转轴？比较前缘、中部和尾缘。",
        "print('Pressure side [mm]', 1000*delta[8, 0, [0, 20, 40]])",
    ),
    "nasa_74a": (
        "局部增厚影响了多宽的弦向区域？找出超过峰值一半的采样点。",
        """profile = delta[8].max(axis=0)
print('Half-peak samples', np.flatnonzero(profile >= profile.max()/2)/40)""",
    ),
    "ge_e3": (
        "末级转子后掠时，验证相邻静叶坐标不变。此检查不代表排间无干涉。",
        """changed = design(x)
for name in ('S9', 'S10'):
    before = machine.row(name).body()
    after = changed.row(name).body()
    np.testing.assert_array_equal(np.vstack(before.pressure+before.suction),
                                  np.vstack(after.pressure+after.suction))""",
    ),
}


def lesson_row(machine, row, bundled):
    """Prefer exact row IDs, falling back to legacy single-stage aliases only."""
    if bundled and not any(r.id == row for r in machine.rows):
        row = {"R1": 0, "S1": 1}.get(row, row)
    return machine.row(row).id


def notebook(root, case, spec, row):
    """Generate an editable tutorial without embedding geometry."""
    import nbformat as nb

    name, _, body, var, scale, unit, title, hint = spec
    m, c = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    source = repr(root.as_posix()) if root else ""
    value = -0.8 if case == "ge_e3" else 0.8
    return nb.v4.new_notebook(
        metadata={"publish": root is None, "confidential": root is not None},
        cells=[
            m(f"# {name} · {title}\n{hint}\n\n先运行全部单元。再修改 a，比较相反方向。"),
            c(f"""import numpy as np
import paraturbo as pt
import plotly.graph_objects as go

catalog = pt.cases.Catalog({source})
machine = catalog.read({case!r})
design = pt.Design.standard(machine, {row!r}, {body})
strip = design.physical(span=17, chord=41)
print(pt.__file__, tuple(design.parts))"""),
            m(
                f"## 选择控制量\n{var} 的幅值 a 为无量纲数。a = 1 对应 {scale}{unit}。"
                "百分数按掠、弯、中弧线的局部弦长或增厚的原周向厚度计算。"
                "端壁滑移后的实际位移请从坐标读取。"
            ),
            c(f"""a = {value}
x = design.pack({var}=a)
base = strip(design.pack())
edited = strip(x)
delta = np.linalg.norm(edited.xyz - base.xyz, axis=-1)
print("Max displacement [mm]", delta.max()*1000)
print("Endwall residual [m]", abs(edited.gap_m - edited.target_m).max())"""),
            m("## 沿叶高找出变化最大的截面\n每条线取该截面全部弦向采样点的最大位移。"),
            c("""fig = go.Figure()
for side, label in enumerate(["Pressure", "Suction"]):
    fig.add_scatter(x=np.linspace(0, 100, len(delta)),
                    y=1000*delta[:, side].max(axis=1), name=label)
fig.update_layout(xaxis_title="Span parameter [%]", yaxis_title="Displacement [mm]")
fig.show()"""),
            m("## 截面分析\n" + EXERCISES[case][0]),
            c("shift = 1000*(edited.xyz-base.xyz)\n" + EXERCISES[case][1]),
            m(
                "## 验证形状导数\n固定采样网格，用中心差分检查此变量的 Jacobian 列。"
                "改变步长，观察截断误差和舍入误差。接触状态切换时导数可能不连续。"
            ),
            c(f"""j = design.names.index({var!r})
direction = np.eye(len(x))[j]
exact = edited.jacobian[..., j]
for h in (1e-3, 1e-4, 1e-5):
    fd = (strip(x+h*direction).xyz - strip(x-h*direction).xyz)/(2*h)
    print(h, "relative error", np.linalg.norm(fd-exact)/np.linalg.norm(exact))"""),
        ],
    )


def build(output, catalog=None):
    """Write a self-contained page and one notebook per available lesson."""
    from plotly.offline import get_plotlyjs

    library = Catalog(catalog)
    directory = Path(output)
    data = []
    for case, spec in LESSONS.items():
        if case not in library:
            continue
        name, row, body, var, scale, unit, title, hint = spec
        machine = library.read(case)
        row = lesson_row(machine, row, library.root is None)
        frames = sample(machine, row, body, var)
        data.append(
            dict(
                id=case,
                initial=-8 if case == "ge_e3" else 8,
                name=name,
                local=library.root is not None,
                row=row,
                body=body,
                variable=var,
                scale=scale,
                unit=unit,
                title=title,
                hint=hint,
                frames=frames,
            )
        )
    if not data:
        raise ValueError("No supported lessons in this catalog")
    directory.mkdir(parents=True, exist_ok=False)
    for item in data:
        case = item["id"]
        book = notebook(library.root, case, LESSONS[case], item["row"])
        (directory / f"{case}.ipynb").write_text(
            json.dumps(book, ensure_ascii=False, indent=1), encoding="utf8"
        )
    page = files("paraturbo.visualization").joinpath("web/gallery.html").read_text("utf8")
    language = files("paraturbo.visualization").joinpath("web/language.js").read_text("utf8")
    page = page.replace('<script src="language.js"></script>', f"<script>{language}</script>")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = page.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*LESSONS*/", payload)
    (directory / "index.html").write_text(page, encoding="utf8")
    return directory / "index.html"


def main():
    """Create a new lesson directory from the installed or local catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    print(build(args.output, args.catalog).resolve())


if __name__ == "__main__":
    main()
