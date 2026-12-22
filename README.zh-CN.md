<p align="center">
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4"><img src="docs/assets/paraturbo.webp" width="100%" alt="ParaTurbo · 叶轮机械叶片参数化设计"></a>
</p>

<h3 align="center">用 Python 设计叶轮机械叶片，计算每个叶面点随参数的变化。</h3>

<p align="center">
  <a href="https://pypi.org/project/paraturbo/"><img alt="PyPI" src="https://img.shields.io/pypi/v/paraturbo?color=5166ff&amp;label=PyPI"></a>
  <a href="https://pypi.org/project/paraturbo/"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155"></a>
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <b><a href="https://chosenx-gpu.github.io/ParaTurbo/?lang=zh">打开在线设计 ↗</a></b> ·
  <a href="https://chosenx-gpu.github.io/ParaTurbo/formats.html?lang=zh">几何导入规范</a> ·
  <a href="README.md">English</a> ·
  <a href="docs/getting-started.md">快速开始</a> ·
  <a href="examples/README.md">教学案例</a> ·
  <a href="docs/api.md">Python API</a> ·
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4">下载 4K 宣传片 ↗</a>
</p>

```sh
pip install paraturbo
python -m paraturbo view
```

[![叶尖前掠 · 从片头到叶尖前缘向上游移动 0.645 mm](docs/assets/tip-sweep.gif)](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)

**叶尖前掠**　观察叶尖前缘相对原型的轴向位移。片中演示值为 **0.645 mm**。

在本机展台选择 **Rotor 67 → 参数设计**，把**前掠**设为 **0.4%**、**扭转**设为 **−0.2°**。切换到位移云图，从叶根向叶尖拖动叶高滑块，观察改型截面从哪里开始偏离原型。

<details>
<summary>展开查看 Rotor 67 位移云图与截面对比</summary>

![本机展台中的 Rotor 67，选中叶片按位移着色](docs/assets/rotor67-design-zh.jpg)

</details>

## Rotor 67 · 计算前掠与扭转的联合作用

这个独立算例将 0.4% 前掠与 −0.2° 扭转叠加。正前掠使叶尖向上游移动，幅值以局部子午弦长的百分比表示，扭转角以度为单位。

```python
import numpy as np
import paraturbo as pt

machine = pt.read("rotor67")
design = pt.Design.standard(machine)
x = design.pack(sweep=0.4, twist=-0.2)
strip = design.physical(span=13, chord=33)

delta = strip(x).xyz - strip(0 * x).xyz
distance_mm = 1000 * np.linalg.norm(delta, axis=-1)
print(f"{distance_mm.max():.3f} mm")  # 0.319 mm
```

**0.319 mm** 是压力面和吸力面上 858 个采样点中的最大位移。增加 `span` 和 `chord`，可以检查采样密度对这个估计值的影响。

<details>
<summary><b>计算位移目标对十个设计变量的梯度</b></summary>

优化时可用均方位移作为目标，单位为 mm²。通过向量与雅可比矩阵的乘积，将坐标导数传回设计变量。

```python
loss = np.mean(distance_mm**2)
gradient = strip(x).vjp(2e6 * delta / distance_mm.size)
print(loss, gradient.shape)
```

在 [Rotor 67 教程](examples/03_rotor67_gradient.ipynb) 中用有限差分复核梯度，再反求目标叶面。

</details>

## 六套构型，六个设计问题

安装包内含 **35 个叶排、37 个叶身**。点击构型查看几何与工况，点击右侧课题打开 Notebook。

| 构型与数据 | 教学案例 |
|---|---|
| [Stage 35](data/stage35/README.md) | [转子叶尖前掠与静子弯曲](examples/01_stage35_design.ipynb) |
| [Rotor 37](data/rotor37/README.md) | [比较三种截面参数化方法](examples/02_rotor37_section.ipynb) |
| [Rotor 67](data/rotor67/README.md) | [用形状梯度反求目标叶面](examples/03_rotor67_gradient.ipynb) |
| [NASA HECC](data/nasa_hecc/README.md) | [检查主叶片与分流叶片的间隙](examples/04_hecc_splitter.ipynb) |
| [NASA 74A](data/nasa_74a/README.md) | [用一个变量控制三级转子的扭转](examples/05_nasa74a_multistage.ipynb) |
| [GE E³](data/ge_e3/README.md) | [训练代理模型并复核预测几何](examples/06_ge_e3_surrogate.ipynb) |

```sh
pip install "paraturbo[notebook]"
```

在展台点击 **Notebook** 下载案例，再到下载目录运行 `python -m jupyterlab`。源码中的 [ParaTurbo.html](ParaTurbo.html) 可离线预览。实时改型、优化与导出需要启动本机 Python 服务。

## 使用自己的几何

在[在线展台](https://chosenx-gpu.github.io/ParaTurbo/?lang=zh)点击「导入几何」，选择 SECTIONAL 格式的 geomTurbo，或选择含 `geometry.toml`、`hub.csv`、`shroud.csv` 和各叶排 CSV 的 ZIP。[查看完整格式、单位及示例包](https://chosenx-gpu.github.io/ParaTurbo/formats.html?lang=zh)。文件在本机浏览器内读取。第一次改型会加载 Python 运行时。

按[几何规范](docs/geometry.md)准备轮毂、机匣及各叶排的 CSV 文件。定义[展向控制规律](docs/parameterization.md)，检查[间隙与干涉](docs/constraints.md)，再[保存设计或导出 geomTurbo 与 STEP](docs/interoperability.md)。

[形状导数](docs/derivatives.md) · [优化设计](docs/optimization.md) · [数据来源](docs/provenance.md) · [引用](CITATION.cff) · [参与开发](CONTRIBUTING.md)

## 许可与署名

ParaTurbo 采用 [MIT 许可证](LICENSE)。第三方代码及算法出处见 [NOTICE](NOTICE)。六套示例几何的来源与使用说明见[数据说明](docs/provenance.md)。
