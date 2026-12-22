![ParaTurbo](docs/assets/hero-banner-zh.svg)

[English](README.md) · [几何格式](docs/geometry.md) · [Python 接口](docs/api.md)

在六套真实构型上学习叶片改型、几何约束与梯度优化。[数据来源](docs/provenance.md)。

[![ParaTurbo 宣传片预览，展示叶尖前掠、形状灵敏度和分流叶片](docs/assets/silk-preview.webp)](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)

**[下载 4K 宣传片](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)** · 60 秒 · 英文 · MP4 · 190 MB

使用 Python 3.11 或更高版本，在终端执行

```sh
pip install paraturbo
python -m paraturbo view
```

也可下载 [GitHub Release](https://github.com/CHOSENX-GPU/ParaTurbo/releases/tag/v1.0.0) 的 wheel 安装。[安装说明](docs/getting-started.md)

先选构型，在参数设计中调整前掠，观察叶尖位移和截面差异。检查间隙后导出 geomTurbo，回读误差见界面。双击 [ParaTurbo.html](ParaTurbo.html) 可以离线浏览预计算结果。

运行 `pip install "paraturbo[notebook]"` 安装教学依赖。在展台选择构型，点击 **Notebook** 下载教程，在下载目录运行 `python -m jupyterlab`。建议从 Stage 35 的原型与改型对照开始，再读 Rotor 67 的梯度推导。

[PyPI 项目页](https://pypi.org/project/paraturbo/) · 复现本版请使用 `pip install paraturbo==1.0.0`。

| Machine | Notebook |
|---|---|
| [Stage 35](data/stage35/README.md) | [Blade design](examples/01_stage35_design.ipynb) |
| [Rotor 37](data/rotor37/README.md) | [Section controls](examples/02_rotor37_section.ipynb) |
| [Rotor 67](data/rotor67/README.md) | [Shape derivatives](examples/03_rotor67_gradient.ipynb) |
| [NASA HECC](data/nasa_hecc/README.md) | [Splitter clearance](examples/04_hecc_splitter.ipynb) |
| [NASA 74A](data/nasa_74a/README.md) | [Shared twist](examples/05_nasa74a_multistage.ipynb) |
| [GE E³](data/ge_e3/README.md) | [Surrogate optimization](examples/06_ge_e3_surrogate.ipynb) |


![Rotor 67 整环与单叶位移](docs/assets/rotor67-design-zh.jpg)
