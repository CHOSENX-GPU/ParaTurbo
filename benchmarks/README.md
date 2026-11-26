# ParaTurbo Benchmarks

This directory holds reproducible geometry, modification, and end-to-end showcase benchmark runners against the bundled [`data/`](../data/README.md) cases (`rotor67`, `rotor37`, `stage35`, `tuda_glr`). Derived figures and tables are written to `benchmarks/output/` (gitignored) so the repository remains lightweight while every quantitative claim can be reproduced locally.

| Script | Scope | Default Output Directory |
|---|---|---|
| [`gallery.py`](gallery.py) | Executes all 6 numbered showcases (`examples/01_*`–`06_*`) and collects PNG figures and runtimes | `benchmarks/output/gallery/` |
| [`section_fit.py`](section_fit.py) | Compares 7 camber + thickness family pairs across Rotor 67, Rotor 37, and Stage 35 stator sections | `benchmarks/output/section_fit/` |
| [`modify_examples.py`](modify_examples.py) | Compares tip forward sweep, positive endwall dihedral, and tip LE recamber with BFM fields on Rotor 37 and Stage 35 stator | `benchmarks/output/modify/` |

## Running

```bash
python -X utf8 benchmarks/gallery.py
python -X utf8 benchmarks/section_fit.py
python -X utf8 benchmarks/modify_examples.py
```

All scripts run headless (`MPLBACKEND=Agg`) and accept `--out <dir>` and optional Matplotlib `--style <style-dir>`.
