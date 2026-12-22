# Replay and exchange

Start with the README example. Save the design vector with its parameter definitions and keep the original machine unchanged.

```python
from pathlib import Path
from paraturbo.export.sections import export_physical
design.save(Path("design.json"), x)
restored, vector = pt.Design.load(machine, Path("design.json"))
report = export_physical(strip, x, Path("blade.geomTurbo"), gap_tolerance_m=0.5e-6)
print(report.max_error_m, report.gap_error_m)
```

The two errors are in metres. Compare row counts, periodicity, gaps and physical coordinates on reimport. The [Stage 35 notebook](../examples/01_stage35_design.ipynb) also constructs a STEP solid. Keep the recipe for replay because a CAD solid does not store the variable definitions. External CAD and CFD acceptance requires a separate import check.
