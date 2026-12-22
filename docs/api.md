# Python workflow

| Call | Result |
|---|---|
| `pt.cases.Catalog()` | Installed machine identifiers and optional operating conditions |
| `pt.read(name)` | Machine with ordered rows and blade bodies |
| `pt.Design.standard(machine)` | Standard controls for a selected blade |
| `design.pack(sweep=0.4)` | Design vector |
| `design.physical(span=13, chord=33)` | Physical sampling operator |
| `strip(x).xyz` | Cartesian coordinates in metres |
| `strip(x).jvp(v)` | Coordinate perturbation along v |
| `strip(x).vjp(w)` | Gradient with respect to controls |
| `strip.check(x)` | Geometric checks on sampled geometry |
| `design.save(path, x)` | Replayable recipe |

[Start here](../README.md) · [Derivatives](derivatives.md) · [Optimization](optimization.md) · [Export](interoperability.md)
