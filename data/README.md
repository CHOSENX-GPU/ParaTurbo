# Bundled geometry

| Case | Directory | Rows | Source |
|---|---|---|---|
| NASA Rotor 67 | `rotor67/` | 1 | NASA TP-2879 |
| NASA Rotor 37 | `rotor37/` | 1 | NASA Lewis Stage 37 report |
| NASA Stage 35 | `stage35/` | 2 | NASA Lewis Stage 35 report |
| TUDa GLR Open Stage | `tuda_glr/` | 3 | TU Darmstadt Open Stage data set (GPPS 2021) |

Lengths are in metres. Each directory has a `README.md` with the source and a `SHA256SUMS`
file; `tests/cases/test_registry.py` checks every bundled file against it. Load a case with
`paraturbo.cases.load(name)`.
