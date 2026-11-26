# TU Darmstadt GLR Open Stage

| File | Content |
|---|---|
| `tuda_glr.turbogeom.yaml` | TurboGeom manifest: rotor (16 blades, tip gap 0.735 mm), stator (29) and OGV (5) |
| `sections/` | hub and casing polylines and per-section pressure/suction polylines (CSV, metres) |

Source: TU Darmstadt Open Stage data set released through GPPS (2021), geometry
information sheet `Open_Stage_TUDa_Geometry_Info.pdf`. The published blades are CAD
(Parasolid) surfaces. This sectional model takes the endwalls from the CAD appendix and
the blade sections from the data set's AutoGrid reference mesh, without hub and tip
fillets; it was built with the `reconstruct_tuda_glr.py` tool of the authors'
TurboStructGrid project. Use it as a geometry case, not as the exact CAD blade.
Released as a public case by the project owner (decision of 2026-11-23).

Checksums: `SHA256SUMS`.
