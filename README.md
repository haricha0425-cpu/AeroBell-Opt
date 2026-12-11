# Methalox Bell Nozzle Design & Optimization

A modular Python workflow for sizing, contouring, and optimizing a Rao Thrust-Optimized Parabolic (TOP) bell nozzle for a **15 kN Methalox (LCH4/LOX) rocket engine**, complete with CAD/CFD export capabilities for SolidWorks and ANSYS Fluent.

---

## Project Architecture

```text
├── config.py        # Propellant properties, chamber conditions, and target specs
├── sizing.py        # 1D isentropic flow calculations (throat, exit, Mach, Isp)
├── contour.py       # Rao parabolic bell nozzle geometry generation
├── optimize.py      # SciPy divergence angle optimization and coordinate export
└── exports/         # Generated 3D curves (.txt/.csv) for SolidWorks & ANSYS

