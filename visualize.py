import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq


from config import NozzleInputs
from sizing import calculate_baseline_dimensions

inputs = NozzleInputs()
dims = calculate_baseline_dimensions(inputs)

g = inputs.gamma
Pc_bar = inputs.chamber_pressure_Pa / 1e5
Pa_bar = inputs.ambient_pressure_Pa / 1e5

# 2. Load exported contour coordinates (strips 'mm' unit suffixes)
rows = []
with open("optimized_nozzle_contour.txt", "r") as f:
    for line in f:
        cleaned = line.replace("mm", "").replace(",", " ").strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        parts = cleaned.split()
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except ValueError:
            continue

data = np.array(rows)
x = data[:, 0]
y = data[:, 1]


# Filter out any y <= 0 centerline points if present
valid = y > 0
x, y = x[valid], y[valid]

throat_idx = np.argmin(y)
Rt = y[throat_idx]
Re = y[-1]
actual_eps = (Re / Rt) ** 2

# 3. Solve 1D Isentropic Area-Mach & Pressure distribution
def area_mach_residual(M, ar):
    term = (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M**2)
    return (1.0 / M) * (term ** ((g + 1.0) / (2.0 * (g - 1.0)))) - ar

mach = np.zeros_like(x)
for i, r in enumerate(y):
    ar = (r / Rt) ** 2
    if ar <= 1.001:
        mach[i] = 1.0
    elif i < throat_idx:
        mach[i] = brentq(area_mach_residual, 1e-5, 0.999, args=(ar,))
    else:
        mach[i] = brentq(area_mach_residual, 1.001, 20.0, args=(ar,))

pressure_bar = Pc_bar*(1.0+0.5*(g-1.0)*mach**2)**(-g*(g-1.0))
# 4. Create LinkedIn-ready 2-panel visualization
plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "font.size": 10})
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]}
)

# Top Panel: Nozzle Wall Contour + Performance Summary Box
ax1.plot(x, y, color="#0F172A", linewidth=2.3, label=f"{int(inputs.bell_length_percent*100)}% Rao Bell Contour")
ax1.plot(x, -y, color="#0F172A", linewidth=2.3)
ax1.fill_between(x, -y, y, color="#0284C7", alpha=0.12)
ax1.axhline(0, color="#64748B", linestyle="--", linewidth=1, label="Centerline")
ax1.axvline(x[throat_idx], color="#DC2626", linestyle=":", linewidth=1.2)

ax1.annotate(
    f"Throat (Rt = {Rt:.1f} mm)\nM = 1.0",
    xy=(x[throat_idx], Rt),
    xytext=(18, 22),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    fontweight="bold",
    color="#991B1B",
)
ax1.annotate(
    f"Exit (Re = {Re:.1f} mm)\nε = {actual_eps:.2f} | Me = {mach[-1]:.2f}",
    xy=(x[-1], Re),
    xytext=(-115, -38),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2),
    fontweight="bold",
)

# Performance KPI box in top-left corner
kpi_text = (
    f"Propellant: Methalox (γ = {g})\n"
    f"Thrust: {inputs.target_thrust_N/1000:.1f} kN | Pc: {Pc_bar:.0f} bar\n"
    f"Mass Flow: {dims.mass_flow_rate_kg_s:.2f} kg/s\n"
    f"Ideal Sea-Level Isp: {dims.isp_s:.1f} s"
)
ax1.text(
    0.02, 0.94, kpi_text, transform=ax1.transAxes, fontsize=9.5,
    verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1")
)

ax1.set_aspect("equal", adjustable="datalim")

ax1.set_ylabel("Radial Coordinate Y (mm)", fontweight="bold")
ax1.set_title(
    "Phase 1: 15 kN Methalox Rao Bell Nozzle — Parametric Sizing & 1D Flow",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="lower left", frameon=True)

# Bottom Panel: Axial Mach & Static Pressure
color_m = "#2563EB"
line_m = ax2.plot(x, mach, color=color_m, linewidth=2.2, label="Mach Number")
ax2.set_ylabel("Mach Number (-)", color=color_m, fontweight="bold")
ax2.tick_params(axis="y", labelcolor=color_m)
ax2.set_xlabel("Axial Position X (mm)", fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.35)

ax2_p = ax2.twinx()
color_p = "#D97706"
line_p = ax2_p.plot(x, pressure_bar, color=color_p, linewidth=2.2, linestyle="-.", label="Static Pressure")
line_a = ax2_p.axhline(Pa_bar, color="#64748B", linestyle=":", linewidth=1.2, label="Ambient (1.01 bar)")
ax2_p.set_ylabel("Static Pressure (bar)", color=color_p, fontweight="bold")
ax2_p.tick_params(axis="y", labelcolor=color_p)

# Combine legends from both axes
lines = line_m + line_p + [line_a]
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc="center right", frameon=True)

plt.tight_layout()
plt.savefig("phase1_linkedin_showcase.png", dpi=300, bbox_inches="tight")
plt.show()
