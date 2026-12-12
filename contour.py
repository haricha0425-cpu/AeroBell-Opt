import math

import none
import numpy as np
from config import  NozzleInputs
from sizing import NozzleDimensions, calculate_baseline_dimensions

def get_rao_angles(expansion_ratio: float, bell_percent: float) -> tuple[float, float]:
    eps_table = [4.0, 5.0, 10.0, 20.0, 50.0]
    theta_n_table = [21.5, 22.5, 26.0, 28.5, 31.5]
    theta_e_table = [13.5, 12.5, 10.5, 9.0, 7.5]

    theta_n = float(np.interp(expansion_ratio, eps_table, theta_n_table))
    theta_e = float(np.interp(expansion_ratio, eps_table, theta_e_table))

    length_scale = 0.80/bell_percent
    theta_n *= length_scale
    theta_e *= length_scale

    return theta_n, theta_e

def generate_nozzle_contour(
    inp: NozzleInputs,
    dims: NozzleDimensions,
    theta_n_deg: float | None = None,
    theta_e_deg: float | None = None,
    num_points: int = 35
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates clean, strictly increasing X coordinates in millimeters
    so SolidWorks imports the 3D curve without self-intersection.
    """
    Rt = dims.throat_radius_mm
    Re = dims.exit_radius_mm
    Rc = dims.chamber_radius_mm

    default_n, default_e = get_rao_angles(dims.expansion_ratio, inp.bell_length_percent)
    theta_n = math.radians(theta_n_deg if theta_n_deg is not None else default_n)
    theta_e = math.radians(theta_e_deg if theta_e_deg is not None else default_e)

    # 1. Upstream Throat Arc (Radius = 1.5 * Rt, from -135 deg to -90 deg)
    conv_angle = math.radians(45.0)
    angles_up = np.linspace(-math.pi / 2 - conv_angle, -math.pi / 2, num_points)
    x_up = 1.5 * Rt * np.cos(angles_up)
    y_up = (2.5 * Rt) + (1.5 * Rt * np.sin(angles_up))

    # 2. Convergent Cone (connects chamber radius Rc down to y_up[0])
    # Note: Rc > y_up[0], so dx is positive and x_conv_start is further left (more negative)
    dx_conv = (Rc - y_up[0]) / math.tan(conv_angle)
    x_conv_start = x_up[0] - dx_conv
    x_conv = np.linspace(x_conv_start, x_up[0], 15)
    y_conv = np.linspace(Rc, y_up[0], 15)

    # 3. Downstream Throat Arc (Radius = 0.382 * Rt, from -90 deg to theta_n - 90 deg)
    angles_down = np.linspace(-math.pi / 2, theta_n - (math.pi / 2), num_points)
    x_down = 0.382 * Rt * np.cos(angles_down)
    y_down = (1.382 * Rt) + (0.382 * Rt * np.sin(angles_down))

    # 4. Parabolic Bell Section (Quadratic Bezier curve from N to E)
    Nx, Ny = x_down[-1], y_down[-1]
    cone_length = (Re - Rt) / math.tan(math.radians(15.0))
    Ex = inp.bell_length_percent * cone_length
    Ey = Re

    m1 = math.tan(theta_n)
    m2 = math.tan(theta_e)
    Qx = (Ey - Ny + (m1 * Nx) - (m2 * Ex)) / (m1 - m2)
    Qy = Ny + m1 * (Qx - Nx)

    # Prevent the Bezier curve from overshooting and hooking backward at the exit
    if Qx >= Ex:
        Qx = Nx + 0.5 * (Ex - Nx)
        Qy = Ny + m1 * (Qx - Nx)

    t = np.linspace(0.0, 1.0, num_points * 2)
    x_bell = ((1 - t) ** 2) * Nx + 2 * (1 - t) * t * Qx + (t ** 2) * Ex
    y_bell = ((1 - t) ** 2) * Ny + 2 * (1 - t) * t * Qy + (t ** 2) * Ey

    # Combine sections and drop junction duplicates
    x_full = np.concatenate([x_conv, x_up[1:], x_down[1:], x_bell[1:]])
    y_full = np.concatenate([y_conv, y_up[1:], y_down[1:], y_bell[1:]])

    # Safety filter: ensure X strictly increases by at least 0.05 mm per step
    keep = [0]
    for i in range(1, len(x_full)):
        if x_full[i] - x_full[keep[-1]] >= 0.05:
            keep.append(i)
    if keep[-1] != len(x_full) - 1:
        keep.append(len(x_full) - 1)

    return x_full[keep], y_full[keep]


if __name__ == "__main__":
    inputs = NozzleInputs()
    dims = calculate_baseline_dimensions(inputs)
    x, y = generate_nozzle_contour(inputs, dims)

    theta_n, theta_e = get_rao_angles(dims.expansion_ratio, inputs.bell_length_percent)
    print(f"Generated {len(x)} coordinate points.")
    print(f"Total Nozzle Length (convergent + bell): {x[-1] - x[0]:.2f} mm")
    print(f"Bell Length (throat to exit): {x[-1]:.2f} mm")
    print(f"Rao Angles -> Inflection (θn): {theta_n:.2f}°, Exit (θe): {theta_e:.2f}°")