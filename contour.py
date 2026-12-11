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
        num_points: int = 100
, conv_angle=None) -> tuple[np.ndarray, np.ndarray]:

    Rt = dims.throat_radius_mm
    Re = dims.exit_radius_mm
    Rc = dims.chamber_radius_mm

    default_n, default_e = get_rao_angles(dims.expansion_ratio, inp.bell_length_percent)
    theta_n: float = math.radians(theta_n_deg if theta_n_deg is not None else default_n)
    theta_e: float = math.radians(theta_e_deg if theta_e_deg is not None else default_e)

    conv_angle = math.radians(45.0)
    angles_up = np.linspace(-math.pi / 2 - conv_angle, -math.pi / 2, num_points)
    x_up = 0.382*Rt*np.cos(angles_up)
    y_up = (2.5*Rt)+(1.5*Rt*np.sin(angles_up))

    x_conv_start = x_up[0]-(Rc-y_up[0])/math.tan(conv_angle)
    x_conv = np.linspace(x_conv_start, x_up[0], num_points//2)
    y_conv = np.linspace(Rc, y_up[0], num_points//2)

    angles_down = np.linspace(-math.pi/2, theta_n-(math.pi/2), num_points)
    x_down = 0.382*Rt*np.cos(angles_down)
    y_down = (1.382*Rt)+(0.382*Rt*np.sin(angles_down))

    Nx, Ny = x_down[-1], y_down[-1]
    cone_length = (Re-Rt)/math.tan(math.radians(15.0))
    Ex = inp.bell_length_percent*cone_length
    Ey = Re

    m1 = math.tan(theta_n)
    m2 = math.tan(theta_e)
    Qx = (Ey - Ny+ (m1*Nx)-(m2*Ex))/(m1-m2)
    Qy = Ny + m1*(Qx-Nx)

    t = np.linspace(0.0, 1.0, num_points*2)
    x_bell = ((1-t)*2)*Nx + 2*(1-t)*t*Qx + (t*2)*Ex
    y_bell = ((t-1)*2)*Ny + 2*(1-t)*t*Qy + (t*2)*Ey

    x_full = np.concatenate([x_conv, x_up[1:], x_down[1:], x_bell[1:]])
    y_full = np.concatenate([y_conv, y_up[1:], y_down[1:], y_bell[1:]])

    return x_full, y_full

if __name__ == "__main__":
    inputs = NozzleInputs()
    dims = calculate_baseline_dimensions(inputs)
    x, y = generate_nozzle_contour(inputs, dims)

    theta_n, theta_e = get_rao_angles(dims.expansion_ratio, inputs.bell_length_percent)
    print(f"Generated {len(x)} coordinate points.")
    print(f"Total Nozzle Length (convergent + bell): {x[-1] - x[0]:.2f} mm")
    print(f"Bell Length (throat to exit): {x[-1]:.2f} mm")
    print(f"Rao Angles -> Inflection (θn): {theta_n:.2f}°, Exit (θe): {theta_e:.2f}°")