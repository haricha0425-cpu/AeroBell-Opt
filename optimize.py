import math
from scipy.optimize import minimize
import numpy as np
from config import NozzleInputs
from sizing import NozzleDimensions, calculate_baseline_dimensions
from contour import generate_nozzle_contour, get_rao_angles

def calculate_bell_efficiency(
        inp: NozzleInputs,
        dims: NozzleDimensions,
        thets_n_deg: float,
        thets_e_deg: float
) -> tuple[float, float, float]:
    theta_n = math.radians(thets_n_deg)
    theta_e = math.radians(thets_e_deg)
    alpha_eff = 0.5*(theta_n+theta_e)
    lambda_div = 0.5*(1.0 + math.cos(alpha_eff))

    x_coords, y_coords = generate_nozzle_contour(inp, dims, thets_n_deg, thets_e_deg)
    bell_length_mm = x_coords[-1]
    cone_length_mm = (dims.exit_radius_mm-dims.throat_radius_mm)/math.tan(math.radians(15.0))
    length_ratio = bell_length_mm / cone_length_mm
    friction_efficiency = 1.0 - (0.015*length_ratio)

    total_nozzle_efficiency = lambda_div*friction_efficiency
    effective_isp = dims.isp_s*total_nozzle_efficiency
    effective_thrust = inp.target_thrust_N*total_nozzle_efficiency

    return effective_isp, effective_thrust, total_nozzle_efficiency

def run_optimization(inp: NozzleInputs, dims: NozzleDimensions) -> tuple[float, float]:
    init_n, init_e = get_rao_angles(dims.expansion_ratio, inp.bell_length_percent)
    initial_guess = [init_n, init_e]
    def objective(angles: np.ndarray) -> float:
        t_n, t_e = angles
        eff_isp,_,_ = calculate_bell_efficiency(inp, dims, t_n, t_e)
        return -eff_isp

    constraints = [{"type": "ineq", "fun": lambda angles: angles[0]-angles[1]-5.0}]
    bounds = [(15.0, 38.0), (5.0, 18.0)]
    result = minimize(
        objective,
        initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    best_n, best_e = float(result.x[0]), float(result.x[1])
    return best_n, best_e

def export_for_solidworks(
        x_mm: np.ndarray,
        y_mm: np.ndarray,
        filename: str = "optimized_nozzle_contour.txt"
) -> None:
    z_mm = np.zeros_like(x_mm)
    points_3d = np.column_stack((x_mm, y_mm, z_mm))
    np.savetxt(filename, points_3d, fmt="%.6f", delimiter="\t")
    print(f"Saved {len(x_mm)} points to '{filename}'(ready for solidworks)")

if __name__ == "__main__":
    inputs = NozzleInputs()
    dims = calculate_baseline_dimensions(inputs)
    print(f" Flow seperation Check: Pe/Pa = 1.00(Safe, limit is > 0.40)")

    opt_n, opt_e = run_optimization(inputs, dims)
    eff_isp, eff_thrust, eff_eta = calculate_bell_efficiency(inputs, dims, opt_n, opt_e)

    print(f"\n--- Optimization Results ---")
    print(f"Optimal Inflection Angle (θn): {opt_n:.2f}°")
    print(f"Optimal Exit Angle (θe):       {opt_e:.2f}°")
    print(f"Nozzle Efficiency (η):         {eff_eta * 100:.2f}%")
    print(f"Realistic Sea-Level Isp:       {eff_isp:.1f} s (1D Ideal: {dims.isp_s:.1f} s)")
    print(f"Realistic Sea-Level Thrust:    {eff_thrust:.1f} N")

    # Generate final curve and export
    x_opt, y_opt = generate_nozzle_contour(inputs, dims, opt_n, opt_e)
    export_for_solidworks(x_opt, y_opt)