import math
from dataclasses import dataclass
from config import NozzleInputs

R_UNIVERSAL = 8.314462618

@dataclass

class NozzleDimensions:
    throat_area_m2: float
    throat_radius_mm: float
    exit_area_m2: float
    exit_radius_mm: float
    chamber_radius_mm: float
    expansion_ratio: float
    exit_mach: float
    mass_flow_rate_kg_s: float
    isp_s: float

def calculate_baseline_dimensions(inp: NozzleInputs) -> NozzleDimensions:
    g = inp.gamma
    R_specific = R_UNIVERSAL/inp.molar_mass_kg_mol

    pressure_ratio = inp.chamber_pressure_Pa/inp.ambient_pressure_Pa
    mach_exit = math.sqrt((2.0/(g-1.0))*(pressure_ratio**((g-1.0)/g)-1.0))
    term1 = 1.0/mach_exit
    term2 = (2.0 / (g + 1.0))*(1.0 + ((g - 1.0)/2.0)*(mach_exit **2))
    exponent = (g + 1.0)/(2.0*(g - 1.0))
    expansion_ratio = term1 * (term2**exponent)

    c_star = math.sqrt(R_specific * inp.chamber_temp_K) / (math.sqrt(g)*((2.0/(g + 1.0))**((g+1.0)/(2.0*(g-1.0)))))

    cf_term1 = (2.0*(g**2))/(g - 1.0)
    cf_term2 = (2.0 / (g + 1.0))**((g+1.0)/(g-1.0))
    cf_term3 = 1.0 - ((inp.ambient_pressure_Pa/inp.chamber_pressure_Pa)**((g - 1.0)/g))
    c_f = math.sqrt(cf_term1 * cf_term2 * cf_term3)

    throat_area = inp.target_thrust_N/(inp.chamber_pressure_Pa*c_f)
    exit_area = throat_area * expansion_ratio
    chamber_area = throat_area*inp.contraction_ratio

    throat_radius_mm = math.sqrt(throat_area/math.pi)*1000
    exit_radius_mm = math.sqrt(exit_area/math.pi)*1000.0
    chamber_radius_mm = math.sqrt(chamber_area/math.pi) * 1000.0

    mass_flow = (inp.chamber_pressure_Pa*throat_area)/c_star
    isp = inp.target_thrust_N/(mass_flow*9.80665)

    return NozzleDimensions(
        throat_area_m2=throat_area,
        throat_radius_mm=throat_radius_mm,
        exit_area_m2=exit_area,
        exit_radius_mm=exit_radius_mm,
        chamber_radius_mm=chamber_radius_mm,
        expansion_ratio=expansion_ratio,
        exit_mach=mach_exit,
        mass_flow_rate_kg_s= mass_flow,
        isp_s= isp
    )

if __name__ == '__main__':
    inputs = NozzleInputs()
    dims = calculate_baseline_dimensions(inputs)
    print(f"Throat radius: {dims.throat_radius_mm}")
    print(f"Exit radius: {dims.exit_radius_mm}")
    print(f"Chamber radius: {dims.chamber_radius_mm}")
    print(f"Expansion ratio: {dims.expansion_ratio}")
    print(f"Exit mach: {dims.exit_mach}")
    print(f"Mass flow rate: {dims.mass_flow_rate_kg_s}")
    print(f"Isp: {dims.isp_s}")
