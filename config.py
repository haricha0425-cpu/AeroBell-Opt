from dataclasses import dataclass

@dataclass
class NozzleInputs:

    # 1. performace of operating targets
    target_thrust_N: float = 15000.0
    chamber_pressure_Pa: float = 3.0e6
    ambient_pressure_Pa: float = 101325.0

    # 2. Combustion Gas Properties (Methalox: LCH4 / LOX at O/F)
    chamber_temp_K: float = 3500.0
    gamma: float = 1.15
    molar_mass_kg_mol: float = 0.022

    # 3. Geometry and contour constrints
    contraction_ratio: float = 3.5
    bell_length_percent: float = 0.80



