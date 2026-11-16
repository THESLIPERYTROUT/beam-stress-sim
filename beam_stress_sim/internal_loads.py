"""Stage 3 - shear, bending, torsion and axial load along the shaft."""

import numpy as np


def S(x, a, n):
    """
    Singularity function <x - a>^n, evaluated elementwise over x.

    n < 0  : not integrated (Dirac / doublet) — returns 1 if x == a else 0
    n >= 0 : Macaulay bracket — returns (x-a)^n if x >= a, else 0
             (right-continuous, so a load at x = a is counted at x = a)
    """
    x = np.asarray(x, dtype=float)
    if n < 0:
        value = np.isclose(x, a).astype(float)
    else:
        value = np.where(x >= a, np.maximum(x - a, 0.0)**n, 0.0)
    return float(value) if value.ndim == 0 else value


def compute_internal_loads(x_arr, all_loads):
    results = {
        "V_y": np.zeros(len(x_arr)),
        "V_z": np.zeros(len(x_arr)),
        "M_y": np.zeros(len(x_arr)),
        "M_z": np.zeros(len(x_arr)),
        "T":   np.zeros(len(x_arr)),
        "N":   np.zeros(len(x_arr)),
    }

    for load in all_loads:
        a  = load["position"]
        Fx, Fy, Fz = load["force"]
        Mx, My, Mz = load["moment"]
        step = S(x_arr, a, 0)
        ramp = S(x_arr, a, 1)

        # shear — point force uses ⟨x-a⟩⁰
        results["V_y"] += Fy * step
        results["V_z"] += Fz * step

        # moment — point force uses ⟨x-a⟩¹, point moment uses ⟨x-a⟩⁰
        results["M_z"] += Fy * ramp   # Fy bends about z
        results["M_y"] += Fz * ramp   # Fz bends about y

        # applied couples. Sign convention matches the statics solver
        # (sum Mz = Mz + Fy*x, sum My = My - Fz*x) with M_z' = V_y and M_y' = V_z,
        # so a z-couple enters with the opposite sign to a force's moment.
        results["M_z"] -= Mz * step
        results["M_y"] += My * step

        # torsion and axial
        results["T"]   += Mx * step
        results["N"]   += Fx * step

    return results
