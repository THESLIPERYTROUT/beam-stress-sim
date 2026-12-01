"""Stage 2 - support reactions from global equilibrium."""

import numpy as np

from .loads import resolve_gear_loads


def build_load_list(loads, supports):
    """
    Returns a unified list of all loads including reactions.
    Reactions are solved here from equilibrium, then injected back
    as point loads/moments so the singularity engine treats everything uniformly.
    """
    all_loads = resolve_gear_loads(loads.copy())
    all_loads.extend(solve_reactions(all_loads, supports))
    return all_loads


def solve_reactions(all_loads, supports):
    """
    Support reactions from the six global equilibrium equations (moments about x = 0).

    A bearing reacts Fy and Fz, a thrust bearing Fx as well, and a fixed
    support all six components.
    Returns one "reaction" load per unknown.
    """
    statics_solver_matrix = []
    unknowns = []

    for support in supports:
        if support["type"] == "bearing":
            d = support["position"]

            col_Fy = [0,  1,  0,  0,  0,  d]
            col_Fz = [0,  0,  1,  0, -d,  0]

            statics_solver_matrix.append(col_Fy)
            statics_solver_matrix.append(col_Fz)
            unknowns.append({"dof": "Fy", "position": d})
            unknowns.append({"dof": "Fz", "position": d})
        elif support["type"] == "thrust bearing":
            # A bearing that also locates the shaft axially (takes helical gear thrust).
            d = support["position"]
            statics_solver_matrix.extend(([1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, d], [0, 0, 1, 0, -d, 0]))
            unknowns.extend({"dof": dof, "position": d} for dof in ("Fx", "Fy", "Fz"))
        elif support["type"] == "fixed":
            d = support["position"]

            col_Fx = [1,  0,  0,  0,  0,  0]
            col_Fy = [0,  1,  0,  0,  0,  d]
            col_Fz = [0,  0,  1,  0, -d,  0]
            col_Mx = [0,  0,  0,  1,  0,  0]
            col_My = [0,  0,  0,  0,  1,  0]
            col_Mz = [0,  0,  0,  0,  0,  1]

            statics_solver_matrix.append(col_Fx)
            statics_solver_matrix.append(col_Fy)
            statics_solver_matrix.append(col_Fz)
            statics_solver_matrix.append(col_Mx)
            statics_solver_matrix.append(col_My)
            statics_solver_matrix.append(col_Mz)
            unknowns.append({"dof": "Fx", "position": d})
            unknowns.append({"dof": "Fy", "position": d})
            unknowns.append({"dof": "Fz", "position": d})
            unknowns.append({"dof": "Mx", "position": d})
            unknowns.append({"dof": "My", "position": d})
            unknowns.append({"dof": "Mz", "position": d})
        else:
            raise NotImplementedError(f"Support type '{support['type']}' not implemented")

    A = np.array(statics_solver_matrix).T  # (6, n_unknowns)

    b = np.array([
        -sum(load["force"][0]  for load in all_loads),   # ΣFx
        -sum(load["force"][1]  for load in all_loads),   # ΣFy
        -sum(load["force"][2]  for load in all_loads),   # ΣFz
        -sum(load["moment"][0] for load in all_loads),   # ΣMx
        -sum(load["moment"][1] - load["force"][2] * load["position"] for load in all_loads),  # ΣMy
        -sum(load["moment"][2] + load["force"][1] * load["position"] for load in all_loads),  # ΣMz
    ])

    reactions, residuals, rank, _ = np.linalg.lstsq(A, b, rcond=None)

    if rank < A.shape[1]:
        raise ValueError("The system is statically indeterminate or has insufficient supports to solve for reactions.")

    if not np.allclose(A @ reactions, b, atol=1e-8, rtol=1e-8):
        raise ValueError(
            "Support configuration is unstable or incompatible with the applied loads."
        )

    # Map each solved unknown back to a point load / moment
    reaction_loads = []
    for value, unknown in zip(reactions, unknowns):
        force  = [0, 0, 0]
        moment = [0, 0, 0]

        if unknown["dof"] == "Fy": force[1] = value
        if unknown["dof"] == "Fz": force[2] = value
        if unknown["dof"] == "Fx": force[0] = value
        if unknown["dof"] == "Mx": moment[0] = value
        if unknown["dof"] == "My": moment[1] = value
        if unknown["dof"] == "Mz": moment[2] = value

        reaction_loads.append({
            "type":     "reaction",
            "position": unknown["position"],
            "force":    tuple(force),
            "moment":   tuple(moment),
        })

    return reaction_loads


def validate_global_equilibrium(all_loads, atol=1e-6):
    residuals = {
        "sum_fx": sum(l["force"][0] for l in all_loads),
        "sum_fy": sum(l["force"][1] for l in all_loads),
        "sum_fz": sum(l["force"][2] for l in all_loads),
        "sum_mx": sum(l["moment"][0] for l in all_loads),
        "sum_my": sum(l["moment"][1] - l["force"][2] * l["position"] for l in all_loads),
        "sum_mz": sum(l["moment"][2] + l["force"][1] * l["position"] for l in all_loads),
    }

    if not all(np.isclose(value, 0.0, atol=atol) for value in residuals.values()):
        raise ValueError(f"Global equilibrium check failed: {residuals}")

    return residuals
