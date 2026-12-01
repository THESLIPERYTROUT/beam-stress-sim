"""Stage 1 - applied loads: turn gears into forces and couples on the shaft centerline."""

import numpy as np

# Unit vectors from the modeled shaft toward the mating external spur gear.
# +x runs along the shaft. Viewed from the +x end toward the origin, with
# +y up, +z points left: top = +y, bottom = -y, left = +z, right = -z.
MESH_DIRECTIONS = {
    "top": (1.0, 0.0), "right": (0.0, -1.0),
    "bottom": (-1.0, 0.0), "left": (0.0, 1.0),
}
GEAR_TYPES = ("driving gear", "driven gear")
LOAD_TYPES = (*GEAR_TYPES, "point load", "point moment")


def resolve_gear_loads(loads):
    """
    Fill in "force" and "moment" on every gear load, in place.

    Shaft power and speed come from the driving gear. Point loads and point
    moments already carry their force / moment and are left alone.
    """
    driving_gear = next((load for load in loads if load["type"] == "driving gear"), None)

    for load in loads:
        if load["type"] in GEAR_TYPES:
            if driving_gear is None:
                raise ValueError("A 'driven gear' load requires a 'driving gear' load to supply shaft power/speed.")

            P = driving_gear["power"]
            N = driving_gear["speed"]
            d = load["diameter"]  # meters, matching the rest of the solver

            Wt = (60 * P) / (d * np.pi * N)
            # tooth_angle is the normal pressure angle. A helix angle psi raises
            # the radial force (transverse pressure angle) and adds a thrust
            # Wa along the shaft; psi = 0 is a spur gear.
            psi = np.radians(load.get("helix_angle", 0.0))
            Wr = Wt * np.tan(np.radians(load["tooth_angle"])) / np.cos(psi)
            Wa = load.get("thrust_direction", 1) * Wt * np.tan(psi)
            ny, nz = MESH_DIRECTIONS[load["meshing orientation"]]
            # Preserve the solver's torque convention: driving gear adds +Mx,
            # driven gear removes it (-Mx). For an external mesh the radial
            # force is -Wr*n, and the +Mx tangential direction is x_hat cross n.
            sign = 1 if load["type"] == "driving gear" else -1
            load["force"] = (Wa, -Wr * ny - sign * Wt * nz,
                                 -Wr * nz + sign * Wt * ny)
            # Transfer the contact force to the shaft centerline with its
            # equivalent couple, M = r x F with r = (d/2) n:
            # Mx = r_y*Fz - r_z*Fy = sign * radius * Wt, and the thrust adds
            # My = r_z*Fx, Mz = -r_y*Fx.
            load["moment"] = (sign * (d / 2) * Wt, (d / 2) * nz * Wa, -(d / 2) * ny * Wa)
        elif load["type"] not in LOAD_TYPES:
            raise NotImplementedError(f"Load type '{load['type']}' not implemented")
    return loads
