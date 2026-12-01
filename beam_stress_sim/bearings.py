"""Stage 7 - rolling-bearing selection: minimum catalog C10 (Shigley ch. 11)."""

import numpy as np

# Rolling-bearing selection (Shigley ch. 11). Load-life exponent a by type, and
# default Weibull parameters of manufacturer 2 in Shigley Table 11-6, whose
# catalog ratings are for an L10 life of 1e6 revolutions.
BEARING_EXPONENTS = {"ball": 3.0, "roller": 10 / 3}
BEARING_DEFAULTS = {"rating_life": 1e6, "weibull_x0": 0.02,
                    "weibull_theta": 4.459, "weibull_b": 1.483}


def required_c10(design_load, settings):
    """
    Minimum catalog basic dynamic load rating C10 (Shigley eq. 11-10):

        C10 = a_f F_D [ x_D / (x0 + (theta - x0) (ln 1/R_D)^(1/b)) ]^(1/a)

    with x_D = L_D / L_R the design life as a multiple of the rating life.
    design_load is the radial load F_D before the application factor a_f.
    """
    x0, theta, b = settings["weibull_x0"], settings["weibull_theta"], settings["weibull_b"]
    design_revolutions = 60 * settings["design_life"] * settings["speed"]
    x_d = design_revolutions / settings["rating_life"]
    life_at_reliability = x0 + (theta - x0) * np.log(1 / settings["reliability"]) ** (1 / b)
    a = BEARING_EXPONENTS[settings["type"]]
    life_factor = (x_d / life_at_reliability) ** (1 / a)
    return {
        "design_revolutions": design_revolutions, "x_D": x_d, "a": a,
        "life_factor": life_factor,   # C10 / (a_f F_D)
        "C10": settings["application_factor"] * np.asarray(design_load, dtype=float) * life_factor,
    }


def compute_bearings(case, all_loads):
    """
    Radial load and minimum C10 at every bearing support, from the solved reactions.

    C10 is sized on the radial load alone. A thrust bearing's axial load is
    reported so an equivalent load can be worked out from the catalog's X, Y factors.
    """
    settings = case["bearings"]
    rows = []
    for support in case["supports"]:
        if support["type"] not in ("bearing", "thrust bearing"):
            continue
        force = np.sum([load["force"] for load in all_loads
                        if load["type"] == "reaction" and load["position"] == support["position"]], axis=0)
        radial = float(np.hypot(force[1], force[2]))
        sizing = required_c10(radial, settings)
        rows.append({"position": support["position"], "radial_load": radial,
                     "axial_load": float(abs(force[0])),
                     "design_load": settings["application_factor"] * radial,
                     "C10": float(sizing["C10"])})
    sizing = required_c10(0.0, settings)
    return {
        "design_revolutions": sizing["design_revolutions"], "x_D": sizing["x_D"],
        "a": sizing["a"], "life_factor": sizing["life_factor"],
        "combined_reliability": settings["reliability"] ** len(rows),
        "bearings": rows,
    }
