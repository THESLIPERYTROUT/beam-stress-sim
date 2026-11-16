"""Stage 4 - slope and deflection by integrating curvature twice."""

import numpy as np

from .geometry import section_arrays


def cumulative_trapezoid(y, x):
    """Running trapezoid integral of y over x, starting at 0 (same length as x)."""
    return np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))))


def compute_deflection(x_arr, results, geometry, material_properties, supports):
    E = material_properties["young_modulus"]

    # build per-point EI arrays (EI varies where diameter steps)
    EI_arr = section_arrays(x_arr, geometry)["I"] * E

    theta_y_raw = cumulative_trapezoid(results["M_z"] / EI_arr, x_arr)
    theta_z_raw = cumulative_trapezoid(results["M_y"] / EI_arr, x_arr)
    delta_y_raw = cumulative_trapezoid(theta_y_raw, x_arr)
    delta_z_raw = cumulative_trapezoid(theta_z_raw, x_arr)

    # Boundary conditions come from the supports:
    #   theta(x) = theta_raw(x) + C1
    #   delta(x) = delta_raw(x) + C1*x + C2
    # every support pins delta = 0 at its position; a fixed support also pins theta = 0.
    rows, b_y, b_z = [], [], []
    for support in supports:
        xs = support["position"]
        rows.append([xs, 1])
        b_y.append(-np.interp(xs, x_arr, delta_y_raw))
        b_z.append(-np.interp(xs, x_arr, delta_z_raw))
        if support["type"] == "fixed":
            rows.append([1, 0])
            b_y.append(-np.interp(xs, x_arr, theta_y_raw))
            b_z.append(-np.interp(xs, x_arr, theta_z_raw))

    A = np.array(rows, dtype=float)
    if np.linalg.matrix_rank(A) < 2:
        raise ValueError("Supports do not constrain the deflection curve (need two bearings or one fixed support).")

    (C1_y, C2_y), *_ = np.linalg.lstsq(A, np.array(b_y), rcond=None)
    (C1_z, C2_z), *_ = np.linalg.lstsq(A, np.array(b_z), rcond=None)

    theta_y = theta_y_raw + C1_y
    theta_z = theta_z_raw + C1_z

    delta_y = delta_y_raw + C1_y * x_arr + C2_y
    delta_z = delta_z_raw + C1_z * x_arr + C2_z

    return theta_y, theta_z, delta_y, delta_z
