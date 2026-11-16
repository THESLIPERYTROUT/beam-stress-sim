"""Stage 5 - nominal stresses, principal stresses and static (yield) design."""

import numpy as np

from .geometry import section_arrays, section_at


def compute_stress(x_arr, results, geometry):
    sec = section_arrays(x_arr, geometry)
    M_total = np.hypot(results["M_y"], results["M_z"])
    sigma = (M_total * sec["c"] / sec["I"]) + (results["N"] / sec["A"])
    tau   = results["T"] * sec["c"] / sec["J"]

    sigma_vm = np.sqrt(sigma**2 + 3 * tau**2)

    return sigma, tau, sigma_vm


def msst_factor_of_safety(sigma, tau, yield_strength):
    """Maximum-shear-stress (Tresca) factor of safety, n = Sy / (2 tau_max); inf where unloaded."""
    tau_msst = np.hypot(sigma / 2, tau)
    return np.divide(
        yield_strength, 2 * tau_msst,
        out=np.full_like(tau_msst, np.inf), where=tau_msst > 0,
    )


def principal_stresses(sigma_x, tau_xy):
    """Plane stress properties, in Pa and degrees, for sigma_y = 0."""
    center = sigma_x / 2
    radius = np.hypot(center, tau_xy)
    return {
        "center": center,
        "radius": radius,
        "sigma_1": center + radius,
        "sigma_2": center - radius,
        "theta_p": 0.5 * np.degrees(np.arctan2(tau_xy, center)),
    }


def critical_section_heatmap(critical_idx, x_arr, results, geometry):
    x_c = x_arr[critical_idx]
    seg = section_at(x_c, geometry)
    I, J, A, c = seg["I"], seg["J"], seg["A"], seg["c"]

    # internal loads at critical section
    My = results["M_y"][critical_idx]
    Mz = results["M_z"][critical_idx]
    T  = results["T"][critical_idx]
    N  = results["N"][critical_idx]

    # build a 2D grid over the cross section
    n    = 300
    coords = np.linspace(-c, c, n)
    Y, Z  = np.meshgrid(coords, coords)

    # mask to circular section
    mask = (Y**2 + Z**2) <= c**2

    # normal stress at each point (y, z)
    sigma = np.where(mask,
        N/A + (Mz * Y / I) + (My * Z / I),
        np.nan
    )

    # signed torsional shear stress at each point
    r   = np.sqrt(Y**2 + Z**2)
    tau = np.where(mask, T * r / J, np.nan)

    # von Mises
    sigma_vm = np.where(mask,
        np.sqrt(sigma**2 + 3 * tau**2),
        np.nan
    )

    return Y, Z, sigma, tau, sigma_vm


def required_diameter_msst(M, T, Sy, n):
    """
    M  = resultant bending moment at section (N·m)
    T  = torque at section (N·m)
    Sy = yield strength (Pa)
    n  = desired factor of safety
    """
    return ((32 * n / (np.pi * Sy)) * np.sqrt(M**2 + T**2)) ** (1/3)


def static_envelopes(strength):
    """
    Plane-stress yield envelopes in principal axes (sigma_A, sigma_B), as (N, 2) arrays:
    the maximum-shear-stress (Tresca) hexagon and the distortion-energy (von Mises)
    ellipse sigma_A^2 - sigma_A sigma_B + sigma_B^2 = strength^2.
    """
    hexagon = strength * np.array([(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (1, 0)], float)
    t = np.linspace(0, 2 * np.pi, 361)
    # Along / across the sigma_A = sigma_B diagonal the semi-axes are sqrt(2) and sqrt(2/3).
    u, v = np.sqrt(2) * np.cos(t), np.sqrt(2 / 3) * np.sin(t)
    ellipse = strength * np.column_stack(((u + v) / np.sqrt(2), (u - v) / np.sqrt(2)))
    return hexagon, ellipse
