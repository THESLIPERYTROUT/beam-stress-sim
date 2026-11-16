"""Plots of the critical section: Mohr's circle, static failure envelopes, heatmaps."""

import numpy as np
import matplotlib.pyplot as plt

from ..units import ReportUnits, format_number
from ..geometry import section_at
from ..stress import principal_stresses, static_envelopes
from .style import OFF_SCALE_LIMIT


def plot_mohrs_circle(critical_idx, x_arr, results, geometry, unit_system="SI"):
    units = ReportUnits(unit_system)
    stress_unit = units.labels["stress"]
    x_c = x_arr[critical_idx]
    seg = section_at(x_c, geometry)
    I, J, A, c = seg["I"], seg["J"], seg["A"], seg["c"]

    # internal loads at critical section
    My  = results["M_y"][critical_idx]
    Mz  = results["M_z"][critical_idx]
    T   = results["T"][critical_idx]
    N   = results["N"][critical_idx]

    # stress components at worst point (outer fiber)
    M_total = np.sqrt(My**2 + Mz**2)
    sigma_x = (M_total * c / I) + (N / A)   # normal stress
    sigma_y = 0                               # no transverse normal stress
    tau_xy  = T * c / J                       # torsional shear

    sigma_x /= units.scales["stress"]
    tau_xy /= units.scales["stress"]
    principal = principal_stresses(sigma_x, tau_xy)
    center, radius = principal["center"], principal["radius"]
    sigma_1, sigma_2 = principal["sigma_1"], principal["sigma_2"]

    # max shear
    tau_max = radius

    # --- plot ---
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))

    # draw circle
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(center + radius * np.cos(theta),
            radius * np.sin(theta),
            color="steelblue", linewidth=1.5)

    # centre point
    ax.plot(center, 0, "ko", markersize=4)

    # current stress state point A (sigma_x, -tau_xy) and B (sigma_y, +tau_xy)
    ax.plot(sigma_x,  -tau_xy, "o", color="coral",    markersize=8, label=f"Point A  (sigma={format_number(sigma_x)} {stress_unit}, tau={format_number(-tau_xy)} {stress_unit})")
    ax.plot(sigma_y,  +tau_xy, "o", color="steelblue", markersize=8, label=f"Point B  (sigma={format_number(sigma_y)} {stress_unit}, tau={format_number(+tau_xy)} {stress_unit})")

    # diameter line A to B
    ax.plot([sigma_x, sigma_y], [-tau_xy, tau_xy],
            color="gray", linewidth=0.8, linestyle="--")

    # principal stress points on sigma axis
    ax.plot(sigma_1, 0, "^", color="red",   markersize=9, label=f"sigma_1 = {format_number(sigma_1)} {stress_unit}")
    ax.plot(sigma_2, 0, "v", color="green", markersize=9, label=f"sigma_2 = {format_number(sigma_2)} {stress_unit}")

    # max shear point
    ax.plot(center, tau_max, "s", color="purple", markersize=8, label=f"tau_max = {format_number(tau_max)} {stress_unit}")

    # reference lines
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)

    # annotations
    ax.annotate(f"C = {format_number(center)} {stress_unit}", xy=(center, 0),
                xytext=(center, radius * 0.15),
                ha="center", fontsize=9, color="black")

    ax.set_xlabel(f"Normal stress sigma ({stress_unit})")
    ax.set_ylabel(f"Shear stress tau ({stress_unit})")
    ax.set_title(f"Mohr's circle - critical section x = {units.number(x_c, 'length')} {units.labels['length']}  (d = {units.number(seg['diameter'], 'diameter')} {units.labels['diameter']})")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.show()


def plot_static_envelope(critical_idx, x_arr, stresses, case):
    """
    Static design plot at the critical section: MSS hexagon and distortion-energy
    ellipse at yield and at the target factor of safety, with the operating point
    (sigma_1, sigma_2) and its load line.
    """
    units = ReportUnits(case["unit_system"])
    scale, stress_unit = units.scales["stress"], units.labels["stress"]
    sigma, tau, sigma_vm = stresses
    principal = principal_stresses(sigma[critical_idx], tau[critical_idx])
    s1, s2 = principal["sigma_1"], principal["sigma_2"]
    Sy, target = case["yield_strength"], case["target_factor_of_safety"]
    # In plane stress the third principal stress is 0, so MSS uses the largest of the three differences.
    tau_span = max(s1, s2, 0.0) - min(s1, s2, 0.0)
    n_mss = Sy / tau_span if tau_span > 0 else np.inf
    n_de = Sy / sigma_vm[critical_idx] if sigma_vm[critical_idx] > 0 else np.inf

    fig, ax = plt.subplots(figsize=(8, 8))
    for strength, style, width, suffix in ((Sy, "-", 1.8, "yield"),
                                           (Sy / target, "--", 1.1, f"design, n = {format_number(target)}")):
        hexagon, ellipse = static_envelopes(strength / scale)
        ax.plot(*hexagon.T, color="steelblue", linestyle=style, linewidth=width,
                label=f"MSS (Tresca) hexagon, {suffix}")
        ax.plot(*ellipse.T, color="mediumvioletred", linestyle=style, linewidth=width,
                label=f"Distortion-energy ellipse, {suffix}")

    px, py = s1 / scale, s2 / scale
    limit = 1.6 * Sy / scale
    reach = max(abs(px), abs(py)) / limit
    # A point a little outside the envelopes widens the axes; one far outside is
    # drawn as an arrow at the plot edge so the envelopes stay readable.
    if 0.9 < reach <= OFF_SCALE_LIMIT:
        limit *= reach * 1.15
        reach = 0.0
    point_label = (f"operating point: sigma_1 = {format_number(px)}, sigma_2 = {format_number(py)} {stress_unit}\n"
                   f"  n_MSS = {format_number(n_mss)}, n_DE = {format_number(n_de)}")
    if reach <= 0.9:
        ax.plot(px, py, "o", color="red", markersize=8, zorder=5, label=point_label)
        # The load line ends where it meets the DE ellipse (or MSS, whichever is farther).
        end = max(n_mss, n_de)
        line_end = (end * px, end * py) if np.isfinite(end) else None
    else:
        edge = 0.95 / reach
        line_end = (edge * px, edge * py)
        ax.annotate("", xy=line_end, xytext=(0.8 * line_end[0], 0.8 * line_end[1]),
                    arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
        ax.plot([], [], marker=r"$\rightarrow$", color="red", linestyle="none", markersize=10,
                label=f"{point_label}\n  [off scale]")
    if line_end is not None:
        ax.plot([0, line_end[0]], [0, line_end[1]], color="red", linewidth=0.8, linestyle=":", label="load line")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Principal stress sigma_A ({stress_unit})")
    ax.set_ylabel(f"Principal stress sigma_B ({stress_unit})")
    ax.set_title(f"Static failure envelopes - critical section x = {units.number(x_arr[critical_idx], 'length')} "
                 f"{units.labels['length']}  (Sy = {units.number(Sy, 'stress')} {stress_unit})")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def annotate_section_extremes(ax, Y, Z, data, stress_unit, signed, whole_rim=False):
    """Mark the maximum (and, for signed data, minimum) of one cross-section heatmap."""
    if not np.any(np.nan_to_num(data) != 0):
        return
    picks = [("max", np.nanargmax(data))]
    if signed and np.nanmin(data) < 0:
        picks.append(("min", np.nanargmin(data)))
    if not signed:
        picks = [("max", np.nanargmax(np.abs(data)))]
    text_box = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="black", alpha=0.85)
    for name, flat in picks:
        y, z, value = Y.flat[flat], Z.flat[flat], data.flat[flat]
        ax.plot(y, z, marker="o", markersize=7, markerfacecolor="none", markeredgecolor="black",
                markeredgewidth=1.6, linestyle="none", zorder=6)
        label = f"{name} {format_number(value)} {stress_unit}" + ("\n(entire rim)" if whole_rim else "")
        # Text sits toward the center so it stays inside the section.
        ax.annotate(label, xy=(y, z), xytext=(0.45 * y, 0.45 * z), ha="center", va="center", fontsize=8,
                    bbox=text_box, arrowprops=dict(arrowstyle="->", color="black", lw=1), zorder=7)


def plot_section_heatmap(Y, Z, section_stresses, critical_x, unit_system="SI"):
    units = ReportUnits(unit_system)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Critical section at x = {units.number(critical_x, 'length')} {units.labels['length']}")
    for ax, data, title, signed, whole_rim in zip(
        axes, section_stresses,
        ["Normal stress sigma", "Shear stress tau", "Von Mises sigma_vm"],
        (True, False, False), (False, True, False),
    ):
        im = ax.contourf(Y / units.scales["diameter"], Z / units.scales["diameter"],
                         data / units.scales["stress"], levels=100, cmap="RdBu_r")
        plt.colorbar(im, ax=ax, label=units.labels["stress"])
        annotate_section_extremes(ax, Y / units.scales["diameter"], Z / units.scales["diameter"],
                                  data / units.scales["stress"], units.labels["stress"], signed, whole_rim)
        ax.set_title(f"{title} ({units.labels['stress']})")
        ax.set_aspect("equal")
        ax.set_xlabel(f"y ({units.labels['diameter']})")
        ax.set_ylabel(f"z ({units.labels['diameter']})")
    plt.tight_layout()
    plt.show()
