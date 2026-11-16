"""Fatigue plots: factor of safety along the shaft and the mean-alternating diagram."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ..units import ReportUnits, format_number
from ..fatigue import FATIGUE_CRITERIA, criterion_envelope, fatigue_stress_state, marin_factors
from .style import CRITERION_COLORS, OFF_SCALE_LIMIT


def plot_fatigue_fos(x_arr, fos_static, fatigue, case):
    """Factors of safety along the shaft: static MSST, fatigue and Langer yield."""
    units = ReportUnits(case["unit_system"])
    x_plot = x_arr / units.scales["length"]
    target = case["target_factor_of_safety"]
    # Unloaded stations have infinite FOS; cap the axis so the interesting range shows.
    finite = np.concatenate([f[np.isfinite(f)] for f in
                             (fos_static, fatigue["fos_fatigue"], fatigue["fos_yield"])])
    cap = max(4 * target, 1.2 * np.min(finite)) if finite.size else 4 * target

    fig, ax = plt.subplots(figsize=(14, 6))
    for values, label, color in ((fos_static, "static yield (MSST, nominal)", "gray"),
                                 (fatigue["fos_yield"], "first-cycle yield (Langer, with Kf)", "darkorange"),
                                 (fatigue["fos_fatigue"], f"fatigue ({FATIGUE_CRITERIA[case['fatigue']['criterion']]})", "steelblue")):
        ax.plot(x_plot, np.minimum(values, cap), label=label, color=color, linewidth=1.5)
    # Other criteria for comparison, thin and dashed.
    for criterion, values in fatigue["fos_by_criterion"].items():
        if criterion != case["fatigue"]["criterion"]:
            ax.plot(x_plot, np.minimum(values, cap), label=f"fatigue ({FATIGUE_CRITERIA[criterion]})",
                    color=CRITERION_COLORS[criterion], linewidth=0.9, linestyle="--")
    ax.axhline(target, color="red", linestyle="--", linewidth=1, label=f"target FOS = {format_number(target)}")
    for i, raiser in enumerate(fatigue["raisers"]):
        ax.axvline(raiser["position"] / units.scales["length"], color="purple", linestyle=":",
                   linewidth=1, label="stress raiser" if i == 0 else None)
    idx = fatigue["critical_idx"]
    ax.plot(x_plot[idx], min(fatigue["fos_fatigue"][idx], cap), "o", color="steelblue")
    ax.set_ylim(0, cap)
    ax.set_xlabel(f"x ({units.labels['length']})")
    ax.set_ylabel(f"factor of safety (capped at {format_number(cap)})")
    ax.set_title(f"Factor of safety along the shaft - {Path(case['case_path']).name}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_fatigue_diagram(x_arr, fatigue, case):
    """Mean-alternating (Haigh) diagram at the fatigue critical section, all criteria."""
    units = ReportUnits(case["unit_system"])
    scale = units.scales["stress"]
    settings = case["fatigue"]
    idx = fatigue["critical_idx"]
    Se, Sut, Sy = fatigue["Se"][idx], case["ultimate_strength"], case["yield_strength"]
    sm = np.linspace(0, Sut, 400)
    selected = settings["criterion"]
    envelopes = {criterion: criterion_envelope(sm, Se, Sut, Sy, criterion)
                 for criterion in ("goodman", "gerber", "asme-elliptic", "soderberg")}

    fig, ax = plt.subplots(figsize=(9, 8))
    for criterion, envelope in envelopes.items():
        keep = envelope >= 0
        n_c = fatigue["fos_by_criterion"][criterion][idx]
        is_selected = criterion == selected
        ax.plot(sm[keep] / scale, envelope[keep] / scale, color=CRITERION_COLORS[criterion],
                linewidth=2.2 if is_selected else 1.0, linestyle="-" if is_selected else "--",
                label=f"{FATIGUE_CRITERIA[criterion]}{' (selected)' if is_selected else ''}, "
                      f"n = {format_number(n_c)}")
    ax.plot([0, Sy / scale], [Sy / scale, 0], color="darkorange", linestyle="--", linewidth=1.2,
            label="Langer first-cycle yield line")
    vm_a, vm_m = fatigue["vm_a"][idx], fatigue["vm_m"][idx]
    n = fatigue["fos_fatigue"][idx]
    x_max = 1.05 * max(Sut, Sy) / scale
    y_max = 1.05 * max(Se, Sy) / scale
    px, py = vm_m / scale, vm_a / scale
    # A point a little outside the envelopes widens the axes; one far outside
    # (n well below 1) would shrink the envelopes to nothing, so it is drawn
    # as an arrow on the plot edge, pointing along the load line instead.
    overshoot = max(px / x_max, py / y_max)
    if 1 < overshoot <= OFF_SCALE_LIMIT:
        x_max, y_max = x_max * overshoot * 1.05, y_max * overshoot * 1.05
        overshoot = 1.0
    point_label = (f"operating point (n = {format_number(n)}): sigma_m' = {format_number(px)}, "
                   f"sigma_a' = {format_number(py)} {units.labels['stress']}")
    if overshoot <= 1:
        ax.plot(px, py, "o", color="red", markersize=8, label=point_label)
        line_end = (n * px, n * py) if np.isfinite(n) else None
    else:
        edge = 0.97 / overshoot   # fraction of the way to the point that lands just inside the axes
        ex, ey = edge * px, edge * py
        ax.annotate("", xy=(ex, ey), xytext=(0.8 * ex, 0.8 * ey),
                    arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
        ax.plot([], [], marker=r"$\rightarrow$", color="red", linestyle="none", markersize=10,
                label=f"{point_label}\n  [off scale, {format_number(overshoot)}x beyond axes]")
        ax.text(ex - 0.06 * x_max, ey, "operating point\noff scale", color="red", fontsize=8,
                ha="right", va="top")
        line_end = (ex, ey)
    if line_end is not None:
        ax.plot([0, line_end[0]], [0, line_end[1]], color="red", linewidth=0.8,
                linestyle=":", label="load line")

    # Design point: this section's stresses at the diameter that just meets the
    # target FOS (selected criterion and Langer yield, Kf held fixed). Se changes
    # with diameter through kb, so the design line uses Se at that diameter.
    d_req = fatigue["d_required"][idx]
    if d_req > 0:
        target = case["target_factor_of_safety"]
        design = fatigue_stress_state(d_req, fatigue["M"][idx], fatigue["T"][idx], fatigue["N"][idx],
                                      fatigue["Kf"][idx], fatigue["Kfs"][idx],
                                      settings["torque_alternating_fraction"])
        Se_req = float(marin_factors(d_req, Sut, settings)["Se"])
        # A constant-n line is the failure line shrunk toward the origin by 1/n on both axes.
        design_line = criterion_envelope(sm, Se_req, Sut, Sy, selected) / target
        keep = design_line >= 0
        ax.plot(sm[keep] / target / scale, design_line[keep] / scale, color=CRITERION_COLORS[selected],
                linewidth=1.0, linestyle=":",
                label=f"{FATIGUE_CRITERIA[selected]} design line, n = {format_number(target)}")
        dx, dy = design["vm_m"] / scale, design["vm_a"] / scale
        d_label = f"d = {units.number(d_req, 'diameter')} {units.labels['diameter']}"
        ax.plot(dx, dy, "*", color="green", markersize=14, markeredgecolor="black", zorder=5,
                label=f"target FOS = {format_number(target)} point: required {d_label} "
                      f"(current {units.number(fatigue['diameter'][idx], 'diameter')} "
                      f"{units.labels['diameter']})")
        ax.annotate(f"required {d_label}\n(n = {format_number(target)})", xy=(dx, dy),
                    xytext=(10, 10), textcoords="offset points", fontsize=8, color="green",
                    fontweight="bold")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xlabel(f"von Mises mean stress sigma_m' ({units.labels['stress']})")
    ax.set_ylabel(f"von Mises alternating stress sigma_a' ({units.labels['stress']})")
    ax.set_title(f"Fatigue diagram - critical section x = {units.number(x_arr[idx], 'length')} "
                 f"{units.labels['length']}  (Se = {units.number(Se, 'stress')} {units.labels['stress']})")
    # Below the axes, so it never hides the edge arrow or the envelopes.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
