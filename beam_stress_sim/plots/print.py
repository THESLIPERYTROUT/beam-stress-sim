"""Design print of the as-designed shaft: dimensioned profile, fits, tolerances and notes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..fatigue import DEFAULT_FILLET_RATIO
from ..units import ReportUnits, format_number

FIT_COLORS = {"bearing": "#dbe7f5", "gear": "#f6e3cc", "free": "white"}
FIT_LABELS = {"bearing": "BEARING SEAT", "gear": "GEAR SEAT"}


def _fixed(value, decimals):
    return f"{value:.{decimals}f}"


def diameter_callout(section, scale, imperial):
    """Drawing text for a section diameter with its tolerance, in display units."""
    decimals = 4 if imperial else 3
    general = section["tolerance"] == "general"
    # Toleranced inch seats carry four places, general-tolerance diameters three.
    nominal = (_fixed(section["diameter"] / scale, 3 if general else 4) if imperial
               else _fixed(section["diameter"] / scale, 2).rstrip("0").rstrip("."))
    upper, lower = section["upper"] / scale, section["lower"] / scale
    if general:
        return f"Ø{nominal} ±{_fixed(upper, decimals).rstrip('0').rstrip('.')}"
    limits = f"{upper:+.{decimals}f} / {lower:+.{decimals}f}"
    if section["tolerance"] == "limits":
        return f"Ø{nominal}\n{limits}"
    return f"Ø{nominal} {section['tolerance']}\n({limits})"


def print_notes(solution):
    """The three note columns under the drawing: general notes, sections, components."""
    case, design = solution.case, solution.design
    units = ReportUnits(case["unit_system"])
    imperial = case["unit_system"] == "Imperial"
    scale, unit = units.scales["diameter"], units.labels["diameter"]

    def length(value, decimals=None):
        return _fixed(value / scale, decimals if decimals is not None else (3 if imperial else 2))

    general = [
        f"SHAFT - {Path(case['case_path']).stem}",
        f"DIMENSIONS IN {'INCHES' if imperial else 'MILLIMETRES'}",
        f"UNTOLERANCED DIAMETERS ±{length(case['shaft_design']['general_tolerance'])}",
        f"MATERIAL Sy = {units.number(case['yield_strength'], 'stress')} {units.labels['stress']}"
        + (f", Sut = {units.number(case['ultimate_strength'], 'stress')} {units.labels['stress']}"
           if case["ultimate_strength"] else ""),
    ]
    if case.get("fatigue"):
        general.append(f"SURFACE FINISH: {case['fatigue']['surface_finish'].upper()}")
    fillets = []
    for i, seg in enumerate(case["geometry"][1:], start=1):
        smaller = min(seg["diameter"], case["geometry"][i - 1]["diameter"])
        if not np.isclose(seg["diameter"], case["geometry"][i - 1]["diameter"]):
            fillets.append((seg["start"], seg.get("fillet_radius", DEFAULT_FILLET_RATIO * smaller),
                            "fillet_radius" not in seg))
    if fillets:
        radii = {round(r / scale, 6) for _, r, _ in fillets}
        if len(radii) == 1:
            general.append(f"ALL SHOULDER FILLETS R{length(fillets[0][1])}"
                           + (" (ASSUMED 0.02 d)" if fillets[0][2] else ""))
        else:
            general += [f"FILLET AT {length(x)}: R{length(r)}" + (" (ASSUMED)" if assumed else "")
                        for x, r, assumed in fillets]
    general.append(f"MIN FACTOR OF SAFETY {format_number(min(s['fos'] for s in design.sections))} "
                   f"(TARGET {format_number(case['target_factor_of_safety'])})")
    general.append("BREAK SHARP EDGES")

    sections = ["SECTIONS (FROM LEFT END)"]
    for number, s in enumerate(design.sections, start=1):
        fit = FIT_LABELS.get(s["fit"], "FREE")
        sections.append(f"{number:>2}  {length(s['start']):>8} - {length(s['end']):<8} "
                        f"{diameter_callout(s, scale, imperial).splitlines()[0]:<16} {fit}")

    components = ["COMPONENTS"]
    for row in (solution.bearings or {}).get("bearings", []):
        components.append(f"BEARING AT {length(row['position'])}: C10 >= "
                          f"{units.number(row['C10'], 'force')} {units.labels['force']}")
    for row in (solution.gears or {}).get("gears", []):
        width = row.get("face_width")
        components.append(f"{row['kind'].upper()} GEAR AT {length(row['position'])}: {row['teeth']}T, "
                          + (f"FACE WIDTH {length(width)}" if width else row["status"].upper()))
    for row in (solution.keys or {}).get("keys", []):
        if row["key"]:
            components.append(f"KEYSEAT AT {length(row['position'])}: {row['key']['designation']}, "
                              f"DEPTH {length(row['key']['seat_depth'], 4 if imperial else 2)}, "
                              f"LENGTH >= {length(row['L_required'])}")
    if len(components) == 1:
        components.append("(add [bearings], [gears] or [keys] to the case)")
    return general, sections, components, unit


def draw_design_print(solution):
    """Build the design print figure for a solution that has a shaft design."""
    case, design = solution.case, solution.design
    if design is None:
        raise ValueError("This case has no [shaft_design] section, so there is no design print")
    units = ReportUnits(case["unit_system"])
    imperial = case["unit_system"] == "Imperial"
    scale = units.scales["diameter"]
    sections = design.sections
    total = case["length"] / scale
    h = max(s["diameter"] for s in sections) / scale / 2        # layout unit: largest radius
    decimals = 3 if imperial else 2

    fig, (ax, notes_ax) = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 1.25]})

    # Profile, shaded by fit.
    for s in sections:
        x0, x1, d = s["start"] / scale, s["end"] / scale, s["diameter"] / scale
        ax.add_patch(plt.Rectangle((x0, -d / 2), x1 - x0, d, facecolor=FIT_COLORS[s["fit"]],
                                   edgecolor="black", linewidth=1.5, zorder=3))
        if s["fit"] in FIT_LABELS and (x1 - x0) > 0.06 * total:
            ax.text((x0 + x1) / 2, -0.55 * d / 2, FIT_LABELS[s["fit"]], ha="center", va="center",
                    fontsize=6.5, color="dimgray", zorder=5)
    ax.plot([-0.03 * total, 1.03 * total], [0, 0], color="black", linewidth=0.7,
            linestyle=(0, (12, 3, 2, 3)), zorder=4)

    # Keyseats at the gears, drawn on the top edge of the seat.
    for row in (solution.keys or {}).get("keys", []):
        if not row["key"]:
            continue
        seat = next(s for s in sections if s["start"] <= row["position"] <= s["end"])
        half = min(row["L_required"], seat["end"] - seat["start"]) / 2 / scale
        centre = np.clip(row["position"] / scale, seat["start"] / scale + half, seat["end"] / scale - half)
        top = seat["diameter"] / scale / 2
        ax.add_patch(plt.Rectangle((centre - half, top - row["key"]["seat_depth"] / scale), 2 * half,
                                   row["key"]["seat_depth"] / scale, facecolor="white", edgecolor="black",
                                   hatch="////", linewidth=1.0, zorder=6))
    # Component centerlines.
    for position, label in ([(s["position"], "BRG") for s in case["supports"]]
                            + [(g["position"], "GEAR") for g in case["loads"] if "gear" in g["type"]]):
        x = position / scale
        ax.plot([x, x], [-1.25 * h, 1.25 * h], color="gray", linewidth=0.7, linestyle=(0, (8, 3, 2, 3)), zorder=2)
        ax.text(x, -1.3 * h, f"{label}\n{_fixed(x, decimals)}", ha="center", va="top", fontsize=7, color="dimgray")

    # Diameter callouts above, staggered over three rows with leaders.
    rows = [1.75 * h, 2.35 * h, 2.95 * h]
    for i, s in enumerate(sections):
        x_mid = (s["start"] + s["end"]) / 2 / scale
        # A narrow section at either end has its callout pushed outward, clear of its neighbour's.
        narrow = (s["end"] - s["start"]) / scale < 0.05 * total
        shift = (-0.04 * total if i == 0 else 0.04 * total if i == len(sections) - 1 else 0) if narrow else 0
        ax.annotate(diameter_callout(s, scale, imperial), xy=(x_mid, s["diameter"] / scale / 2),
                    xytext=(x_mid + shift, rows[i % 3]), va="bottom", fontsize=8,
                    ha="right" if shift < 0 else "left" if shift > 0 else "center",
                    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=0.7), zorder=7)

    # Section lengths below as a chain of dimensions, then the overall length.
    chain_y, overall_y = -2.1 * h, -2.75 * h
    for s in sections:
        x0, x1 = s["start"] / scale, s["end"] / scale
        ax.annotate("", xy=(x0, chain_y), xytext=(x1, chain_y),
                    arrowprops=dict(arrowstyle="<|-|>", color="black", linewidth=0.7))
        ax.text((x0 + x1) / 2, chain_y + 0.06 * h, _fixed(x1 - x0, decimals), ha="center", va="bottom",
                fontsize=7.5, rotation=90 if (x1 - x0) < 0.05 * total else 0)
    for x in [s["start"] / scale for s in sections] + [total]:
        ax.plot([x, x], [overall_y - 0.1 * h, -h * 0.02 - min(
            (s["diameter"] / scale / 2 for s in sections
             if np.isclose(s["start"] / scale, x) or np.isclose(s["end"] / scale, x)), default=h)],
                color="black", linewidth=0.4, zorder=1)
    ax.annotate("", xy=(0, overall_y), xytext=(total, overall_y),
                arrowprops=dict(arrowstyle="<|-|>", color="black", linewidth=0.7))
    ax.text(total / 2, overall_y + 0.06 * h, _fixed(total, decimals), ha="center", va="bottom", fontsize=8)

    ax.set_xlim(-0.12 * total, 1.12 * total)
    ax.set_ylim(-3.2 * h, 3.9 * h)
    to_scale = total / (2 * h) <= 7
    ax.set_aspect("equal" if to_scale else "auto")
    ax.axis("off")
    ax.set_title(f"SHAFT DESIGN PRINT - {Path(case['case_path']).stem}   "
                 f"({'to scale' if to_scale else 'lengths to scale, diameters exaggerated'})",
                 fontsize=12, loc="left")

    general, section_notes, components, _ = print_notes(solution)
    notes_ax.axis("off")
    notes_ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=notes_ax.transAxes, fill=False,
                                     edgecolor="black", linewidth=1.2))
    for x, lines in ((0.01, general), (0.33, section_notes), (0.68, components)):
        notes_ax.text(x, 0.94, "\n".join(lines), transform=notes_ax.transAxes, ha="left", va="top",
                      fontsize=7.5, family="monospace", linespacing=1.35)
    for x in (0.32, 0.67):
        notes_ax.plot([x, x], [0, 1], transform=notes_ax.transAxes, color="black", linewidth=0.8)
    for warning in design.warnings:
        fig.text(0.5, 0.005, f"WARNING: {warning}", ha="center", va="bottom", fontsize=8, color="red")
    fig.tight_layout()
    return fig


def plot_design_print(solution):
    draw_design_print(solution)
    plt.show()


def save_design_print(solution, path):
    """Write the design print to a file; the format follows the extension (pdf, png, svg)."""
    fig = draw_design_print(solution)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return Path(path)
