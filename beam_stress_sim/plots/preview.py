"""Side view of the shaft with its supports and loads."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ..units import ReportUnits, format_number
from ..geometry import section_at


def plot_beam_preview(case):
    """
    Side view of the beam: shaft segments, supports and loads.

    x is to scale. The y layout is built from the largest shaft radius h, so
    the shaft stays readable; gears are schematic symbols (not to scale),
    sized relative to each other, with the mesh side marked.
    """
    units = ReportUnits(case["unit_system"])
    scale = units.scales["length"]
    length = case["length"] / scale
    # Display copies keep all solver geometry and loads in SI.
    geometry = [{key: seg[key] / scale for key in ("start", "end", "diameter")}
                for seg in case["geometry"]]
    supports = [dict(support, position=support["position"] / scale) for support in case["supports"]]
    loads = []
    for source in case["loads"]:
        load = dict(source, position=source["position"] / scale)
        if "diameter" in load:
            load["diameter"] /= scale
        for quantity in ("force", "moment"):
            load[quantity] = tuple(value / units.scales[quantity] for value in source[quantity])
        loads.append(load)

    h = max(seg["diameter"] for seg in geometry) / 2   # layout unit: largest shaft radius
    gears = [l for l in loads if l["type"] in ("driving gear", "driven gear")]
    gear_max = max((g["diameter"] for g in gears), default=0.0)
    text_box = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8)

    fig, ax = plt.subplots(figsize=(14, 6))

    # shaft segments (true relative diameters)
    for seg in geometry:
        d = seg["diameter"]
        ax.add_patch(plt.Rectangle((seg["start"], -d / 2), seg["end"] - seg["start"], d,
                                   facecolor="lightgray", edgecolor="black", linewidth=1.2, zorder=3))
    ax.axhline(0, color="black", linewidth=0.6, linestyle="-.", zorder=4)

    # diameter labels in a band below the supports, staggered when segments are
    # narrow, each with a leader line to its segment
    label_rows = (-4.6 * h, -5.4 * h)
    crowded = any(seg["end"] - seg["start"] < 0.08 * length for seg in geometry)
    for i, seg in enumerate(geometry):
        x_mid = (seg["start"] + seg["end"]) / 2
        y_label = label_rows[i % 2] if crowded else label_rows[0]
        ax.annotate(f"Ø{units.number(seg['diameter'] * scale, 'diameter')}", xy=(x_mid, -seg["diameter"] / 2),
                    xytext=(x_mid, y_label), ha="center", va="top", fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="gray", linewidth=0.5), zorder=2)
    ax.text(-0.04 * length, label_rows[0], f"shaft Ø\n[{units.labels['diameter']}]",
            ha="right", va="top", fontsize=7.5, color="dimgray")

    # supports
    tri_h = 0.8 * h
    tri_w = 0.012 * length      # half-width in x units (independent of aspect)
    for s in supports:
        x = s["position"]
        y0 = -section_at(x, geometry)["diameter"] / 2
        label = f"{s['type']}\nx = {format_number(x)} {units.labels['length']}"
        if s["type"] == "bearing":
            ax.add_patch(plt.Polygon([[x, y0], [x - tri_w, y0 - tri_h], [x + tri_w, y0 - tri_h]],
                                     closed=True, facecolor="white", edgecolor="black", linewidth=1.2, zorder=5))
            ax.text(x, y0 - tri_h - 0.2 * h, label, ha=edge_align(x, length), va="top", fontsize=8, bbox=text_box, zorder=6)
        else:
            wall_w = 0.02 * length
            ax.add_patch(plt.Rectangle((x - wall_w / 2, -2.2 * h), wall_w, 4.4 * h,
                                       facecolor="none", edgecolor="black", hatch="////", linewidth=1.2, zorder=5))
            ax.text(x, -2.3 * h, label, ha=edge_align(x, length), va="top", fontsize=8, bbox=text_box, zorder=6)

    # loads
    arrow_len = 1.5 * h
    for l in loads:
        x = l["position"]
        r_shaft = section_at(x, geometry)["diameter"] / 2
        if l["type"] in ("driving gear", "driven gear"):
            draw_gear_symbol(ax, l, h, gear_max, length, units, text_box)
        elif l["type"] == "point load":
            Fx, Fy, Fz = l["force"]
            F = np.hypot(Fy, Fz)
            # arrow points in the direction of Fy (down if Fy < 0), tail away from the shaft
            tail = 1 if Fy < 0 else -1
            if F > 0:
                ax.annotate("", xy=(x, tail * r_shaft), xytext=(x, tail * (r_shaft + arrow_len)),
                            arrowprops=dict(arrowstyle="-|>", color="red", lw=1.8), zorder=6)
            ax.text(x, tail * (r_shaft + arrow_len * 1.1), f"point load\nF = ({format_number(Fx)}, {format_number(Fy)}, {format_number(Fz)}) {units.labels['force']}",
                    ha=edge_align(x, length), va="bottom" if tail > 0 else "top", fontsize=8, color="red", bbox=text_box, zorder=7)
        elif l["type"] == "point moment":
            Mx, My, Mz = l["moment"]
            ax.plot(x, r_shaft, marker="o", markersize=9, markerfacecolor="none", markeredgecolor="purple",
                    markeredgewidth=1.8, zorder=6)
            ax.text(x, r_shaft + 0.6 * h, f"point moment\nM = ({format_number(Mx)}, {format_number(My)}, {format_number(Mz)}) {units.labels['moment']}",
                    ha=edge_align(x, length), va="bottom", fontsize=8, color="purple", bbox=text_box, zorder=7)

    # station marks along the x axis for every support and load
    stations = sorted({s["position"] for s in supports} | {l["position"] for l in loads})
    ax.set_xticks(stations)
    ax.set_xticklabels([format_number(s) for s in stations], rotation=45, fontsize=8)

    ax.set_xlim(-0.08 * length, 1.05 * length)
    ax.set_ylim(-6.4 * h, 7.0 * h)
    ax.set_xlabel(f"x ({units.labels['length']})")
    ax.set_ylabel(f"y ({units.labels['length']}, shaft only)")
    # slender beams are unreadable at true aspect, so exaggerate y for those
    if length / (2 * h) <= 6:
        ax.set_aspect("equal")
        scale_note = "shaft to scale"
    else:
        ax.set_aspect("auto")
        scale_note = "x to scale, y exaggerated"
    if gears:
        scale_note += "; gears schematic, not to scale"
    ax.set_title(f"Beam preview - {Path(case['case_path']).name}  (L = {format_number(length)} {units.labels['length']}, {scale_note})")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


def edge_align(x, length):
    """Text alignment that keeps a label near either beam end inside the axes."""
    if x > 0.9 * length:
        return "right"
    if x < 0.1 * length:
        return "left"
    return "center"


def draw_gear_symbol(ax, gear, h, gear_max, length, units, text_box):
    """
    Schematic side view of a spur gear: a blank with tooth bands top and bottom.
    Height grows with pitch diameter (relative to the largest gear) but stays
    within a few shaft radii, so it never dwarfs the shaft.
    """
    x = gear["position"]
    half = h * (1.8 + 1.4 * gear["diameter"] / gear_max)
    width = 0.022 * length
    tooth = 0.22 * half
    color = "steelblue" if gear["type"] == "driving gear" else "darkorange"
    ax.add_patch(plt.Rectangle((x - width / 2, -half), width, 2 * half, facecolor=color, alpha=0.25,
                               edgecolor=color, linewidth=1.5, zorder=1))
    for y in (half - tooth, -half):
        ax.add_patch(plt.Rectangle((x - width / 2, y), width, tooth, facecolor="white",
                                   edgecolor=color, hatch="||||", linewidth=1.0, zorder=2))
    ax.plot([x, x], [-half, half], color=color, linewidth=0.8, linestyle="-.", zorder=2)

    # Mesh side. +x right, +y up, so +z points out of the page:
    # top/bottom (+-y) get an arrow toward the mate; left (+z) is out of the
    # page (dot), right (-z) is into the page (cross).
    orientation = gear["meshing orientation"]
    mesh_note = {"top": "+y", "bottom": "-y", "left": "+z, out of page", "right": "-z, into page"}[orientation]
    if orientation in ("top", "bottom"):
        sign = 1 if orientation == "top" else -1
        ax.annotate("", xy=(x, sign * (half + 0.9 * h)), xytext=(x, sign * (half + 0.1 * h)),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5), zorder=6)
    else:
        marker_x = x + width / 2 + 0.012 * length
        ax.plot(marker_x, 0.55 * half, marker="o", markersize=11, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.5, zorder=6)
        ax.plot(marker_x, 0.55 * half, marker="." if orientation == "left" else "x",
                markersize=8 if orientation == "left" else 6, color=color, markeredgewidth=1.5, zorder=7)

    label = (f"{gear['type']}\nD = {units.number(gear['diameter'] * units.scales['length'], 'diameter')} "
             f"{units.labels['diameter']}, {gear['tooth_angle']:g}°\nmesh: {orientation} ({mesh_note})")
    if gear["type"] == "driving gear":
        label += f"\n{units.number(gear['power'], 'power')} {units.labels['power']} @ {gear['speed']:g} RPM"
    top = half + (1.0 * h if orientation == "top" else 0.15 * h)
    ax.text(x, top, label, ha=edge_align(x, length), va="bottom", fontsize=8, color=color, bbox=text_box, zorder=7)
