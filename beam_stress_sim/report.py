"""Terminal report: every result in the case's unit system."""

import numpy as np

from .units import ReportUnits, format_number
from .geometry import section_at, section_indices
from .reactions import validate_global_equilibrium
from .stress import principal_stresses, required_diameter_msst
from .fatigue import DEFAULT_FILLET_RATIO, FATIGUE_CRITERIA


def print_table(title, headers, rows, left_columns=(0,)):
    """Print aligned ASCII tables that also work in redirected output."""
    rows = [tuple(str(cell) for cell in row) for row in rows]
    widths = [max([len(header), *(len(row[i]) for row in rows)])
              for i, header in enumerate(headers)]

    def line(cells):
        return "  " + "  ".join(
            cell.ljust(width) if i in left_columns else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    print(f"\n{title}")
    print(line(headers))
    print(line(["-" * width for width in widths]))
    for row in rows:
        print(line(row))


def print_load_table(title, loads, units):
    headers = ("Type", f"x [{units.labels['length']}]", *(
        f"{axis} [{units.labels[quantity]}]"
        for quantity, axes in (("force", ("Fx", "Fy", "Fz")),
                               ("moment", ("Mx", "My", "Mz")))
        for axis in axes
    ))
    rows = [
        (load["type"], units.number(load["position"], "length"),
         *(units.number(value, quantity)
           for quantity in ("force", "moment") for value in load[quantity]))
        for load in loads
    ]
    print_table(title, headers, rows)


def debug_reactions(all_loads, loads, unit_system="SI"):
    units = ReportUnits(unit_system)
    print_load_table("APPLIED LOADS", loads, units)
    print_load_table("REACTION COMPONENTS", [l for l in all_loads if l["type"] == "reaction"], units)
    residuals = validate_global_equilibrium(all_loads)
    print_table("EQUILIBRIUM RESIDUALS (expected near zero)", ("Quantity", "Value", "Unit"), [
        units.row(name, value, "force" if name.startswith("sum_f") else "moment")
        for name, value in residuals.items()
    ])


def print_report(solution):
    """Print all results of a solved case together, in the case's selected unit system."""
    case, x_arr, all_loads, results = solution.case, solution.x, solution.all_loads, solution.results
    stresses, fos_msst, critical_idx = solution.stresses, solution.fos_msst, solution.critical_idx
    section_stresses, fatigue, bearings = solution.section_stresses, solution.fatigue, solution.bearings
    units = ReportUnits(case["unit_system"])
    row = units.row
    headers = ("Quantity", "Value", "Unit")
    geometry = case["geometry"]
    sigma, tau, sigma_vm = stresses
    sigma_cs, tau_cs, _ = section_stresses
    idx = critical_idx
    critical_x = x_arr[idx]
    target = case["target_factor_of_safety"]
    bending = np.hypot(results["M_y"], results["M_z"])

    print("\n" + "=" * 78)
    print("BEAM STRESS ANALYSIS")
    print("=" * 78)
    print(f"  Case   : {case['case_path']}")
    print(f"  Units  : {case['unit_system']} (terminal report)")
    print(f"  Plots  : {case['unit_system']}, as labeled")
    print("  Status : Global equilibrium verified")
    if solution.design is not None:
        print("  Shaft  : as designed - diameters sized by the solver from the [[geometry]] layout")
        print_design_report(case, solution.design, units)
    print_table("CASE SUMMARY", headers, [
        row("Beam length", case["length"], "length"),
        row("Mesh spacing setting", case["mesh_density_factor"], "length"),
        ("Mesh points", f"{len(x_arr):,}", "-"),
        row("Young's modulus", case["material_properties"]["young_modulus"], "stress"),
        row("Yield strength", case["yield_strength"], "stress"),
        row("Target factor of safety", target, "ratio"),
    ])
    gears = [load for load in case["loads"] if load["type"] == "driving gear"]
    if gears:
        print_table("DRIVING GEARS", (
            f"x [{units.labels['length']}]", f"Power [{units.labels['power']}]", "Speed [RPM]"
        ), [(units.number(g["position"], "length"), units.number(g["power"], "power"),
             format_number(g["speed"])) for g in gears], left_columns=())

    print_load_table("APPLIED LOADS", case["loads"], units)
    # Reactions are stored by degree of freedom; combine into one row per support.
    reactions = {}
    for load in all_loads:
        if load["type"] != "reaction":
            continue
        reaction = reactions.setdefault(load["position"], {
            "type": "reaction", "position": load["position"],
            "force": np.zeros(3), "moment": np.zeros(3),
        })
        reaction["force"] += load["force"]
        reaction["moment"] += load["moment"]
    print_load_table("SUPPORT REACTIONS", list(reactions.values()), units)

    peaks = []
    for name, values in (("Bending M_y", results["M_y"]), ("Bending M_z", results["M_z"]),
                         ("Resultant bending", bending), ("Torque T", results["T"])):
        peak = np.argmax(np.abs(values))
        peaks.append((*row(name, values[peak], "moment"), units.number(x_arr[peak], "length")))
    print_table("PEAK INTERNAL MOMENTS (signed values at maximum magnitude)",
                (*headers, f"x [{units.labels['length']}]"), peaks)

    print_table("CRITICAL SECTION (minimum MSST/Tresca factor of safety)", headers, [
        row("Position x", critical_x, "length"),
        row("Current diameter", section_at(critical_x, geometry)["diameter"], "diameter"),
        row("Von Mises stress", sigma_vm[idx], "stress"),
        row("Normal stress sigma_x", sigma[idx], "stress"),
        row("Torsional shear tau_xy", tau[idx], "stress"),
        row("Factor of safety", fos_msst[idx], "ratio"),
        row("Bending M_y", results["M_y"][idx], "moment"),
        row("Bending M_z", results["M_z"][idx], "moment"),
        row("Resultant bending", bending[idx], "moment"),
        row("Torque T", results["T"][idx], "moment"),
        row("Deflection y", results["delta_y"][idx], "deflection"),
        row("Deflection z", results["delta_z"][idx], "deflection"),
        row("Slope about y", results["theta_y"][idx], "slope"),
        row("Slope about z", results["theta_z"][idx], "slope"),
    ])
    principal = principal_stresses(sigma[idx], tau[idx])
    print_table("PRINCIPAL STRESSES (critical section, plane stress)", headers, [
        row("Mohr circle center", principal["center"], "stress"),
        row("Mohr circle radius / max shear", principal["radius"], "stress"),
        row("Principal stress sigma_1", principal["sigma_1"], "stress"),
        row("Principal stress sigma_2", principal["sigma_2"], "stress"),
        row("Principal angle (2D)", principal["theta_p"], "angle"),
    ])
    tau_torsion_max = np.nanmax(np.abs(tau_cs))
    tau_msst_max = np.nanmax(np.hypot(sigma_cs / 2, tau_cs))
    section_fos = case["yield_strength"] / (2 * tau_msst_max) if tau_msst_max > 0 else np.inf
    print_table("CROSS-SECTION GRID CHECK (critical section)", headers, [
        row("Maximum torsional shear", tau_torsion_max, "stress"),
        row("Maximum MSST/Tresca shear", tau_msst_max, "stress"),
        row("Estimated factor of safety", section_fos, "ratio"),
    ])

    d_required = required_diameter_msst(bending, results["T"], case["yield_strength"], target)
    required_idx = np.argmax(d_required)
    required_x = x_arr[required_idx]
    print_table("DIAMETER SIZING (MSST/Tresca)", headers, [
        row("Target factor of safety", target, "ratio"),
        row("Governing position x", required_x, "length"),
        row("Required diameter", d_required[required_idx], "diameter"),
        row("Current diameter", section_at(required_x, geometry)["diameter"], "diameter"),
        row("Current factor of safety", fos_msst[required_idx], "ratio"),
        row("Torque at sizing section", results["T"][required_idx], "moment"),
    ])
    print_recommendations("DIAMETER RECOMMENDATIONS (sampled ranges below target FOS)",
                          x_arr, geometry, fos_msst, d_required, target, units)
    if fatigue is not None:
        print_fatigue_report(case, x_arr, fatigue, units)
    if bearings is not None:
        print_bearing_report(case, bearings, units)
    if solution.keys is not None:
        print_key_report(case, solution.keys, units)
    if solution.gears is not None:
        print_gear_report(case, solution.gears, units)
    print("=" * 78 + "\n")


def print_recommendations(title, x_arr, geometry, fos, d_required, target, units):
    """Per-segment diameter changes where the sampled FOS is below the target."""
    sec_idx = section_indices(x_arr, geometry)
    recommendations = []
    for i, seg in enumerate(geometry):
        below_target = (sec_idx == i) & (fos < target)
        if not np.any(below_target):
            continue
        indices = np.flatnonzero(below_target)
        worst = indices[np.argmin(fos[indices])]
        recommended = np.max(d_required[indices])
        recommendations.append((
            units.number(x_arr[indices[0]], "length"), units.number(x_arr[indices[-1]], "length"),
            units.number(seg["diameter"], "diameter"), units.number(recommended, "diameter"),
            units.number(recommended - seg["diameter"], "diameter"),
            format_number(fos[worst]), units.number(x_arr[worst], "length"),
        ))
    if recommendations:
        length_unit, diameter_unit = units.labels["length"], units.labels["diameter"]
        print_table(title, (
            f"From [{length_unit}]", f"To [{length_unit}]", f"Current [{diameter_unit}]",
            f"Required [{diameter_unit}]", f"Change [{diameter_unit}]", "Min FOS", f"At x [{length_unit}]"
        ), recommendations, left_columns=())
    else:
        print(f"\n  All sections meet the target factor of safety ({format_number(target)}).")


def print_fatigue_report(case, x_arr, fatigue, units):
    """Fatigue block of the report (infinite life, rotating shaft)."""
    settings = case["fatigue"]
    row = units.row
    headers = ("Quantity", "Value", "Unit")
    target = case["target_factor_of_safety"]
    idx = fatigue["critical_idx"]
    y_idx = fatigue["yield_critical_idx"]
    temperature = settings["temperature"]
    temperature_unit = "F" if case["unit_system"] == "Imperial" else "C"

    print("\n" + "-" * 78)
    print(f"FATIGUE ANALYSIS - {FATIGUE_CRITERIA[settings['criterion']]}, infinite life, rotating shaft")
    print("  Bending is fully reversed; torque and axial load are steady"
          + (f" (alternating torque = {format_number(settings['torque_alternating_fraction'])} x steady)."
             if settings["torque_alternating_fraction"] else "."))
    print("-" * 78)
    print_table("ENDURANCE LIMIT (at fatigue critical section)", headers, [
        row("Ultimate strength Sut", case["ultimate_strength"], "stress"),
        row("Unmodified endurance limit Se'", fatigue["Se_prime"], "stress"),
        (f"Surface factor ka ({settings['surface_finish']})", format_number(fatigue["ka"]), "-"),
        row("Size factor kb", fatigue["kb"][idx], "ratio"),
        row("Load factor kc", fatigue["kc"], "ratio"),
        ("Temperature factor kd", format_number(fatigue["kd"]),
         "-" if temperature is None else f"- (at {format_number(temperature)} {temperature_unit})"),
        (f"Reliability factor ke ({format_number(settings['reliability'])})", format_number(fatigue["ke"]), "-"),
        row("Endurance limit Se", fatigue["Se"][idx], "stress"),
    ])

    if fatigue["raisers"]:
        diameter_unit = units.labels["diameter"]
        print_table("STRESS RAISERS (Kf, Kfs applied at these stations)", (
            f"x [{units.labels['length']}]", f"d [{diameter_unit}]", f"D [{diameter_unit}]",
            f"r [{diameter_unit}]", "Kt", "Kts", "q", "qs", "Kf", "Kfs", "Note",
        ), [(
            units.number(r["position"], "length"), units.number(r["d"], "diameter"),
            units.number(r["D"], "diameter"), units.number(r["r"], "diameter"),
            format_number(r["Kt"]), format_number(r["Kts"]), format_number(r["q"]),
            format_number(r["qs"]), format_number(r["Kf"]), format_number(r["Kfs"]),
            "kf/kfs override" if r["override"]
            else f"assumed sharp, r = {DEFAULT_FILLET_RATIO:g} d" if r["r_assumed"]
            else "WARNING: r/d out of range" if r["warnings"] else "",
        ) for r in fatigue["raisers"]], left_columns=(10,))
        if any(r["r_assumed"] and not r["override"] for r in fatigue["raisers"]):
            print("  Note: set fillet_radius (or kf/kfs) on [[geometry]] segments to replace assumed sharp fillets.")
        for raiser in fatigue["raisers"]:
            for warning in raiser["warnings"]:
                print(f"  WARNING at x = {units.number(raiser['position'], 'length')} "
                      f"{units.labels['length']}: {warning}")

    print_table("FATIGUE CRITICAL SECTION (minimum fatigue factor of safety)", headers, [
        row("Fatigue position x", x_arr[idx], "length"),
        row("Fatigue section diameter", fatigue["diameter"][idx], "diameter"),
        row("Fatigue Kf (bending)", fatigue["Kf"][idx], "ratio"),
        row("Fatigue Kfs (torsion)", fatigue["Kfs"][idx], "ratio"),
        row("Alternating bending sigma_a", fatigue["sigma_a"][idx], "stress"),
        row("Mean axial sigma_m", fatigue["sigma_m"][idx], "stress"),
        row("Alternating torsion tau_a", fatigue["tau_a"][idx], "stress"),
        row("Mean torsion tau_m", fatigue["tau_m"][idx], "stress"),
        row("Von Mises alternating sigma_a'", fatigue["vm_a"][idx], "stress"),
        row("Von Mises mean sigma_m'", fatigue["vm_m"][idx], "stress"),
        row("Fatigue factor of safety", fatigue["fos_fatigue"][idx], "ratio"),
        row("Langer yield FOS at this section", fatigue["fos_yield"][idx], "ratio"),
        row("Minimum Langer yield FOS", fatigue["fos_yield"][y_idx], "ratio"),
        row("Minimum Langer yield FOS at x", x_arr[y_idx], "length"),
    ])

    length_unit, diameter_unit = units.labels["length"], units.labels["diameter"]
    comparison = []
    for criterion, name in FATIGUE_CRITERIA.items():
        fos = fatigue["fos_by_criterion"][criterion]
        d_req = fatigue["d_required_by_criterion"][criterion]
        worst, sizing = int(np.argmin(fos)), int(np.argmax(d_req))
        comparison.append((
            name + (" (selected)" if criterion == settings["criterion"] else ""),
            format_number(fos[idx]), format_number(fos[worst]),
            units.number(x_arr[worst], "length"),
            units.number(d_req[sizing], "diameter"), units.number(x_arr[sizing], "length"),
        ))
    print_table("FATIGUE CRITERIA COMPARISON (Langer yield included in required diameter)", (
        "Criterion", "FOS at critical x", "Min FOS", f"Min at x [{length_unit}]",
        f"Required d [{diameter_unit}]", f"Governing x [{length_unit}]",
    ), comparison)
    print("  Gerber and ASME-elliptic fit test data closely; Goodman is linear and conservative;\n"
          "  Soderberg (yield-based) is the most conservative.")

    governing = np.minimum(fatigue["fos_fatigue"], fatigue["fos_yield"])
    d_required = fatigue["d_required"]
    required_idx = int(np.argmax(d_required))
    print_table("FATIGUE DIAMETER SIZING (fatigue and Langer yield, Kf held fixed)", headers, [
        row("Fatigue target factor of safety", target, "ratio"),
        row("Fatigue governing position x", x_arr[required_idx], "length"),
        row("Fatigue required diameter", d_required[required_idx], "diameter"),
        row("Fatigue current diameter", fatigue["diameter"][required_idx], "diameter"),
    ])
    print_recommendations("FATIGUE DIAMETER RECOMMENDATIONS (sampled ranges below target FOS)",
                          x_arr, case["geometry"], governing, d_required, target, units)


def print_bearing_report(case, bearings, units):
    """Bearing selection block: minimum catalog C10 at each bearing support."""
    settings = case["bearings"]
    print("\n" + "-" * 78)
    print(f"BEARING SELECTION - {settings['type']} bearings, minimum catalog rating C10")
    print("  Radial loads are the support reactions; pick a catalog bearing with C10 at least\n"
          "  the value below, from a catalog rated at the same rating life.")
    print("-" * 78)
    print_table("BEARING DESIGN INPUTS", ("Quantity", "Value", "Unit"), [
        ("Design life", format_number(settings["design_life"]), "h"),
        ("Speed", format_number(settings["speed"]), "RPM"),
        ("Design life L_D", f"{bearings['design_revolutions']:.4g}", "rev"),
        ("Catalog rating life L_R", f"{settings['rating_life']:.4g}", "rev"),
        ("Life multiple x_D = L_D / L_R", format_number(bearings["x_D"]), "-"),
        ("Reliability per bearing", format_number(settings["reliability"]), "-"),
        (f"Combined reliability ({len(bearings['bearings'])} bearings)",
         format_number(bearings["combined_reliability"]), "-"),
        ("Application factor a_f", format_number(settings["application_factor"]), "-"),
        ("Load-life exponent a", format_number(bearings["a"]), "-"),
        ("Weibull x0", format_number(settings["weibull_x0"]), "-"),
        ("Weibull theta", format_number(settings["weibull_theta"]), "-"),
        ("Weibull b", format_number(settings["weibull_b"]), "-"),
        ("C10 / design load", format_number(bearings["life_factor"]), "-"),
    ])
    if not bearings["bearings"]:
        print('\n  No supports of type "bearing" in this case.')
        return
    force_unit = units.labels["force"]
    thrust = any(b.get("axial_load", 0) > 0 for b in bearings["bearings"])
    print_table("MINIMUM BEARING RATING", (
        f"x [{units.labels['length']}]", f"Radial load [{force_unit}]",
        *((f"Axial load [{force_unit}]",) if thrust else ()),
        f"Design load a_f*F [{force_unit}]", f"Min C10 [{force_unit}]",
    ), [(units.number(b["position"], "length"), units.number(b["radial_load"], "force"),
         *((units.number(b["axial_load"], "force"),) if thrust else ()),
         units.number(b["design_load"], "force"), units.number(b["C10"], "force"))
        for b in bearings["bearings"]], left_columns=())
    if thrust:
        print("  C10 is sized on radial load only. For the bearing carrying axial load, work out the\n"
              "  equivalent load Fe = X V Fr + Y Fa from the catalog and scale its C10 by Fe / Fr.")


def print_key_report(case, keys, units):
    """Key sizing block: standard key and required key length at each gear."""
    settings = case["keys"]
    ratio = format_number(settings["max_length_ratio"])
    print("\n" + "-" * 78)
    print(f"KEY SIZING - {settings['type']} keys, {settings['standard']} standard sizes")
    print("  Key size follows the shaft diameter; length is the larger of the shear and\n"
          "  crushing requirements for the gear torque.")
    print("-" * 78)
    print_table("KEY DESIGN INPUTS", ("Quantity", "Value", "Unit"), [
        units.row("Key yield strength", settings["yield_strength"], "stress"),
        units.row("Shaft yield strength", case["yield_strength"], "stress"),
        units.row("Key factor of safety", settings["factor_of_safety"], "ratio"),
        ("Maximum key length", ratio, "x shaft d"),
    ])
    if not keys["keys"]:
        print("\n  No gears in this case, so there is nothing to key.")
        return
    length_unit, d_unit = units.labels["length"], units.labels["diameter"]

    def cell(row, name, quantity="diameter"):
        return units.number(row[name], quantity) if name in row else "-"

    print_table("RECOMMENDED KEYS", (
        f"x [{length_unit}]", "Gear", f"Shaft d [{d_unit}]", f"Torque [{units.labels['moment']}]",
        "Key w x h", f"Keyseat depth [{d_unit}]", f"L shear [{d_unit}]", f"L crushing [{d_unit}]",
        f"Min length [{d_unit}]", f"Max length [{d_unit}]", "Status",
    ), [(
        units.number(row["position"], "length"), row["gear"], units.number(row["diameter"], "diameter"),
        units.number(row["torque"], "moment"),
        row["key"]["designation"] if row["key"] else "-",
        units.number(row["key"]["seat_depth"], "diameter") if row["key"] else "-",
        cell(row, "L_shear"), cell(row, "L_crushing"), cell(row, "L_required"),
        units.number(row["L_max"], "diameter"), row["status"],
    ) for row in keys["keys"]], left_columns=(1, 4, 10))
    statuses = {row["status"] for row in keys["keys"]}
    if "TOO LONG" in statuses:
        print(f"  TOO LONG: the key would be longer than {ratio} d. Use a stronger key material, two keys\n"
              "  180 deg apart, a larger shaft diameter at the gear, or a spline.")
    if "no standard key" in statuses:
        print("  no standard key: the shaft diameter at that gear is outside the standard key table.")
    print("  Keep the key no longer than the gear hub. The keyseat is a stress raiser that the\n"
          "  fatigue stage does not add by itself: set kf / kfs at the gear (Shigley Table 7-1\n"
          "  suggests 2.14 / 3.0 for an end-milled keyseat) to include it.")


def print_design_report(case, design, units):
    """As-designed shaft block: one row per section with its size and tolerance."""
    imperial = case["unit_system"] == "Imperial"
    scale, d_unit, length_unit = units.scales["diameter"], units.labels["diameter"], units.labels["length"]
    decimals = 4 if imperial else 3

    def deviation(value):
        return f"{value / scale:+.{decimals}f}"

    print_table(f"AS-DESIGNED SHAFT ({design.standard} standard sizes, "
                f"{design.iterations} sizing pass{'es' if design.iterations != 1 else ''})", (
        "#", f"From [{length_unit}]", f"To [{length_unit}]", "Fit", f"Layout d [{d_unit}]",
        f"Required d [{d_unit}]", f"Design d [{d_unit}]", "Tolerance", f"Upper [{d_unit}]",
        f"Lower [{d_unit}]", "Min FOS",
    ), [(
        str(number), units.number(s["start"], "length"), units.number(s["end"], "length"), s["fit"],
        units.number(s["layout_diameter"], "diameter"), units.number(s["required_diameter"], "diameter"),
        units.number(s["diameter"], "diameter"), s["tolerance"], deviation(s["upper"]), deviation(s["lower"]),
        format_number(s["fos"]) if s["fos"] < 1000 else "> 1000",
    ) for number, s in enumerate(design.sections, start=1)], left_columns=(3, 7))
    print("  Layout d is the diameter written in the case file; Required d meets the target factor of\n"
          "  safety; Design d is rounded up to a standard size and keeps the layout's shoulders.\n"
          "  Everything below analyzes the Design d shaft.")
    for warning in design.warnings:
        print(f"  WARNING: {warning}")


def print_gear_report(case, gears, units):
    """Gear block: AGMA bending and contact rating, and the recommended face width."""
    settings = case["gears"]
    imperial = case["unit_system"] == "Imperial"
    headers = ("Quantity", "Value", "Unit")
    print("\n" + "-" * 78)
    print("GEAR DESIGN - AGMA bending and contact rating (Shigley ch. 14)")
    print("  Each gear on this shaft is rated against its mate. The mate itself is not rated.")
    print("-" * 78)
    print_table("GEAR DESIGN INPUTS", headers, [
        ("Design life", format_number(settings["design_life"]), "h"),
        ("Reliability", format_number(settings["reliability"]), "-"),
        ("AGMA quality number Qv", format_number(settings["quality"]), "-"),
        ("Overload factor Ko", format_number(settings["overload_factor"]), "-"),
        ("Bending safety factor target SF", format_number(settings["bending_safety_factor"]), "-"),
        ("Contact safety factor target SH", format_number(settings["contact_safety_factor"]), "-"),
    ])
    rows = gears["gears"]
    if not rows:
        print("\n  No gears in this case.")
        return
    length_unit, d_unit = units.labels["length"], units.labels["diameter"]
    pitch_header = "Pd [teeth/in]" if imperial else "Module [mm]"

    def pitch(g):
        return format_number(g["transverse_pitch"] * 0.0254 if imperial else g["module"] * 1e3)

    print_table("GEAR MESHES", (
        f"x [{length_unit}]", "Gear", "Type", "Teeth", "Mate", pitch_header, "Helix [deg]",
        f"Wt [{units.labels['force']}]", "V [m/s]", f"St [{units.labels['stress']}]",
        f"Sc [{units.labels['stress']}]", "Kv", "KB", "KR", "YN", "ZN", "J", "I",
    ), [(
        units.number(g["position"], "length"), g["gear"], g["kind"], str(g["teeth"]), str(g["mate_teeth"]),
        pitch(g), format_number(g["helix_angle"]), units.number(g["Wt"], "force"), format_number(g["velocity"]),
        units.number(g["St"], "stress"), units.number(g["Sc"], "stress"),
        *(format_number(g[k]) if np.isfinite(g[k]) else "-" for k in ("Kv", "KB", "KR", "YN", "ZN")),
        format_number(g["J"]) + ("*" if g["J_estimated"] else ""), format_number(g["I"]),
    ) for g in rows], left_columns=(1, 2))
    if any(g["J_estimated"] for g in rows):
        print("  * J estimated from a 20 deg full-depth spur table (conservative for helical gears).\n"
              "    Read J from AGMA 908-B89 or Shigley Figs 14-6 to 14-8 and set J on the gear.")

    def value(g, key, quantity="diameter"):
        return units.number(g[key], quantity) if key in g and np.isfinite(g[key]) else "-"

    def life(g):
        if "life_hours" not in g:
            return "-"
        if g["life_below_range"]:
            return f"< {1e7 / g['cycles'] * settings['design_life']:.3g}"
        return f"{g['life_hours']:.3g}" if g["life_hours"] < 1e9 else "> 1e9"

    print_table("GEAR RATING", (
        f"x [{length_unit}]", f"Min face width [{d_unit}]", f"Face width used [{d_unit}]", "Source",
        f"3p to 5p [{d_unit}]", f"Bending [{units.labels['stress']}]", "SF",
        f"Contact [{units.labels['stress']}]", "SH", "Life at targets [h]", "Status",
    ), [(
        units.number(g["position"], "length"), value(g, "face_width_required"), value(g, "face_width"),
        "given" if g["face_width_given"] else "recommended",
        (f"{units.number(g['face_width_range'][0], 'diameter')} - "
         f"{units.number(g['face_width_range'][1], 'diameter')}") if "face_width_range" in g else "-",
        value(g, "bending_stress", "stress"), format_number(g["SF"]) if "SF" in g else "-",
        value(g, "contact_stress", "stress"), format_number(g["SH"]) if "SH" in g else "-",
        life(g), g["status"],
    ) for g in rows], left_columns=(3, 10))
    print("  Min face width meets both safety factor targets at the design life; a recommended width\n"
          "  is that value rounded up. Set face_width on a gear to rate that width instead.")
    statuses = {g["status"] for g in rows}
    if "FAILS" in statuses:
        print("  FAILS: the given face width does not reach a target safety factor at the design life.")
    if "SHAFT TOO BIG" in statuses:
        print("  SHAFT TOO BIG: the shaft diameter at that gear reaches the gear's root circle, so no rim\n"
              "  is left. The gear needs a larger pitch diameter for this shaft and torque.")
    if any(np.isfinite(g["KB"]) and g["KB"] > 1 for g in rows):
        print("  KB > 1: the rim between the tooth roots and the shaft is thin (backup ratio below 1.2).")
    if "NO WIDTH WORKS" in statuses:
        print("  NO WIDTH WORKS: no face width reaches the targets. Use a larger pitch diameter, a\n"
              "  coarser pitch, or a harder material.")
    if statuses & {"narrow (< 3p)", "wide (> 5p)"}:
        print("  Face widths outside 3 to 5 circular pitches are flagged: change the pitch (tooth count)\n"
              "  or the material to bring the width into that range.")
