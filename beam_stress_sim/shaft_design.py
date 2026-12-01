"""
The as-designed shaft: turn the [[geometry]] layout into diameters that meet
the target factor of safety, in standard sizes, with a tolerance per section.

The case's [[geometry]] gives the layout (where each section starts and ends
and which way each shoulder steps). Its diameters are only a starting guess:

  1. classify each section as a bearing seat, a gear seat or free
  2. analyze the shaft and read the required diameter in each section
     (static MSST, plus fatigue and first-cycle yield when [fatigue] is on)
  3. round each section up to a standard size for its fit, and keep every
     shoulder of the layout stepping the same way
  4. analyze again, because new diameters change the stress concentration
     and size factors; repeat until no section has to grow
"""

from dataclasses import dataclass, field

import numpy as np

from .geometry import section_indices
from .loads import GEAR_TYPES
from .sizes import is_iso_class, iso_limits, round_up_size, size_text
from .stress import required_diameter_msst

FITS = ("bearing", "gear", "free")
BEARING_SUPPORTS = ("bearing", "thrust bearing")
MAX_ITERATIONS = 20
DESIGN_DEFAULTS = {
    "bearing_tolerance": "k6",     # rotating inner ring, normal load
    "gear_tolerance": "k6",        # keyed hub with an H7 bore: transition fit
    "min_shoulder_ratio": 1.2,     # D/d of a shoulder that locates a bearing or gear
    "max_shoulder_ratio": 1.5,     # D/d limit, so lightly loaded sections are not left tiny
}


@dataclass
class ShaftDesign:
    """Result of design_shaft. Lengths are SI."""
    standard: str                  # "inch" or "metric"
    sections: list                 # one dict per [[geometry]] section, see design_shaft
    initial: object                # Solution for the diameters written in the case file
    iterations: int
    converged: bool
    warnings: list = field(default_factory=list)


def classify_sections(case):
    """
    Fit of each [[geometry]] section: "bearing", "gear" or "free".

    A section's `fit` key wins. Otherwise a section holding a bearing support is
    a bearing seat and one holding a gear is a gear seat.
    """
    geometry = case["geometry"]
    found = [set() for _ in geometry]
    for support in case["supports"]:
        if support["type"] in BEARING_SUPPORTS:
            found[section_indices([support["position"]], geometry)[0]].add("bearing")
    for load in case["loads"]:
        if load["type"] in GEAR_TYPES:
            found[section_indices([load["position"]], geometry)[0]].add("gear")
    fits = []
    for seg, here in zip(geometry, found):
        if "fit" in seg:
            fits.append(seg["fit"])
        elif len(here) > 1:
            raise ValueError(f"The [[geometry]] section starting at x={seg['start']} holds both a bearing and "
                             "a gear; split it into two sections or set its fit")
        else:
            fits.append(next(iter(here), "free"))
    return fits


def section_required_diameters(solution):
    """Largest required diameter (m) among the stations of each section."""
    case = solution.case
    bending = np.hypot(solution.results["M_y"], solution.results["M_z"])
    required = required_diameter_msst(bending, solution.results["T"], case["yield_strength"],
                                      case["target_factor_of_safety"])
    if solution.fatigue is not None:
        required = np.maximum(required, solution.fatigue["d_required"])
    index = section_indices(solution.x, case["geometry"])
    return [float(np.max(required[index == i], initial=0.0)) for i in range(len(case["geometry"]))]


def enforce_shoulders(diameters, layout, fits, standard, settings):
    """
    Grow diameters until every shoulder of the layout still steps the same way.

    `layout` is the case's own diameters. Where they step up from one section
    to the next, the sized diameters must too: by at least min_shoulder_ratio
    when the smaller section is a bearing or gear seat (the shoulder locates
    it), otherwise by one standard size. The smaller side is also kept above
    larger / max_shoulder_ratio. Sections the layout draws equal stay equal.
    """
    d = list(diameters)
    low, high = settings["min_shoulder_ratio"], settings["max_shoulder_ratio"]
    for _ in range(100):
        before = list(d)
        for i in range(len(d) - 1):
            if np.isclose(layout[i], layout[i + 1]):
                d[i] = d[i + 1] = max(d[i], d[i + 1])
                continue
            small, big = (i, i + 1) if layout[i] < layout[i + 1] else (i + 1, i)
            if fits[small] != "free":
                d[big] = max(d[big], round_up_size(low * d[small], fits[big], standard))
            elif d[big] <= d[small] * (1 + 1e-9):
                d[big] = round_up_size(d[small] * (1 + 1e-6), fits[big], standard)
            d[small] = max(d[small], round_up_size(d[big] / high, fits[small], standard))
        if np.allclose(d, before, rtol=1e-12, atol=0):
            break
    return d


def tolerance_limits(diameter, tolerance, general_tolerance):
    """
    (label, upper, lower): the tolerance as drawing text and its deviations in m.

    `tolerance` is an ISO class ("k6"), an explicit (upper, lower) pair in m,
    or None for the general tolerance.
    """
    if tolerance is None:
        return "general", general_tolerance, -general_tolerance
    if isinstance(tolerance, str):
        upper, lower = iso_limits(diameter, tolerance)
        return tolerance, upper, lower
    upper, lower = tolerance
    return "limits", upper, lower


def with_diameters(case, diameters):
    """A copy of the case with new section diameters (loads and geometry are copied)."""
    work = dict(case)
    work["geometry"] = [dict(seg, diameter=d) for seg, d in zip(case["geometry"], diameters)]
    work["loads"] = [dict(load) for load in case["loads"]]
    return work


def design_shaft(case, analyze):
    """
    Size the shaft. `analyze` runs the solver stages on a case and returns a Solution.

    Returns (ShaftDesign, Solution of the as-designed shaft).
    """
    settings = case["shaft_design"]
    standard = settings["standard"]
    layout = [seg["diameter"] for seg in case["geometry"]]
    fits = classify_sections(case)
    initial = analyze(case)

    solution, diameters, required, converged = initial, None, None, False
    for iteration in range(1, MAX_ITERATIONS + 1):
        required = section_required_diameters(solution)
        sized = [round_up_size(r, fit, standard) for r, fit in zip(required, fits)]
        if diameters is not None:
            # Never shrink between passes, so the loop cannot oscillate.
            sized = [max(a, b) for a, b in zip(sized, diameters)]
        sized = enforce_shoulders(sized, layout, fits, standard, settings)
        if diameters is not None and np.allclose(sized, diameters, rtol=1e-12, atol=0):
            converged = True
            break
        diameters = sized
        solution = analyze(with_diameters(case, diameters))

    governing = solution.fos_msst
    if solution.fatigue is not None:
        governing = np.minimum(governing, np.minimum(solution.fatigue["fos_fatigue"],
                                                     solution.fatigue["fos_yield"]))
    index = section_indices(solution.x, solution.case["geometry"])
    warnings = []
    if not converged:
        warnings.append(f"sizing did not settle in {MAX_ITERATIONS} passes; check the factors of safety below")
    sections = []
    for i, (seg, fit) in enumerate(zip(solution.case["geometry"], fits)):
        tolerance = seg.get("tolerance", {"bearing": settings["bearing_tolerance"],
                                          "gear": settings["gear_tolerance"]}.get(fit))
        label, upper, lower = tolerance_limits(seg["diameter"], tolerance, settings["general_tolerance"])
        sections.append({
            "start": seg["start"], "end": seg["end"], "fit": fit,
            "layout_diameter": layout[i], "required_diameter": required[i],
            "diameter": seg["diameter"], "size_text": size_text(seg["diameter"], standard),
            "tolerance": label, "upper": upper, "lower": lower,
            "fos": float(np.min(governing[index == i], initial=np.inf)),
        })
        if i and "fillet_radius" in seg:
            step = abs(seg["diameter"] - solution.case["geometry"][i - 1]["diameter"]) / 2
            if 0 < step < seg["fillet_radius"]:
                warnings.append(f"the fillet_radius on section {i + 1} is larger than its shoulder height; "
                                "reduce it")
    return ShaftDesign(standard, sections, initial, iteration, converged, warnings), solution


__all__ = ["FITS", "BEARING_SUPPORTS", "DESIGN_DEFAULTS", "ShaftDesign", "classify_sections",
           "section_required_diameters", "enforce_shoulders", "tolerance_limits", "with_diameters",
           "design_shaft", "is_iso_class"]
