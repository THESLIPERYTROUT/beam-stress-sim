"""
The solver pipeline: one function call per stage, in order.

    analyze_case - run every stage on the geometry exactly as given
    solve_case   - analyze_case, or, when the case has [shaft_design], size the
                   shaft first and return the analysis of the as-designed shaft
    plot_case    - show every figure for a Solution
    run_case     - solve, print the report, then optionally plot
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bearings import compute_bearings
from .deflection import compute_deflection
from .fatigue import compute_fatigue
from .gears import compute_gears
from .geometry import build_stations, prepare_geometry
from .internal_loads import compute_internal_loads
from .keys import compute_keys
from .plots.diagrams import plot_diagrams
from .plots.fatigue import plot_fatigue_diagram, plot_fatigue_fos
from .plots.preview import plot_beam_preview
from .plots.print import plot_design_print
from .plots.section import plot_mohrs_circle, plot_section_heatmap, plot_static_envelope
from .reactions import build_load_list, validate_global_equilibrium
from .report import print_report
from .shaft_design import ShaftDesign, design_shaft
from .stress import compute_stress, critical_section_heatmap, msst_factor_of_safety

# Every figure plot_case can show, in order. figure_names(solution) gives the
# ones a particular solution has.
FIGURE_NAMES = ("design_print", "preview", "loads", "deflection", "mohr", "static_envelope", "section",
                "fatigue_fos", "fatigue_diagram")


@dataclass
class Solution:
    """Everything the solver computes for one shaft geometry. All values are SI."""
    case: dict
    x: np.ndarray             # station positions along the shaft
    all_loads: list           # applied loads plus support reactions
    results: dict             # V_y, V_z, M_y, M_z, T, N, theta_y, theta_z, delta_y, delta_z per station
    stresses: tuple           # (sigma, tau, sigma_vm) per station, nominal outer-fiber values
    fos_msst: np.ndarray      # static MSST/Tresca factor of safety per station
    critical_idx: int         # station with the lowest static factor of safety
    section_grid: tuple       # (Y, Z) grid over the critical cross section
    section_stresses: list    # [sigma, tau, sigma_vm] on that grid
    fatigue: dict | None      # compute_fatigue output, when the case has [fatigue]
    bearings: dict | None     # compute_bearings output, when the case has [bearings]
    keys: dict | None = None  # compute_keys output, when the case has [keys]
    gears: dict | None = None             # compute_gears output, when the case has [gears]
    design: ShaftDesign | None = None     # how the diameters were sized, when the case has [shaft_design]

    @property
    def critical_x(self):
        return self.x[self.critical_idx]


def analyze_case(case):
    """Run every solver stage on a loaded case, using its geometry as given."""
    geometry = case["geometry"]
    prepare_geometry(geometry)
    x_arr = build_stations(case["length"], case["simulated_points"], geometry)

    # Stages 1-2: applied loads and support reactions
    all_loads = build_load_list(case["loads"], case["supports"])
    validate_global_equilibrium(all_loads)

    # Stage 3: internal loads
    results = compute_internal_loads(x_arr, all_loads)

    # Stage 4: slope and deflection
    deflection = compute_deflection(
        x_arr, results, geometry, case["material_properties"], case["supports"]
    )
    results.update(zip(("theta_y", "theta_z", "delta_y", "delta_z"), deflection))

    # Stage 5: stress and the static critical section
    stresses = compute_stress(x_arr, results, geometry)
    sigma, tau, _ = stresses
    fos_msst = msst_factor_of_safety(sigma, tau, case["yield_strength"])
    critical_idx = np.argmin(fos_msst)
    Y, Z, *section_stresses = critical_section_heatmap(critical_idx, x_arr, results, geometry)

    # Stage 6: fatigue (optional)
    fatigue = None
    if case.get("fatigue") is not None:
        fatigue = compute_fatigue(x_arr, results, geometry, case)

    # Stage 7: bearing selection (optional)
    bearings = None
    if case.get("bearings") is not None:
        bearings = compute_bearings(case, all_loads)

    # Stage 8: keys for the gears (optional)
    keys = None
    if case.get("keys") is not None:
        keys = compute_keys(case, all_loads)

    # Stage 9: gear rating and face width (optional)
    gears = None
    if case.get("gears") is not None:
        gears = compute_gears(case, all_loads)

    return Solution(case, x_arr, all_loads, results, stresses, fos_msst, critical_idx,
                    (Y, Z), section_stresses, fatigue, bearings, keys, gears)


def solve_case(case):
    """
    Solve a loaded case.

    With a [shaft_design] section the [[geometry]] diameters are a starting
    layout: the shaft is sized to standard diameters first, and the returned
    Solution is the analysis of that as-designed shaft (its .case holds the new
    geometry and its .design records how it was sized). Without one, the
    geometry is analyzed as given.
    """
    if case.get("shaft_design") is None:
        return analyze_case(case)
    design, solution = design_shaft(case, analyze_case)
    solution.design = design
    return solution


def figure_names(solution):
    """Names of the figures plot_case shows for this solution, in order."""
    return tuple(name for name in FIGURE_NAMES
                 if not (name == "design_print" and solution.design is None)
                 and not (name.startswith("fatigue") and solution.fatigue is None))


def plot_case(solution):
    """Show every figure, in figure_names(solution) order."""
    s = solution
    case, unit_system = s.case, s.case["unit_system"]
    if s.design is not None:
        plot_design_print(s)
    plot_beam_preview(case)
    plot_diagrams(s.x, s.results, s.critical_x, unit_system)
    plot_mohrs_circle(s.critical_idx, s.x, s.results, case["geometry"], unit_system)
    plot_static_envelope(s.critical_idx, s.x, s.stresses, case)
    plot_section_heatmap(*s.section_grid, s.section_stresses, s.critical_x, unit_system)
    if s.fatigue is not None:
        plot_fatigue_fos(s.x, s.fos_msst, s.fatigue, case)
        plot_fatigue_diagram(s.x, s.fatigue, case)


def save_figures(solution, directory, dpi=200):
    """Write every figure of plot_case as <directory>/<name>.png and return the paths."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names, saved = list(figure_names(solution)), []

    def save_open_figures(*args, **kwargs):
        for number in plt.get_fignums():
            fig = plt.figure(number)
            name = names[len(saved)] if len(saved) < len(names) else f"figure_{len(saved) + 1}"
            saved.append(directory / f"{name}.png")
            fig.savefig(saved[-1], dpi=dpi)
            plt.close(fig)

    show, plt.show = plt.show, save_open_figures
    try:
        plot_case(solution)
    finally:
        plt.show = show
    return saved


def run_case(case, show_plots=True):
    """Solve in SI, print the complete report, then optionally display plots."""
    solution = solve_case(case)
    print_report(solution)
    if show_plots:
        plot_case(solution)
    return solution
