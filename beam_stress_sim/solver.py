"""
The solver pipeline: one function call per stage, in order.

    solve_case   - run every stage and return the results as a Solution
    plot_case    - show every figure for a Solution
    run_case     - solve, print the report, then optionally plot
"""

from dataclasses import dataclass

import numpy as np

from .bearings import compute_bearings
from .deflection import compute_deflection
from .fatigue import compute_fatigue
from .geometry import build_stations, prepare_geometry
from .internal_loads import compute_internal_loads
from .keys import compute_keys
from .plots.diagrams import plot_diagrams
from .plots.fatigue import plot_fatigue_diagram, plot_fatigue_fos
from .plots.preview import plot_beam_preview
from .plots.section import plot_mohrs_circle, plot_section_heatmap, plot_static_envelope
from .reactions import build_load_list, validate_global_equilibrium
from .report import print_report
from .stress import compute_stress, critical_section_heatmap, msst_factor_of_safety

# Figure names, in the order plot_case shows them. Cases without [fatigue]
# stop after "section".
FIGURE_NAMES = ("preview", "loads", "deflection", "mohr", "static_envelope", "section",
                "fatigue_fos", "fatigue_diagram")


@dataclass
class Solution:
    """Everything solve_case computes. All values are SI."""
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

    @property
    def critical_x(self):
        return self.x[self.critical_idx]


def solve_case(case):
    """Run every solver stage on a loaded case."""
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

    return Solution(case, x_arr, all_loads, results, stresses, fos_msst, critical_idx,
                    (Y, Z), section_stresses, fatigue, bearings, keys)


def plot_case(solution):
    """Show every figure, in FIGURE_NAMES order."""
    s = solution
    case, unit_system = s.case, s.case["unit_system"]
    plot_beam_preview(case)
    plot_diagrams(s.x, s.results, s.critical_x, unit_system)
    plot_mohrs_circle(s.critical_idx, s.x, s.results, case["geometry"], unit_system)
    plot_static_envelope(s.critical_idx, s.x, s.stresses, case)
    plot_section_heatmap(*s.section_grid, s.section_stresses, s.critical_x, unit_system)
    if s.fatigue is not None:
        plot_fatigue_fos(s.x, s.fos_msst, s.fatigue, case)
        plot_fatigue_diagram(s.x, s.fatigue, case)


def run_case(case, show_plots=True):
    """Solve in SI, print the complete report, then optionally display plots."""
    solution = solve_case(case)
    print_report(solution)
    if show_plots:
        plot_case(solution)
    return solution
