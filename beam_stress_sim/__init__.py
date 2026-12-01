"""Beam / shaft stress analysis: statics, deflection, stress, fatigue and bearing selection."""

from .units import (
    POWER_UNITS,
    INCH_TO_M,
    LBM_TO_KG,
    LBF_TO_N,
    INPUT_UNITS,
    format_number,
    ReportUnits,
)
from .case import (
    CASES_DIR,
    DEFAULT_CASE,
    FATIGUE_KEYS,
    BEARING_KEYS,
    load_fatigue_settings,
    load_bearing_settings,
    load_key_settings,
    load_shaft_design_settings,
    load_gear_settings,
    parse_tolerance,
    load_case,
)
from .geometry import (
    prepare_geometry,
    section_indices,
    section_at,
    section_arrays,
    is_stress_raiser,
    stress_raiser_positions,
    build_stations,
)
from .loads import MESH_DIRECTIONS, resolve_gear_loads
from .reactions import build_load_list, solve_reactions, validate_global_equilibrium
from .internal_loads import S, compute_internal_loads
from .deflection import cumulative_trapezoid, compute_deflection
from .stress import (
    compute_stress,
    msst_factor_of_safety,
    principal_stresses,
    critical_section_heatmap,
    required_diameter_msst,
    static_envelopes,
)
from .fatigue import (
    FATIGUE_CRITERIA,
    SURFACE_FINISH,
    KT_BENDING,
    KT_TORSION,
    DEFAULT_FILLET_RATIO,
    KT_FIT_RD_RANGE,
    shoulder_kt,
    notch_sensitivity,
    stress_raisers,
    marin_factors,
    fatigue_stress_state,
    fatigue_fos,
    required_diameter_fatigue,
    compute_fatigue,
    criterion_envelope,
)
from .bearings import BEARING_EXPONENTS, BEARING_DEFAULTS, required_c10, compute_bearings
from .keys import compute_keys, required_key_length, standard_key
from .report import (
    print_table,
    print_load_table,
    debug_reactions,
    print_report,
    print_recommendations,
    print_fatigue_report,
    print_bearing_report,
    print_key_report,
    print_design_report,
    print_gear_report,
)
from .plots.style import OFF_SCALE_LIMIT, CRITERION_COLORS
from .plots.preview import plot_beam_preview, edge_align, draw_gear_symbol
from .plots.diagrams import plot_diagrams
from .plots.section import (
    plot_mohrs_circle,
    plot_static_envelope,
    annotate_section_extremes,
    plot_section_heatmap,
)
from .plots.fatigue import plot_fatigue_fos, plot_fatigue_diagram
from .sizes import iso_limits, round_up_size, size_list, size_text
from .shaft_design import (
    ShaftDesign,
    classify_sections,
    design_shaft,
    enforce_shoulders,
    section_required_diameters,
    tolerance_limits,
)
from .gears import (
    compute_gears,
    dynamic_factor,
    elastic_coefficient,
    estimate_bending_geometry_factor,
    lewis_form_factor,
    load_distribution_factor,
    mesh_geometry,
    rate_gear,
    reliability_factor,
    required_face_width,
    size_factor,
    steel_strengths,
    stress_cycle_factors,
)
from .plots.print import draw_design_print, plot_design_print, save_design_print
from .solver import FIGURE_NAMES, Solution, analyze_case, figure_names, plot_case, run_case, save_figures, solve_case
