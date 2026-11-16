"""Shared case text and solve helpers for the tests."""

import tempfile
from pathlib import Path

import beam_stress_sim as sim


def case_text(system="Imperial", *, explicit_power_unit=None):
    # The same physical case in each system; constants are independent of the
    # production conversion table so tests also catch incorrect unit factors.
    imperial = system.casefold() == "imperial"
    length = 1.0 if imperial else 0.0254
    force = 1.0 if imperial else 4.4482216152605
    moment = 1.0 if imperial else 0.1129848290276167
    stress = 1.0 if imperial else 6894.757293168361
    density = 1.0 if imperial else 27679.904710203125
    power = 1.0 if imperial else 745.69987
    power_setting = "" if explicit_power_unit is None else f'power_unit = "{explicit_power_unit}"'
    return f'''
[units]
system = "{system}"
[beam]
length = {20 * length}
mesh_density_factor = {0.125 * length}
[material]
young_modulus = {29e6 * stress}
yield_strength = {36000 * stress}
density = {0.284 * density}
poisson_ratio = 0.29
[design]
target_factor_of_safety = 2.5
[[supports]]
position = {2 * length}
type = "fixed"
[[geometry]]
start = 0.0
end = {10 * length}
diameter = {1 * length}
[[geometry]]
start = {10 * length}
end = {20 * length}
diameter = {2 * length}
[[loads]]
type = "point load"
position = {20 * length}
force = [{10 * force}, {-20 * force}, {30 * force}]
[[loads]]
type = "point moment"
position = {15 * length}
moment = [{-40 * moment}, {50 * moment}, {-60 * moment}]
[[loads]]
type = "driving gear"
"meshing orientation" = "top"
position = {5 * length}
diameter = {4 * length}
power = {power}
{power_setting}
speed = 600
tooth_angle = 25
[[loads]]
type = "driven gear"
"meshing orientation" = "top"
position = {12 * length}
diameter = {6 * length}
tooth_angle = 20
'''


def fatigue_case_text(system="Imperial", criterion="goodman"):
    """case_text plus Sut, a [fatigue] section and a fillet at the x = 10 in shoulder."""
    imperial = system.casefold() == "imperial"
    stress = 1.0 if imperial else 6894.757293168361
    length = 1.0 if imperial else 0.0254
    temperature = 300 if imperial else (300 - 32) * 5 / 9
    text = case_text(system)
    text = text.replace(f"yield_strength = {36000 * stress}\n",
                        f"yield_strength = {36000 * stress}\nultimate_strength = {58000 * stress}\n")
    text = text.replace("[design]", f'''[fatigue]
criterion = "{criterion}"
surface_finish = "machined"
reliability = 0.99
temperature = {temperature}
torque_alternating_fraction = 0.1
[design]''')
    return text.replace(f"start = {10 * length}\n",
                        f"start = {10 * length}\nfillet_radius = {0.05 * length}\n")


def load_text(content):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "case.toml"
        path.write_text(content, encoding="utf-8")
        return sim.load_case(path)


def solve(case):
    sim.prepare_geometry(case["geometry"])
    x = sim.build_stations(case["length"], case["simulated_points"], case["geometry"])
    loads = sim.build_load_list(case["loads"], case["supports"])
    results = sim.compute_internal_loads(x, loads)
    return x, results
