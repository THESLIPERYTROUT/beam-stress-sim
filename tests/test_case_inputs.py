"""Case file loading: units, validation and gear inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import beam_stress_sim as sim

from .helpers import case_text


class InputUnitsTests(unittest.TestCase):
    def load_text(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.toml"
            path.write_text(content, encoding="utf-8")
            return sim.load_case(path)

    def test_all_inputs_normalize_to_same_si_values(self):
        si = self.load_text(case_text("SI"))
        imperial = self.load_text(case_text())
        for key in ("length", "mesh_density_factor", "simulated_points",
                    "yield_strength", "target_factor_of_safety"):
            self.assertAlmostEqual(si[key], imperial[key])
        for key in si["material_properties"]:
            self.assertAlmostEqual(si["material_properties"][key], imperial["material_properties"][key])
        for group in ("supports", "geometry", "loads"):
            for a, b in zip(si[group], imperial[group]):
                for key in a:
                    if key in ("power_input", "power_unit"):
                        continue
                    if isinstance(a[key], str):
                        self.assertEqual(a[key], b[key])
                    else:
                        np.testing.assert_allclose(a[key], b[key], rtol=1e-12)
        self.assertEqual(imperial["unit_system"], "Imperial")
        self.assertEqual(imperial["loads"][2]["power_unit"], "hp")

    def test_equivalent_cases_produce_same_results(self):
        outputs = []
        for system in ("SI", "Imperial"):
            case = self.load_text(case_text(system))
            sim.prepare_geometry(case["geometry"])
            loads = sim.build_load_list(case["loads"], case["supports"])
            sim.validate_global_equilibrium(loads)
            x = np.linspace(0, case["length"], case["simulated_points"])
            results = sim.compute_internal_loads(x, loads)
            deflection = sim.compute_deflection(
                x, results, case["geometry"], case["material_properties"], case["supports"]
            )
            stresses = sim.compute_stress(x, results, case["geometry"])
            outputs.append([*results.values(), *deflection, *stresses])
        for a, b in zip(*outputs):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-8)

    def test_gear_torque_is_in_newton_meters(self):
        case = self.load_text(case_text())
        loads = sim.build_load_list(case["loads"], case["supports"])
        expected_torque = 745.69987 / (600 * 2 * np.pi / 60)
        self.assertAlmostEqual(loads[2]["moment"][0], expected_torque)
        self.assertAlmostEqual(loads[3]["moment"][0], -expected_torque)
        self.assertAlmostEqual(loads[2]["force"][2], expected_torque / (4 * 0.0254 / 2))

    def test_explicit_power_unit_overrides_system_default(self):
        for system in ("SI", "Imperial"):
            for unit, factor in sim.POWER_UNITS.items():
                with self.subTest(system=system, unit=unit):
                    case = self.load_text(case_text(system, explicit_power_unit=unit))
                    gear = case["loads"][2]
                    self.assertEqual(gear["power"], gear["power_input"] * factor)

    def test_mesh_orientation_is_required_and_valid_for_both_gears(self):
        for gear_type in ("driving gear", "driven gear"):
            marker = f'type = "{gear_type}"\n"meshing orientation" = "top"'
            with self.subTest(gear_type=gear_type):
                with self.assertRaisesRegex(KeyError, "meshing orientation"):
                    self.load_text(case_text().replace(marker, f'type = "{gear_type}"'))
                with self.assertRaisesRegex(ValueError, "meshing orientation"):
                    self.load_text(case_text().replace(marker, marker.replace('"top"', '"diagonal"')))
        normalized = self.load_text(case_text().replace('"top"', '" TOP "'))
        self.assertEqual(normalized["loads"][2]["meshing orientation"], "top")

    def test_gear_force_directions_match_radial_separation_and_torque(self):
        # (radial direction toward mate, driving Fy/Fz coefficients, driven coefficients)
        # Each coefficient tuple is (coefficient of Wt, coefficient of Wr).
        expected = {
            "top": ((1, 0), ((0, -1), (1, 0)), ((0, -1), (-1, 0))),
            "right": ((0, -1), ((1, 0), (0, 1)), ((-1, 0), (0, 1))),
            "bottom": ((-1, 0), ((0, 1), (-1, 0)), ((0, 1), (1, 0))),
            "left": ((0, 1), ((-1, 0), (0, -1)), ((1, 0), (0, -1))),
        }
        for orientation, (direction, driving, driven) in expected.items():
            case = self.load_text(case_text().replace('"top"', f'"{orientation}"'))
            loads = sim.build_load_list(case["loads"], case["supports"])
            sim.validate_global_equilibrium(loads)
            torque = 745.69987 / (600 * 2 * np.pi / 60)
            for gear, coefficients, sign in ((loads[2], driving, 1), (loads[3], driven, -1)):
                with self.subTest(orientation=orientation, gear_type=gear["type"]):
                    radius = gear["diameter"] / 2
                    wt = torque / radius
                    wr = wt * np.tan(np.radians(gear["tooth_angle"]))
                    expected_force = [0, *(a * wt + b * wr for a, b in coefficients)]
                    np.testing.assert_allclose(gear["force"], expected_force)
                    contact = np.array([0, *direction]) * radius
                    np.testing.assert_allclose(np.cross(contact, gear["force"]), gear["moment"])
                    self.assertAlmostEqual(gear["moment"][0], sign * torque)
                    self.assertAlmostEqual(np.dot(gear["force"][1:], direction), -wr)

    def test_gear_magnitudes_and_pressure_angle_are_validated(self):
        for old, new in (("speed = 600", "speed = 0"), ("speed = 600", "speed = -600"),
                         ("power = 1.0", "power = -1.0"),
                         ("tooth_angle = 25", "tooth_angle = 90"),
                         ("diameter = 4.0", "diameter = 0.0")):
            with self.subTest(replacement=new), self.assertRaises(ValueError):
                self.load_text(case_text().replace(old, new))

    def test_omitted_units_preserve_si_defaults(self):
        text = case_text("SI").replace('[units]\nsystem = "SI"\n', "")
        case = self.load_text(text)
        self.assertEqual(case["unit_system"], "SI")
        self.assertAlmostEqual(case["length"], 0.508)
        self.assertEqual(case["loads"][2]["power_unit"], "W")

    def test_default_density_is_same_physical_density(self):
        for system in ("SI", "Imperial"):
            text = "\n".join(line for line in case_text(system).splitlines()
                             if not line.startswith("density ="))
            self.assertEqual(self.load_text(text)["material_properties"]["density"], 7850)

    def test_unit_system_validation(self):
        self.assertEqual(self.load_text(case_text("imperial"))["unit_system"], "Imperial")
        with self.assertRaisesRegex(ValueError, "system must be"):
            self.load_text(case_text("metric"))
        with self.assertRaisesRegex(ValueError, "Use \\[units\\]"):
            self.load_text(case_text().replace('[units]\nsystem = "Imperial"', 'units = "Imperial"'))

    def test_position_validation_after_conversion(self):
        text = case_text().replace("position = 20.0", "position = 21.0")
        with self.assertRaisesRegex(ValueError, "outside the beam"):
            self.load_text(text)


if __name__ == "__main__":
    unittest.main()
