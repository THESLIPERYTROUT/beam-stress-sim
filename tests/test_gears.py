"""AGMA gear rating, face width sizing and helical gear loads."""

import io
import unittest
from contextlib import redirect_stdout

import numpy as np

import beam_stress_sim as sim

from .helpers import load_text
from .test_shaft_design import design_case

IN = 0.0254
PSI = 6894.757293168361
LBF = 4.4482216152605
FT_MIN = 0.3048 / 60


def gear_case(gears="", **parts):
    """The shaft design case with a [gears] section."""
    return design_case(sections=f"[gears]\n{gears}", **parts)


def example_14_4_pinion():
    """Shigley Example 14-4 pinion: 17T / 52T spur, Pd = 10, 20 deg, 4 hp at 1800 RPM, 240 HB, 1e8 cycles."""
    St, Sc = sim.steel_strengths(240)
    YN, ZN = sim.stress_cycle_factors(1e8)
    return {
        "Wt": 164.8 * LBF, "Ko": 1.0, "Kv": 1.377, "KB": 1.0, "J": 0.30, "I": 0.121, "teeth": 17,
        "transverse_pitch": 10 / IN, "pinion_diameter": 1.7 * IN, "Cp": 2300 * np.sqrt(PSI),
        "St": St, "Sc": Sc, "YN": YN, "ZN": ZN, "KR": 0.85,
    }


class AgmaFactorTests(unittest.TestCase):
    def test_factors_match_shigley_example_14_4(self):
        self.assertAlmostEqual(float(sim.dynamic_factor(801.1 * FT_MIN, 6)), 1.377, places=3)
        self.assertAlmostEqual(sim.size_factor(1.5, 17, 10), 1.043, places=3)
        self.assertAlmostEqual(sim.size_factor(1.5, 52, 10), 1.052, places=3)
        self.assertAlmostEqual(sim.load_distribution_factor(1.5, 1.7), 1.22, places=2)
        # Eq. 14-38 gives 0.833 at R = 0.90; Table 14-10 (and the example) round it to 0.85.
        self.assertAlmostEqual(float(sim.reliability_factor(0.90)), 0.85, delta=0.02)
        self.assertAlmostEqual(float(sim.reliability_factor(0.99)), 1.00, places=2)
        YN, ZN = sim.stress_cycle_factors(1e8)
        self.assertAlmostEqual(YN, 0.977, places=3)
        self.assertAlmostEqual(ZN, 0.948, places=3)
        self.assertEqual(sim.stress_cycle_factors(1e5), sim.stress_cycle_factors(1e7))   # held below 1e7
        St, Sc = sim.steel_strengths(240)
        self.assertAlmostEqual(St / PSI, 31_350, delta=5)
        self.assertAlmostEqual(Sc / PSI, 106_400, delta=50)
        self.assertAlmostEqual(float(sim.elastic_coefficient(30e6 * PSI, 0.30)) / np.sqrt(PSI), 2290, delta=10)
        mesh = sim.mesh_geometry(1.7 * IN, 17, 52, 20)
        self.assertAlmostEqual(mesh["I"], 0.121, places=3)
        self.assertEqual(mesh["mN"], 1.0)
        self.assertAlmostEqual(mesh["pinion_diameter"], 1.7 * IN)
        # The same mesh seen from the 52T gear has the same pinion and I.
        gear_side = sim.mesh_geometry(5.2 * IN, 52, 17, 20)
        self.assertAlmostEqual(gear_side["I"], mesh["I"])
        self.assertAlmostEqual(gear_side["pinion_diameter"], 1.7 * IN)

    def test_rating_matches_shigley_example_14_4(self):
        rating = sim.rate_gear(example_14_4_pinion(), 1.5 * IN)
        self.assertAlmostEqual(rating["bending_stress"] / PSI, 6417, delta=30)
        self.assertAlmostEqual(rating["SF"], 5.62, delta=0.03)
        self.assertAlmostEqual(rating["contact_stress"] / PSI, 70_360, delta=300)
        self.assertAlmostEqual(rating["SH"], 1.69, delta=0.01)

    def test_helical_geometry_matches_shigley_example_14_5(self):
        # 17T / 52T, normal pitch 10, 20 deg normal pressure angle, 30 deg helix.
        d_pinion = 17 / (10 * np.cos(np.radians(30))) * IN
        mesh = sim.mesh_geometry(d_pinion, 17, 52, 20, 30)
        self.assertAlmostEqual(mesh["phi_t"], 22.80, places=2)
        self.assertAlmostEqual(mesh["mN"], 0.6895, delta=0.001)
        self.assertAlmostEqual(mesh["I"], 0.195, delta=0.001)

    def test_bending_geometry_estimate(self):
        self.assertAlmostEqual(sim.estimate_bending_geometry_factor(21, 21), 0.33)
        self.assertAlmostEqual(sim.estimate_bending_geometry_factor(55, 21), 0.40)
        self.assertAlmostEqual(sim.estimate_bending_geometry_factor(21, 55), 0.34)
        # Shigley Fig 14-6 reads about 0.30 and 0.40 for a 17T pinion with a 52T gear.
        self.assertAlmostEqual(sim.estimate_bending_geometry_factor(17, 52), 0.30, delta=0.01)
        self.assertAlmostEqual(sim.estimate_bending_geometry_factor(52, 17), 0.40, delta=0.01)
        self.assertEqual(sim.estimate_bending_geometry_factor(500, 500), 0.49)      # clamped
        self.assertEqual(sim.estimate_bending_geometry_factor(12, 12), 0.29)
        # More virtual teeth: a helical gear never estimates below its spur value.
        self.assertGreaterEqual(sim.estimate_bending_geometry_factor(21, 55, 30),
                                sim.estimate_bending_geometry_factor(21, 55))

    def test_rim_thickness_factor(self):
        from beam_stress_sim.gears import rim_thickness_factor
        # 24T on a 4 in pitch diameter: module 1/6 in, root 3.583 in, whole depth 0.375 in.
        KB, backup = rim_thickness_factor(4 * IN, 24, 1.0 * IN)
        self.assertEqual(KB, 1.0)
        self.assertAlmostEqual(backup, (4 - 2.5 / 6 - 1.0) / 2 / 0.375)
        KB, backup = rim_thickness_factor(4 * IN, 24, 3.2 * IN)
        self.assertAlmostEqual(KB, 1.6 * np.log(2.242 / backup))
        self.assertGreater(KB, 1)
        self.assertEqual(rim_thickness_factor(4 * IN, 24, 3.6 * IN)[0], np.inf)

    def test_required_face_width_just_meets_both_targets(self):
        gear = example_14_4_pinion()
        for targets in ((2.0, 1.2), (1.2, 1.6), (8.0, 1.0)):
            with self.subTest(targets=targets):
                width = sim.required_face_width(gear, *targets)
                rating = sim.rate_gear(gear, width)
                self.assertAlmostEqual(min(rating["SF"] / targets[0], rating["SH"] / targets[1]), 1, places=6)
                narrower = sim.rate_gear(gear, 0.98 * width)
                self.assertLess(min(narrower["SF"] / targets[0], narrower["SH"] / targets[1]), 1)
        self.assertEqual(sim.required_face_width(dict(gear, Wt=0.0), 2.0, 1.4), 0.0)


class GearStageTests(unittest.TestCase):
    def test_every_gear_gets_a_recommended_face_width(self):
        solution = sim.solve_case(load_text(gear_case()))
        rows = solution.gears["gears"]
        self.assertEqual([(g["gear"], g["teeth"], g["mate_teeth"]) for g in rows],
                         [("driving gear", 24, 48), ("driven gear", 36, 18)])
        settings = solution.case["gears"]
        self.assertEqual(settings["design_life"], 10000)                       # from [bearings]
        self.assertAlmostEqual(settings["contact_safety_factor"], np.sqrt(2))  # same margin on load
        torque = 20 * 745.69987 / (600 * 2 * np.pi / 60)
        for g, d in zip(rows, (4.0, 6.0)):
            with self.subTest(gear=g["gear"]):
                self.assertEqual(g["kind"], "spur")
                self.assertAlmostEqual(g["Wt"], torque / (d * IN / 2))
                self.assertAlmostEqual(g["cycles"], 60 * 10000 * 600)
                self.assertAlmostEqual(g["transverse_pitch"] * IN, 6)
                self.assertTrue(g["J_estimated"])
                self.assertFalse(g["face_width_given"])
                self.assertGreaterEqual(g["face_width"], g["face_width_required"])
                self.assertLess(g["face_width"] - g["face_width_required"], 0.125 * IN * (1 + 1e-9))
                self.assertAlmostEqual(g["face_width"] / (0.125 * IN), round(g["face_width"] / (0.125 * IN)))
                self.assertGreaterEqual(g["SF"], 2.0)
                self.assertGreaterEqual(g["SH"], np.sqrt(2))
                self.assertGreaterEqual(g["life_hours"], 10000)
                self.assertAlmostEqual(g["shaft_diameter"],
                                       sim.section_at(g["position"], solution.case["geometry"])["diameter"])
        # Both meshes share the 18T-equivalent pinion sizes: 4 in gear is the pinion of 24/48,
        # the 6 in gear meshes with an 18T pinion of 3 in.
        self.assertAlmostEqual(rows[0]["pinion_diameter"], 4 * IN)
        self.assertAlmostEqual(rows[1]["pinion_diameter"], 3 * IN)

    def test_life_at_the_minimum_face_width_is_the_design_life(self):
        solution = sim.solve_case(load_text(gear_case("face_width_step = 1e-9")))
        for g in solution.gears["gears"]:
            self.assertAlmostEqual(g["life_hours"] / 10000, 1, places=3)

    def test_given_face_width_is_rated_as_designed(self):
        wide = sim.solve_case(load_text(gear_case(driving="face_width = 8.0\nJ = 0.36\nhardness = 300")))
        g = wide.gears["gears"][0]
        self.assertTrue(g["face_width_given"])
        self.assertFalse(g["J_estimated"])
        self.assertEqual((g["J"], g["hardness"]), (0.36, 300))
        self.assertAlmostEqual(g["face_width"], 8.0 * IN)
        self.assertGreater(g["life_hours"], 10000)
        self.assertIn(g["status"], ("ok", "wide (> 5p)"))
        thin = sim.solve_case(load_text(gear_case(driving="face_width = 0.05"))).gears["gears"][0]
        self.assertEqual(thin["status"], "FAILS")
        self.assertTrue(thin["life_below_range"] or thin["life_hours"] < 10000)

    def test_report_and_validation(self):
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(load_text(gear_case(driving="face_width = 0.05")), show_plots=False)
        report = output.getvalue()
        for expected in ("GEAR DESIGN - AGMA", "GEAR MESHES", "GEAR RATING", "FAILS", "J estimated"):
            self.assertIn(expected, report)
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(load_text(design_case()), show_plots=False)
        self.assertNotIn("GEAR DESIGN", output.getvalue())
        cases = {
            "needs 'mate_teeth'": (KeyError, gear_case().replace("mate_teeth = 48\n", "")),
            "unknown key": (KeyError, gear_case("module = 4")),
            "quality": (ValueError, gear_case("quality = 14")),
            "reliability": (ValueError, gear_case("reliability = 1.0")),
            "whole number": (ValueError, gear_case().replace("teeth = 24", "teeth = 24.5")),
            "helix_angle": (ValueError, gear_case(driving="helix_angle = 75")),
            "thrust_direction": (ValueError, gear_case(driving='thrust_direction = "up"')),
            "needs design_life": (KeyError, gear_case().replace("[bearings]\ndesign_life = 10000\n", "")),
        }
        for message, (error, text) in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                load_text(text)


class HelicalGearTests(unittest.TestCase):
    HELIX = "helix_angle = 30"

    def helical(self, **parts):
        return gear_case(driving=self.HELIX, driven=self.HELIX + '\nthrust_direction = "-x"', **parts)

    def test_helical_forces_add_thrust_and_its_couple(self):
        case = load_text(self.helical(left_support="thrust bearing"))
        loads = sim.build_load_list(case["loads"], case["supports"])
        sim.validate_global_equilibrium(loads)
        torque = 20 * 745.69987 / (600 * 2 * np.pi / 60)
        for gear, sign in ((loads[0], 1), (loads[1], -1)):
            with self.subTest(gear=gear["type"]):
                radius = gear["diameter"] / 2
                wt = torque / radius
                self.assertAlmostEqual(gear["force"][0], sign * wt * np.tan(np.radians(30)))
                # "top" mesh: the mate is at +y, so the radial force is -y and the contact point is (0, r, 0).
                self.assertAlmostEqual(gear["force"][1], -wt * np.tan(np.radians(20)) / np.cos(np.radians(30)))
                np.testing.assert_allclose(np.cross([0, radius, 0], gear["force"]), gear["moment"], atol=1e-9)
        # The two thrusts are opposite and unequal, and the thrust bearing takes the difference.
        net = loads[0]["force"][0] + loads[1]["force"][0]
        reaction = sum(l["force"][0] for l in loads if l["type"] == "reaction")
        self.assertAlmostEqual(reaction, -net)
        self.assertNotAlmostEqual(net, 0)

    def test_helical_case_needs_an_axial_support_and_reports_thrust(self):
        with self.assertRaisesRegex(ValueError, "unstable or incompatible"):
            sim.solve_case(load_text(self.helical()))
        output = io.StringIO()
        with redirect_stdout(output):
            solution = sim.run_case(load_text(self.helical(left_support="thrust bearing")), show_plots=False)
        bearings = solution.bearings["bearings"]
        self.assertGreater(bearings[0]["axial_load"], 0)
        self.assertEqual(bearings[1]["axial_load"], 0)
        self.assertIn("Axial load [lbf]", output.getvalue())
        self.assertEqual(sim.classify_sections(solution.case)[0], "bearing")
        for g in solution.gears["gears"]:
            self.assertEqual(g["kind"], "helical")
            self.assertLess(g["mN"], 1)
        # Sharing load between teeth lets a helical gear be narrower than the same spur gear.
        spur = sim.solve_case(load_text(gear_case("face_width_step = 1e-9"))).gears["gears"]
        helical = sim.solve_case(load_text(self.helical(gears="face_width_step = 1e-9",
                                                        left_support="thrust bearing"))).gears["gears"]
        self.assertLess(helical[1]["face_width_required"], spur[1]["face_width_required"])


if __name__ == "__main__":
    unittest.main()
