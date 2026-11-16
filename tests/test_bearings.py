"""Bearing C10 sizing."""

import io
import re
import unittest
from contextlib import redirect_stdout

import numpy as np

import beam_stress_sim as sim

from .helpers import case_text, load_text


class BearingTests(unittest.TestCase):
    BEARINGS = '''[bearings]
design_life = 5000
reliability = 0.99
application_factor = 1.2
[design]'''

    def simply_supported(self, system="Imperial", bearings=None):
        text = case_text(system).replace('type = "fixed"', 'type = "bearing"')
        length = 1.0 if system == "Imperial" else 0.0254
        text = text.replace("[[geometry]]", f'[[supports]]\nposition = {18 * length}\ntype = "bearing"\n[[geometry]]', 1)
        # Bearings react no axial force or torque, so drop Fx and the unbalanced couple.
        force = 1.0 if system == "Imperial" else 4.4482216152605
        text = text.replace(f"force = [{10 * force},", "force = [0.0,")
        text = re.sub(r'\[\[loads\]\]\ntype = "point moment".*?(?=\[\[loads\]\])', "", text, flags=re.S)
        return text.replace("[design]", bearings or self.BEARINGS)

    def test_c10_matches_shigley_example_11_3(self):
        # 413 lbf, a_f = 1.2, 30 000 h at 300 RPM, R = 0.99, manufacturer 2 -> 6696 lbf
        # in the text (6689 unrounded).
        settings = {"design_life": 30000, "speed": 300, "reliability": 0.99,
                    "application_factor": 1.2, "type": "ball", **sim.BEARING_DEFAULTS}
        sizing = sim.required_c10(413, settings)
        self.assertAlmostEqual(sizing["x_D"], 540)
        self.assertAlmostEqual(float(sizing["C10"]), 6696, delta=10)
        # At R = 0.90 the Weibull term is ~1, leaving the plain L10 relation.
        l10 = sim.required_c10(413, dict(settings, reliability=0.90, application_factor=1.0))
        self.assertAlmostEqual(float(l10["C10"]), 413 * 540 ** (1 / 3), delta=0.01 * 413 * 540 ** (1 / 3))
        roller = sim.required_c10(413, dict(settings, type="roller"))
        self.assertLess(float(roller["C10"]), float(sizing["C10"]))

    def test_bearing_loads_are_radial_reactions_in_both_systems(self):
        results = []
        for system in ("SI", "Imperial"):
            case = load_text(self.simply_supported(system))
            loads = sim.build_load_list(case["loads"], case["supports"])
            bearings = sim.compute_bearings(case, loads)
            self.assertEqual(case["bearings"]["speed"], 600)   # from the driving gear
            self.assertEqual(len(bearings["bearings"]), 2)
            self.assertAlmostEqual(bearings["combined_reliability"], 0.99**2)
            for b in bearings["bearings"]:
                reaction = np.sum([l["force"] for l in loads
                                   if l["type"] == "reaction" and l["position"] == b["position"]], axis=0)
                self.assertAlmostEqual(b["radial_load"], np.hypot(reaction[1], reaction[2]))
                self.assertAlmostEqual(b["C10"], 1.2 * b["radial_load"] * bearings["life_factor"])
            results.append([b["C10"] for b in bearings["bearings"]])
        np.testing.assert_allclose(results[0], results[1], rtol=1e-9)

    def test_report_includes_bearings_only_when_enabled(self):
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(load_text(self.simply_supported()), show_plots=False)
        report = output.getvalue()
        self.assertIn("BEARING SELECTION - ball bearings", report)
        self.assertIn("Min C10 [lbf]", report)
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(load_text(case_text()), show_plots=False)
        self.assertNotIn("BEARING", output.getvalue())

    def test_bearing_input_validation(self):
        def with_line(line):
            return self.simply_supported(bearings=self.BEARINGS.replace("[design]", f"{line}\n[design]"))
        good = self.simply_supported()
        cases = {
            "design_life": (KeyError, good.replace("design_life = 5000\n", "")),
            "reliability must be": (ValueError, good.replace("reliability = 0.99", "reliability = 1.0")),
            "unknown key": (KeyError, with_line("life = 3")),
            "type must be": (ValueError, with_line('type = "journal"')),
            "speed must be": (ValueError, with_line("speed = 0")),
            "weibull_theta": (ValueError, with_line("weibull_theta = 0.01")),
            "application_factor": (ValueError, good.replace("application_factor = 1.2", "application_factor = 0")),
        }
        for message, (error, text) in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                load_text(text)
        no_gear = re.sub(r'\[\[loads\]\]\ntype = "dr.*', "", good, flags=re.S)
        with self.assertRaisesRegex(KeyError, "needs speed"):
            load_text(no_gear)
        self.assertEqual(load_text(no_gear.replace("design_life = 5000", "design_life = 5000\nspeed = 900"))
                         ["bearings"]["speed"], 900)


if __name__ == "__main__":
    unittest.main()
