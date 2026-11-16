"""Key selection and key length sizing."""

import io
import unittest
from contextlib import redirect_stdout

import beam_stress_sim as sim

from .helpers import case_text, load_text

IN = 0.0254
PSI = 6894.757293168361
LBF_IN = 0.1129848290276167
KEYS = '''[keys]
yield_strength = 65000
factor_of_safety = 2.8
[design]'''


def keyed_case(keys=KEYS, system="Imperial"):
    return case_text(system).replace("[design]", keys)


class KeyTests(unittest.TestCase):
    def test_standard_inch_keys_match_shigley_table_7_6(self):
        # (shaft d, square w x h, rectangular w x h), inches
        for d, square, rectangular in ((0.4, (3 / 32, 3 / 32), (3 / 32, 3 / 32)),
                                       (0.5, (1 / 8, 1 / 8), (1 / 8, 3 / 32)),
                                       (1.0, (1 / 4, 1 / 4), (1 / 4, 3 / 16)),
                                       (1.25, (1 / 4, 1 / 4), (1 / 4, 3 / 16)),   # limits belong to the lower row
                                       (1.4375, (3 / 8, 3 / 8), (3 / 8, 1 / 4)),
                                       (3.0, (3 / 4, 3 / 4), (3 / 4, 1 / 2))):
            for key_type, (w, h) in (("square", square), ("rectangular", rectangular)):
                with self.subTest(d=d, key_type=key_type):
                    key = sim.standard_key(d * IN, key_type, "inch")
                    self.assertAlmostEqual(key["width"] / IN, w)
                    self.assertAlmostEqual(key["height"] / IN, h)
                    self.assertAlmostEqual(key["seat_depth"], key["height"] / 2)
        self.assertEqual(sim.standard_key(1.4375 * IN)["designation"], "3/8 x 3/8 in")
        self.assertEqual(sim.standard_key(1.0 * IN, "rectangular")["designation"], "1/4 x 3/16 in")
        self.assertIsNone(sim.standard_key(0.25 * IN))
        self.assertIsNone(sim.standard_key(4.0 * IN))

    def test_standard_metric_keys(self):
        for d_mm, b, h, t1 in ((10, 3, 3, 1.8), (20, 6, 6, 3.5), (25, 8, 7, 4.0), (50, 14, 9, 5.5)):
            with self.subTest(d_mm=d_mm):
                key = sim.standard_key(d_mm * 1e-3, standard="metric")
                self.assertAlmostEqual(key["width"] * 1e3, b)
                self.assertAlmostEqual(key["height"] * 1e3, h)
                self.assertAlmostEqual(key["seat_depth"] * 1e3, t1)
                self.assertEqual(key["designation"], f"{b} x {h} mm")
        self.assertIsNone(sim.standard_key(0.005, standard="metric"))

    def test_key_length_matches_shigley_example_7_6(self):
        # 1 7/16 in shaft, 50 hp at 1150 RPM, 3/8 in square key with Sy = 65 kpsi, n = 2.80:
        # 0.76 in in shear, 0.875 in in crushing.
        torque = 63025 * 50 / 1150 * LBF_IN
        key = sim.standard_key(1.4375 * IN)
        sizing = sim.required_key_length(torque, 1.4375 * IN, key, 65e3 * PSI, 75e3 * PSI, 2.8)
        self.assertAlmostEqual(sizing["L_shear"] / IN, 0.76, delta=0.005)
        self.assertAlmostEqual(sizing["L_crushing"] / IN, 0.875, delta=0.005)
        self.assertAlmostEqual(sizing["L_required"], sizing["L_crushing"])
        # A weaker shaft governs crushing.
        weak = sim.required_key_length(torque, 1.4375 * IN, key, 65e3 * PSI, 32.5e3 * PSI, 2.8)
        self.assertAlmostEqual(weak["L_crushing"], 2 * sizing["L_crushing"])
        self.assertAlmostEqual(weak["L_shear"], sizing["L_shear"])

    def test_every_gear_gets_a_key_sized_for_its_torque(self):
        results = []
        si_keys = KEYS.replace("65000", str(65000 * PSI)).replace("[design]", 'standard = "inch"\n[design]')
        for system, keys in (("Imperial", KEYS), ("SI", si_keys)):
            solution = sim.solve_case(load_text(keyed_case(keys, system)))
            rows = solution.keys["keys"]
            self.assertEqual([r["gear"] for r in rows], ["driving gear", "driven gear"])
            torque = 745.69987 / (600 * 2 * 3.141592653589793 / 60)
            for row, d in zip(rows, (1.0, 2.0)):
                self.assertAlmostEqual(row["diameter"] / IN, d)
                self.assertAlmostEqual(row["torque"], torque)
                self.assertAlmostEqual(row["force"], torque / (d * IN / 2))
                self.assertAlmostEqual(row["L_max"], 1.5 * d * IN)
                self.assertEqual(row["status"], "ok")
                # The shaft (36 kpsi) is weaker than the key, so it sets the crushing length.
                self.assertAlmostEqual(row["L_crushing"],
                                       row["force"] * 2.8 / (row["key"]["height"] / 2 * 36e3 * PSI))
            results.append([r["L_required"] for r in rows])
        for a, b in zip(*results):
            self.assertAlmostEqual(a / b, 1, places=6)

    def test_defaults_follow_the_case(self):
        imperial = load_text(keyed_case("[keys]\n[design]"))["keys"]
        self.assertEqual((imperial["type"], imperial["standard"], imperial["max_length_ratio"]),
                         ("square", "inch", 1.5))
        self.assertAlmostEqual(imperial["yield_strength"], 36000 * PSI)
        self.assertEqual(imperial["factor_of_safety"], 2.5)
        si = load_text(keyed_case("[keys]\n[design]", "SI"))
        self.assertEqual(si["keys"]["standard"], "metric")
        rows = sim.solve_case(si).keys["keys"]
        self.assertEqual(rows[0]["key"]["designation"], "8 x 7 mm")      # 25.4 mm shaft
        self.assertEqual(rows[1]["key"]["designation"], "16 x 10 mm")    # 50.8 mm shaft

    def test_long_and_missing_keys_are_flagged_in_the_report(self):
        def report(text):
            output = io.StringIO()
            with redirect_stdout(output):
                solution = sim.run_case(load_text(text), show_plots=False)
            return solution, output.getvalue()

        solution, text = report(keyed_case())
        self.assertIn("KEY SIZING - square keys", text)
        self.assertIn("1/4 x 1/4 in", text)
        self.assertNotIn("TOO LONG", text)
        # 2000 hp through the same shaft needs keys far longer than 1.5 d.
        solution, text = report(keyed_case().replace("power = 1.0", "power = 2000.0"))
        self.assertEqual({r["status"] for r in solution.keys["keys"]}, {"TOO LONG"})
        self.assertIn("TOO LONG", text)
        self.assertIn("longer than 1.5 d", text)
        # A 0.2 in shaft is below the smallest standard key.
        solution, text = report(keyed_case().replace("diameter = 1.0", "diameter = 0.2"))
        self.assertEqual(solution.keys["keys"][0]["status"], "no standard key")
        self.assertIn("no standard key", text)
        _, text = report(case_text())
        self.assertNotIn("KEY SIZING", text)

    def test_key_input_validation(self):
        cases = {
            "unknown key": (KeyError, "[keys]\nlength = 1\n[design]"),
            "type must be": (ValueError, '[keys]\ntype = "woodruff"\n[design]'),
            "standard must be": (ValueError, '[keys]\nstandard = "jis"\n[design]'),
            "yield_strength": (ValueError, "[keys]\nyield_strength = 0\n[design]"),
            "factor_of_safety": (ValueError, "[keys]\nfactor_of_safety = 0\n[design]"),
            "max_length_ratio": (ValueError, "[keys]\nmax_length_ratio = -1\n[design]"),
        }
        for message, (error, keys) in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                load_text(keyed_case(keys))


if __name__ == "__main__":
    unittest.main()
