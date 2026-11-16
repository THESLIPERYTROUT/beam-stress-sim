"""Terminal report contents and unit conversion."""

import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import beam_stress_sim as sim

from .helpers import case_text


class ReportTests(unittest.TestCase):
    def report(self, system, *, unloaded=False, low_strength=False):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.toml"
            path.write_text(case_text(system), encoding="utf-8")
            case = sim.load_case(path)
        if unloaded:
            case["loads"] = []
        if low_strength:
            case["yield_strength"] = 1000.0
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(case, show_plots=False)
        return output.getvalue()

    def quantity_rows(self, report):
        rows = {}
        for line in report.splitlines():
            match = re.match(r"^  (.+?)\s{2,}([\d,.e+-]+|inf)\s+(m|mm|in|MPa|psi|N\*m|lbf\*in|rad|deg|-)\s*$", line)
            if match:
                name, value, unit = match.groups()
                rows.setdefault(name, (float(value.replace(",", "")), unit))
        return rows

    def test_imperial_report_converts_all_result_quantities(self):
        si = self.quantity_rows(self.report("SI"))
        imperial_text = self.report("Imperial")
        imperial = self.quantity_rows(imperial_text)
        scales = {"m": (1 / 0.0254, "in"), "mm": (1 / 25.4, "in"),
                  "MPa": (1e6 / 6894.757293168361, "psi"),
                  "N*m": (1 / 0.1129848290276167, "lbf*in"),
                  "-": (1, "-"), "rad": (1, "rad"), "deg": (1, "deg")}
        self.assertTrue({"Beam length", "Young's modulus", "Yield strength", "Current diameter",
                         "Von Mises stress", "Normal stress sigma_x", "Torsional shear tau_xy",
                         "Bending M_y", "Bending M_z", "Torque T", "Deflection y", "Deflection z",
                         "Slope about y", "Slope about z", "Principal stress sigma_1",
                         "Principal stress sigma_2", "Required diameter"}.issubset(si))
        for name, (value, unit) in si.items():
            with self.subTest(quantity=name):
                factor, expected_unit = scales[unit]
                converted, actual_unit = imperial[name]
                self.assertEqual(actual_unit, expected_unit)
                # Allow the final terminal rounding in both reports.
                np.testing.assert_allclose(converted, value * factor, rtol=0.002, atol=0.0001 * max(factor, 1))
        self.assertRegex(imperial_text, r"point load\s+20\s+10\s+-20\s+30\s+0\s+0\s+0")
        self.assertRegex(imperial_text, r"point moment\s+15\s+0\s+0\s+0\s+-40\s+50\s+-60")
        self.assertRegex(imperial_text, r"\n\s+5\s+1\s+600\n")  # driving gear: x, hp, RPM
        self.assertNotIn("np.float", imperial_text)
        self.assertNotIn("{'type'", imperial_text)

    def test_known_display_conversions(self):
        units = sim.ReportUnits("Imperial")
        for quantity, value in (
            ("length", 0.0254), ("diameter", 0.0254), ("deflection", 0.0254),
            ("force", 4.4482216152605), ("moment", 0.1129848290276167),
            ("stress", 6894.757293168361), ("power", 745.69987),
        ):
            with self.subTest(quantity=quantity):
                self.assertEqual(units.number(value, quantity), "1")

    def test_recommendations_follow_selected_units(self):
        for system, length_unit, diameter_unit in (("SI", "m", "mm"), ("Imperial", "in", "in")):
            report = self.report(system, low_strength=True)
            self.assertIn("DIAMETER RECOMMENDATIONS", report)
            self.assertIn(f"From [{length_unit}]", report)
            self.assertIn(f"Required [{diameter_unit}]", report)

    def test_unloaded_case_prints_infinite_fos_without_warnings(self):
        with np.errstate(all="raise"):
            report = self.report("Imperial", unloaded=True)
        self.assertRegex(report, r"Factor of safety\s+inf\s+-")
        self.assertIn("All sections meet", report)

    def test_number_format_preserves_small_values_and_removes_negative_zero(self):
        self.assertEqual(sim.format_number(-0.0), "0")
        self.assertEqual(sim.format_number(1200), "1,200")
        self.assertEqual(sim.format_number(1234567), "1,234,567")
        self.assertAlmostEqual(float(sim.format_number(-1.234e-9)), -1.234e-9)
        self.assertEqual(sim.format_number(np.inf), "inf")


if __name__ == "__main__":
    unittest.main()
