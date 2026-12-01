"""Standard sizes, tolerances, the as-designed shaft and its design print."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import beam_stress_sim as sim

from .helpers import load_text

IN = 0.0254

# A shaft on two bearings with a gear inboard of each. The diameters are a rough layout.
DESIGN_CASE = '''
[units]
system = "Imperial"
[beam]
length = 20.0
mesh_density_factor = 0.05
[material]
young_modulus = 29e6
yield_strength = 60000
ultimate_strength = 80000
[design]
target_factor_of_safety = 2.0
[fatigue]
criterion = "goodman"
reliability = 0.99
[bearings]
design_life = 10000
[keys]
[shaft_design]
{design}
{sections}
[[supports]]
position = 1.5
type = "{left_support}"
[[supports]]
position = 18.5
type = "bearing"
[[geometry]]
start = 0.0
end = 3.0
diameter = 1.0
[[geometry]]
start = 3.0
end = 8.0
diameter = 1.2
{gear_seat}
[[geometry]]
start = 8.0
end = 10.0
diameter = 1.5
[[geometry]]
start = 10.0
end = 14.0
diameter = 1.2
[[geometry]]
start = 14.0
end = 20.0
diameter = 1.0
[[loads]]
type = "driving gear"
"meshing orientation" = "top"
position = 5.0
diameter = 4.0
power = 20.0
speed = 600
tooth_angle = 20
teeth = 24
mate_teeth = 48
{driving}
[[loads]]
type = "driven gear"
"meshing orientation" = "top"
position = 12.0
diameter = 6.0
tooth_angle = 20
teeth = 36
mate_teeth = 18
{driven}
'''


def design_case(design="", sections="", gear_seat="", driving="", driven="", left_support="bearing"):
    return DESIGN_CASE.format(design=design, sections=sections, gear_seat=gear_seat, driving=driving,
                              driven=driven, left_support=left_support)


class SizeTests(unittest.TestCase):
    def test_diameters_round_up_to_the_list_for_their_fit(self):
        for d, fit, standard, expected in (
            (0.9, "bearing", "inch", 1.0), (1.0, "bearing", "inch", 1.0), (1.01, "bearing", "inch", 1.125),
            (0.51, "bearing", "inch", 0.625), (0.51, "gear", "inch", 0.5625), (1.01, "free", "inch", 1.125),
            (4.1, "bearing", "inch", 4.25),                       # past the list: 1/4 in steps
        ):
            with self.subTest(d=d, fit=fit):
                self.assertAlmostEqual(sim.round_up_size(d * IN, fit, standard) / IN, expected)
        for d, fit, expected in ((16, "bearing", 17), (18, "bearing", 20), (16.5, "gear", 18),
                                 (21, "bearing", 25), (21, "free", 22), (25, "bearing", 25)):
            with self.subTest(d_mm=d, fit=fit):
                self.assertAlmostEqual(sim.round_up_size(d * 1e-3, fit, "metric") * 1e3, expected)
        self.assertEqual(sim.size_text(1.25 * IN, "inch"), "1.2500 (1 1/4)")
        self.assertEqual(sim.size_text(2 * IN, "inch"), "2.0000")
        self.assertEqual(sim.size_text(0.025, "metric"), "25")

    def test_iso_limits_match_the_standard_at_25_mm(self):
        # (class, upper, lower) in micrometres for the 18-30 mm range.
        for cls, upper, lower in (("k6", 15, 2), ("h6", 0, -13), ("g6", -7, -20), ("m6", 21, 8), ("n6", 28, 15),
                                  ("p6", 35, 22), ("k5", 11, 2), ("j6", 9, -4), ("js6", 6.5, -6.5),
                                  ("f7", -20, -41), ("h7", 0, -21)):
            with self.subTest(cls=cls):
                got = sim.iso_limits(0.025, cls)
                self.assertAlmostEqual(got[0] * 1e6, upper)
                self.assertAlmostEqual(got[1] * 1e6, lower)
        # A size on a range limit belongs to the lower range: 10 mm is 6-10, 30 mm is 18-30.
        self.assertAlmostEqual(sim.iso_limits(0.010, "k6")[0] * 1e6, 10)
        self.assertAlmostEqual(sim.iso_limits(0.030, "k6")[0] * 1e6, 15)
        self.assertAlmostEqual(sim.iso_limits(0.040, "k6")[0] * 1e6, 18)
        with self.assertRaisesRegex(ValueError, "Unknown tolerance class"):
            sim.iso_limits(0.025, "z9")
        with self.assertRaisesRegex(ValueError, "up to 120 mm"):
            sim.iso_limits(0.2, "k6")


class ShaftDesignTests(unittest.TestCase):
    def test_sections_are_classified_from_supports_and_gears(self):
        case = load_text(design_case())
        self.assertEqual(sim.classify_sections(case), ["bearing", "gear", "free", "gear", "bearing"])
        case = load_text(design_case(gear_seat='fit = "free"'))
        self.assertEqual(sim.classify_sections(case)[1], "free")
        both = design_case().replace("position = 1.5", "position = 4.0")   # bearing moved onto the gear seat
        with self.assertRaisesRegex(ValueError, "both a bearing and a gear"):
            sim.classify_sections(load_text(both))

    def test_shoulders_of_the_layout_are_kept(self):
        settings = {"min_shoulder_ratio": 1.2, "max_shoulder_ratio": 1.5}
        layout = [1.0, 1.2, 1.5, 1.2, 1.0]
        fits = ["bearing", "gear", "free", "gear", "bearing"]
        flat = [1.0 * IN] * 5
        sized = np.array(sim.enforce_shoulders(flat, layout, fits, "inch", settings)) / IN
        np.testing.assert_allclose(sized, [1.0, 1.25, 1.5, 1.25, 1.0])
        # A big middle drags the ends up through max_shoulder_ratio.
        sized = np.array(sim.enforce_shoulders([0, 0, 3.0 * IN, 0, 0], layout, fits, "inch", settings)) / IN
        np.testing.assert_allclose(sized, [1.375, 2.0, 3.0, 2.0, 1.375])
        # Sections the layout draws equal stay equal; a free-to-free step only needs the next size.
        sized = np.array(sim.enforce_shoulders([1.0 * IN, 0.5 * IN, 1.0 * IN], [1, 1, 2], ["free"] * 3,
                                               "inch", settings)) / IN
        np.testing.assert_allclose(sized, [1.0, 1.0, 1.125])    # preferred sizes step by 1/8 above 1 in

    def test_designed_shaft_meets_the_target_in_standard_sizes(self):
        case = load_text(design_case())
        layout = [seg["diameter"] for seg in case["geometry"]]
        solution = sim.solve_case(case)
        design = solution.design
        self.assertTrue(design.converged)
        self.assertEqual(design.warnings, [])
        self.assertEqual([seg["diameter"] for seg in case["geometry"]], layout)     # the case is not rewritten
        np.testing.assert_allclose([s["layout_diameter"] for s in design.sections], layout)
        self.assertEqual([seg["diameter"] for seg in design.initial.case["geometry"]], layout)
        for section, seg in zip(design.sections, solution.case["geometry"]):
            with self.subTest(start=section["start"]):
                d = section["diameter"]
                self.assertEqual(seg["diameter"], d)
                self.assertGreaterEqual(d, section["required_diameter"] * (1 - 1e-9))
                self.assertTrue(any(np.isclose(d, size) for size in sim.size_list(section["fit"], "inch")))
                self.assertGreaterEqual(section["fos"], 2.0 * (1 - 1e-6))
        d = [s["diameter"] for s in design.sections]
        self.assertGreaterEqual(d[1], 1.2 * d[0] * (1 - 1e-9))     # shoulder locating the bearing
        self.assertGreaterEqual(d[2], 1.2 * d[1] * (1 - 1e-9))     # shoulder locating the gear
        self.assertGreaterEqual(d[2], 1.2 * d[3] * (1 - 1e-9))
        self.assertTrue(all(big / small <= 1.5 * (1 + 1e-9) for small, big in
                            ((d[0], d[1]), (d[1], d[2]), (d[3], d[2]), (d[4], d[3]))))
        # The layout was undersized, so the design had to grow and the layout itself fails.
        self.assertGreater(d[1], layout[1] * IN)
        self.assertLess(np.min(design.initial.fatigue["fos_fatigue"]), 2.0)
        # Downstream stages see the designed diameters.
        self.assertAlmostEqual(solution.keys["keys"][0]["diameter"], d[1])
        self.assertAlmostEqual(solution.gears["gears"][0]["shaft_diameter"], d[1]) if solution.gears else None

    def test_tolerances_follow_fit_defaults_and_overrides(self):
        solution = sim.solve_case(load_text(design_case()))
        sections = solution.design.sections
        self.assertEqual([s["tolerance"] for s in sections], ["k6", "k6", "general", "k6", "k6"])
        for s in sections:
            expected = (0.005 * IN, -0.005 * IN) if s["tolerance"] == "general" else sim.iso_limits(s["diameter"], "k6")
            self.assertAlmostEqual(s["upper"], expected[0])
            self.assertAlmostEqual(s["lower"], expected[1])
        text = design_case(design='bearing_tolerance = "m6"\ngeneral_tolerance = 0.002',
                           gear_seat="tolerance = [0.0010, 0.0004]")
        sections = sim.solve_case(load_text(text)).design.sections
        self.assertEqual([s["tolerance"] for s in sections], ["m6", "limits", "general", "k6", "m6"])
        self.assertAlmostEqual(sections[1]["upper"] / IN, 0.0010)
        self.assertAlmostEqual(sections[1]["lower"] / IN, 0.0004)
        self.assertAlmostEqual(sections[2]["upper"] / IN, 0.002)

    def test_metric_standard_sizes(self):
        sections = sim.solve_case(load_text(design_case(design='standard = "metric"'))).design.sections
        for s in sections:
            self.assertTrue(any(np.isclose(s["diameter"], size) for size in sim.size_list(s["fit"], "metric")))
        self.assertEqual(sim.solve_case(load_text(design_case(design='standard = "metric"'))).design.standard, "metric")

    def test_case_without_shaft_design_is_analyzed_as_drawn(self):
        text = design_case().replace("[shaft_design]\n", "")
        case = load_text(text)
        solution = sim.solve_case(case)
        self.assertIsNone(solution.design)
        self.assertIs(solution.case, case)
        self.assertNotIn("design_print", sim.figure_names(solution))

    def test_report_and_validation(self):
        output = io.StringIO()
        with redirect_stdout(output):
            sim.run_case(load_text(design_case()), show_plots=False)
        report = output.getvalue()
        self.assertIn("AS-DESIGNED SHAFT (inch standard sizes", report)
        self.assertIn("Shaft  : as designed", report)
        cases = {
            "unknown key": (KeyError, design_case(design="size = 1")),
            "standard must be": (ValueError, design_case(design='standard = "jis"')),
            "not a known class": (ValueError, design_case(design='bearing_tolerance = "z9"')),
            "upper > lower": (ValueError, design_case(gear_seat="tolerance = [0.0001, 0.0005]")),
            "fit must be": (ValueError, design_case(gear_seat='fit = "pulley"')),
            "min_shoulder_ratio": (ValueError, design_case(design="min_shoulder_ratio = 1.0")),
        }
        for message, (error, text) in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                load_text(text)


class DesignPrintTests(unittest.TestCase):
    def test_print_shows_every_section_with_its_tolerance(self):
        plt.switch_backend("Agg")
        solution = sim.solve_case(load_text(design_case()))
        try:
            fig = sim.draw_design_print(solution)
            drawing, notes = fig.axes
            callouts = [t.get_text() for t in drawing.texts]
            for s in solution.design.sections:
                places = 3 if s["tolerance"] == "general" else 4
                self.assertTrue(any(c.startswith(f"Ø{s['diameter'] / IN:.{places}f}") for c in callouts))
            self.assertEqual(sum("k6" in c for c in callouts), 4)
            self.assertTrue(any("±0.005" in c for c in callouts))
            self.assertIn("20.000", callouts)                       # overall length
            note_text = "\n".join(t.get_text() for t in notes.texts)
            for expected in ("DIMENSIONS IN INCHES", "BEARING SEAT", "GEAR SEAT", "BEARING AT 1.500: C10 >=",
                             "KEYSEAT AT 5.000", "MIN FACTOR OF SAFETY"):
                self.assertIn(expected, note_text)
            # One profile rectangle per section, plus a hatched keyseat per gear.
            hatched = [p for p in drawing.patches if p.get_hatch()]
            self.assertEqual(len(hatched), 2)
            fig.canvas.draw()
            plt.close("all")
            shown = []
            with patch.object(plt, "show", lambda: shown.append(plt.gcf())):
                sim.plot_case(solution)
            self.assertEqual(len(shown), len(sim.figure_names(solution)))
            self.assertEqual(sim.figure_names(solution)[0], "design_print")
            with tempfile.TemporaryDirectory() as directory:
                saved = sim.save_design_print(solution, Path(directory) / "shaft.png")
                self.assertGreater(saved.stat().st_size, 10_000)
        finally:
            plt.close("all")

    def test_print_needs_a_shaft_design(self):
        solution = sim.solve_case(load_text(design_case().replace("[shaft_design]\n", "")))
        with self.assertRaisesRegex(ValueError, "no \\[shaft_design\\]"):
            sim.draw_design_print(solution)


if __name__ == "__main__":
    unittest.main()
