"""Plots follow the selected units and show the right data."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import beam_stress_sim as sim

from .helpers import case_text, load_text, solve


class PlotUnitsTests(unittest.TestCase):
    def test_plot_data_labels_and_annotations_follow_units_without_mutating_solver(self):
        plt.switch_backend("Agg")
        for system in ("SI", "Imperial"):
            with self.subTest(system=system), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "case.toml"
                path.write_text(case_text(system), encoding="utf-8")
                case = sim.load_case(path)
                sim.prepare_geometry(case["geometry"])
                loads = sim.build_load_list(case["loads"], case["supports"])
                x = np.linspace(0, case["length"], 40)
                results = sim.compute_internal_loads(x, loads)
                results.update(zip(("theta_y", "theta_z", "delta_y", "delta_z"),
                    sim.compute_deflection(x, results, case["geometry"], case["material_properties"], case["supports"])))
                original_case, original_results = deepcopy(case), deepcopy(results)
                units = sim.ReportUnits(system)
                plt.close("all")
                try:
                    with patch.object(plt, "show"):
                        sim.plot_beam_preview(case)
                        preview = plt.gcf()
                        ax = preview.axes[0]
                        self.assertEqual(ax.get_xlabel(), f"x ({units.labels['length']})")
                        self.assertAlmostEqual(ax.patches[0].get_width(), case["geometry"][0]["end"] / units.scales["length"])
                        text = "\n".join(t.get_text() for t in ax.texts)
                        self.assertIn(units.labels["moment"], text)
                        self.assertIn(units.labels["power"], text)
                        sim.plot_diagrams(x, results, x[10], system)
                        figures = [plt.figure(n) for n in plt.get_fignums()]
                        force_ax = figures[1].axes[0]
                        np.testing.assert_allclose(force_ax.lines[0].get_xdata(), x / units.scales["length"])
                        np.testing.assert_allclose(force_ax.lines[0].get_ydata(), results["V_y"] / units.scales["force"])
                        np.testing.assert_allclose(force_ax.lines[2].get_xdata(), x[10] / units.scales["length"])
                        np.testing.assert_allclose(figures[1].axes[2].lines[0].get_ydata(), results["M_y"] / units.scales["moment"])
                        np.testing.assert_allclose(figures[2].axes[2].lines[0].get_ydata(), results["delta_y"] / units.scales["deflection"])
                        sim.plot_mohrs_circle(10, x, results, case["geometry"], system)
                        mohr = plt.gcf()
                        sigma, tau, _ = sim.compute_stress(x, results, case["geometry"])
                        np.testing.assert_allclose(mohr.axes[0].lines[2].get_xdata(), sigma[10] / units.scales["stress"])
                        np.testing.assert_allclose(mohr.axes[0].lines[2].get_ydata(), -tau[10] / units.scales["stress"])
                        self.assertIn(units.labels["stress"], mohr.axes[0].get_xlabel())
                        Y, Z, *stresses = sim.critical_section_heatmap(10, x, results, case["geometry"])
                        sim.plot_section_heatmap(Y, Z, stresses, x[10], system)
                        heatmap = plt.gcf()
                        self.assertEqual(heatmap.axes[0].get_xlabel(), f"y ({units.labels['diameter']})")
                        contour = heatmap.axes[0].collections[0]
                        self.assertLessEqual(contour.levels[0], np.nanmin(stresses[0]) / units.scales["stress"])
                        self.assertGreaterEqual(contour.levels[-1], np.nanmax(stresses[0]) / units.scales["stress"])
                        for number in plt.get_fignums():
                            plt.figure(number).canvas.draw()
                    self.assertEqual(case, original_case)
                    for key in results:
                        np.testing.assert_array_equal(results[key], original_results[key])
                finally:
                    plt.close("all")


class BeamPreviewTests(unittest.TestCase):
    def test_gears_are_schematic_and_axes_fit_the_shaft(self):
        plt.switch_backend("Agg")
        # A 40 in gear on a 2 in shaft: drawn to scale it would flatten the shaft.
        text = case_text().replace("diameter = 6.0", "diameter = 40.0")
        case = load_text(text)
        sim.prepare_geometry(case["geometry"])
        plt.close("all")
        try:
            with patch.object(plt, "show"):
                sim.plot_beam_preview(case)
            ax = plt.gcf().axes[0]
            h = 1.0   # largest shaft radius, in inches
            self.assertLessEqual(ax.get_ylim()[1], 8 * h)
            self.assertGreaterEqual(ax.get_ylim()[0], -8 * h)
            text = "\n".join(t.get_text() for t in ax.texts)
            self.assertIn("D = 40 in", text)
            self.assertIn("mesh: top (+y)", text)
            self.assertIn("not to scale", ax.get_title())
            self.assertIn("Ø2", text)   # diameter labels moved below the shaft
            # Gear blanks stay within a few shaft radii, larger gear drawn taller.
            blanks = [p for p in ax.patches if isinstance(p, plt.Rectangle)
                      and p.get_alpha() == 0.25]
            heights = sorted(p.get_height() for p in blanks)
            self.assertEqual(len(heights), 2)
            self.assertLess(heights[0], heights[1])
            self.assertLessEqual(heights[1], 7 * h)
        finally:
            plt.close("all")


class StaticEnvelopeTests(unittest.TestCase):
    def test_envelopes_satisfy_their_criteria(self):
        hexagon, ellipse = sim.static_envelopes(300.0)
        a, b = ellipse.T
        np.testing.assert_allclose(a**2 - a * b + b**2, 300.0**2)
        for a, b in hexagon:   # every vertex is at yield under MSS (third principal stress is 0)
            self.assertAlmostEqual(max(a, b, 0) - min(a, b, 0), 300.0)
            self.assertAlmostEqual(a**2 - a * b + b**2, 300.0**2)   # ellipse passes through the corners

    def test_plot_shows_operating_point_and_factors_of_safety(self):
        plt.switch_backend("Agg")
        for system in ("SI", "Imperial"):
            for strength_scale, off_scale in ((1, False), (1e-3, True)):
                with self.subTest(system=system, off_scale=off_scale):
                    case = load_text(case_text(system))
                    case["yield_strength"] *= strength_scale
                    x, results = solve(case)
                    stresses = sim.compute_stress(x, results, case["geometry"])
                    sigma, tau, vm = stresses
                    i = int(np.argmax(vm))
                    units = sim.ReportUnits(system)
                    plt.close("all")
                    try:
                        with patch.object(plt, "show"):
                            sim.plot_static_envelope(i, x, stresses, case)
                        ax = plt.gcf().axes[0]
                        labels = "\n".join(line.get_label() for line in ax.lines)
                        self.assertEqual(labels.count("MSS (Tresca) hexagon"), 2)
                        self.assertEqual(labels.count("Distortion-energy ellipse"), 2)
                        self.assertEqual("off scale" in labels, off_scale)
                        Sy = case["yield_strength"]
                        self.assertIn(f"n_MSS = {sim.format_number(Sy / (2 * np.hypot(sigma[i] / 2, tau[i])))}", labels)
                        self.assertIn(f"n_DE = {sim.format_number(Sy / vm[i])}", labels)
                        self.assertIn(units.labels["stress"], ax.get_xlabel())
                        if not off_scale:
                            point = next(line for line in ax.lines if line.get_marker() == "o")
                            principal = sim.principal_stresses(sigma[i], tau[i])
                            np.testing.assert_allclose(point.get_xydata()[0] * units.scales["stress"],
                                                       (principal["sigma_1"], principal["sigma_2"]))
                            self.assertLess(abs(point.get_xdata()[0]), ax.get_xlim()[1])
                        plt.gcf().canvas.draw()
                    finally:
                        plt.close("all")

    def test_heatmap_marks_extremes(self):
        plt.switch_backend("Agg")
        case = load_text(case_text())
        x, results = solve(case)
        loaded = int(np.argmax(sim.compute_stress(x, results, case["geometry"])[2]))
        Y, Z, *stresses = sim.critical_section_heatmap(loaded, x, results, case["geometry"])
        plt.close("all")
        try:
            with patch.object(plt, "show"):
                sim.plot_section_heatmap(Y, Z, stresses, x[loaded], "Imperial")
            axes = plt.gcf().axes
            texts = [[t.get_text() for t in ax.texts] for ax in axes[:3]]
            psi = 6894.757293168361
            self.assertIn(f"max {sim.format_number(np.nanmax(stresses[0]) / psi)} psi", texts[0])
            self.assertIn(f"min {sim.format_number(np.nanmin(stresses[0]) / psi)} psi", texts[0])
            self.assertEqual(texts[1], [f"max {sim.format_number(np.nanmax(np.abs(stresses[1])) / psi)} psi\n(entire rim)"])
            self.assertEqual(texts[2], [f"max {sim.format_number(np.nanmax(stresses[2]) / psi)} psi"])
            # An unloaded section has nothing to mark.
            with patch.object(plt, "show"):
                sim.plot_section_heatmap(Y, Z, [np.where(np.isnan(s), np.nan, 0.0) for s in stresses], x[10], "Imperial")
            self.assertTrue(all(not ax.texts for ax in plt.gcf().axes))
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
