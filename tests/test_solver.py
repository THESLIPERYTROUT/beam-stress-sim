"""Stations, singularity functions and section lookup."""

import unittest

import numpy as np

import beam_stress_sim as sim

from .helpers import case_text, load_text, solve


class SolverStationTests(unittest.TestCase):
    def test_cumulative_trapezoid_matches_running_trapezoid(self):
        x = np.sort(np.random.default_rng(1).uniform(0, 3, 50))
        y = np.sin(x) * x
        expected = [np.trapezoid(y[:i + 1], x[:i + 1]) for i in range(len(x))]
        np.testing.assert_allclose(sim.cumulative_trapezoid(y, x), expected, atol=1e-14)

    def test_vectorized_internal_loads_match_pointwise_singularity_sum(self):
        case = load_text(case_text())
        x, results = solve(case)
        loads = sim.build_load_list(case["loads"], case["supports"])
        for i in (0, 17, len(x) // 2, len(x) - 1):
            m_z = sum(l["force"][1] * sim.S(x[i], l["position"], 1)
                      - l["moment"][2] * sim.S(x[i], l["position"], 0) for l in loads)
            torque = sum(l["moment"][0] * sim.S(x[i], l["position"], 0) for l in loads)
            self.assertAlmostEqual(results["M_z"][i], m_z)
            self.assertAlmostEqual(results["T"][i], torque)
        self.assertIsInstance(sim.S(1.0, 0.5, 1), float)

    def test_shoulders_are_stations_and_use_the_smaller_section(self):
        case = load_text(case_text())
        sim.prepare_geometry(case["geometry"])
        shoulder = 10 * 0.0254
        x = sim.build_stations(case["length"], case["simulated_points"], case["geometry"])
        self.assertIn(shoulder, x)
        self.assertEqual(len(x), case["simulated_points"] + 1)
        self.assertAlmostEqual(sim.section_at(shoulder, case["geometry"])["diameter"], 0.0254)
        # Reversed step: the smaller segment is now on the left of the boundary.
        flipped = [dict(case["geometry"][0], diameter=0.0508), dict(case["geometry"][1], diameter=0.0254)]
        self.assertAlmostEqual(sim.section_at(shoulder, flipped)["diameter"], 0.0254)
        with self.assertRaisesRegex(ValueError, "outside the beam geometry"):
            sim.section_at(-0.1, case["geometry"])


if __name__ == "__main__":
    unittest.main()
