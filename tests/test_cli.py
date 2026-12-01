"""Command line options, and the stored ME341 paper runs."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import beam_stress_sim as sim
from beam_stress_sim.__main__ import main

REPO = Path(__file__).resolve().parent.parent


def run_cli(*args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        main([str(a) for a in args])
    return buffer.getvalue()


class CommandLineTests(unittest.TestCase):
    def test_no_plots_prints_only_the_report(self):
        output = run_cli(REPO / "cases" / "hanger_bar.toml", "--no-plots")
        self.assertIn("BEAM STRESS ANALYSIS", output)
        self.assertNotIn("Saved", output)

    def test_save_plots_writes_one_png_per_figure(self):
        case = REPO / "cases" / "gear_shaft_stepped_shaft.toml"
        with tempfile.TemporaryDirectory() as folder:
            output = run_cli(case, "--save-plots", folder, "--print", Path(folder) / "shaft.pdf")
            names = sim.figure_names(sim.solve_case(sim.load_case(case)))
            self.assertEqual(sorted(p.stem for p in Path(folder).glob("*.png")), sorted(names))
            self.assertTrue((Path(folder) / "shaft.pdf").stat().st_size > 0)
        self.assertIn("Design print saved to", output)

    def test_missing_case_and_print_without_design_exit_with_a_message(self):
        with self.assertRaises(SystemExit) as missing:
            run_cli("no_such_case.toml", "--no-plots")
        self.assertIn("Case file not found", str(missing.exception))
        with self.assertRaises(SystemExit) as no_design:
            run_cli(REPO / "cases" / "hanger_bar.toml", "--no-plots", "--print", "shaft.pdf")
        self.assertIn("[shaft_design]", str(no_design.exception))


class PaperReproductionTests(unittest.TestCase):
    def test_every_stored_me341_report_is_reproduced(self):
        spec = importlib.util.spec_from_file_location("me341_reproduce", REPO / "ME341" / "reproduce.py")
        reproduce = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reproduce)
        for case_file, stored_file, label in reproduce.RUNS:
            with self.subTest(label):
                _, text = reproduce.run_report(REPO / case_file)
                stored = (REPO / stored_file).read_text(encoding="utf-8")
                self.assertEqual(reproduce.report_lines(text), reproduce.report_lines(stored))


if __name__ == "__main__":
    unittest.main()
