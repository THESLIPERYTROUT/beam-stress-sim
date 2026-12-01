"""
Re-run every solver case behind the ME341 paper and compare with the stored output.

    python ME341/reproduce.py                  -> check all eight reports
    python ME341/reproduce.py --figures out    -> also write each case's figures to out/<case>/

Run it from anywhere; it finds the repo from its own location. Exit code 0 means
every report matched the stored one line for line (the "Case :" line holds the
path the case was run from, so it is not compared).
"""

import argparse
import contextlib
import difflib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))          # works without installing the package

import matplotlib

matplotlib.use("Agg")                  # no plot windows

import beam_stress_sim as sim  # noqa: E402

# (case file, stored report, where the paper uses it); paths relative to the repo root.
RUNS = [
    ("cases/gear_shaft_AISI1020.toml", "ME341/solver_runs/report_aisi1020.txt",
     "Uniform 0.5 in shaft, AISI 1020"),
    ("cases/gear_shaft_cast_iron.toml", "ME341/solver_runs/report_castiron.txt",
     "Uniform 0.5 in shaft, A48 cast iron"),
    ("ME341/solver_runs/stepped_asbuilt.toml", "ME341/solver_runs/report_stepped_asbuilt.txt",
     "Existing stepped shaft"),
    ("ME341/solver_runs/redesign_v0.toml", "ME341/solver_runs/redesign_v0.txt",
     "Redesigned shaft, first pass"),
    ("ME341/solver_runs/option_A_pd4.toml", "ME341/solver_runs/option_A_pd4.txt",
     "Gear 4 option A"),
    ("ME341/solver_runs/option_B_pd4_300HB.toml", "ME341/solver_runs/option_B_pd4_300HB.txt",
     "Gear 4 option B"),
    ("ME341/solver_runs/option_C_pd4_carburized.toml", "ME341/solver_runs/option_C_pd4_carburized.txt",
     "Gear 4 option C"),
    ("ME341/solver_runs/option_D_pd4_300HB_3000h.toml", "ME341/solver_runs/option_D_pd4_300HB_3000h.txt",
     "Gear 4 option D"),
]


def report_lines(text):
    """Report text as comparable lines: no "Case :" line, no trailing blanks."""
    return [line.rstrip() for line in text.splitlines() if not line.startswith("  Case   :")]


def run_report(case_path):
    solution = sim.solve_case(sim.load_case(case_path))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        sim.print_report(solution)
    return solution, buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--figures", type=Path, metavar="DIR",
                        help="also save every figure of every case under DIR/<case name>/")
    args = parser.parse_args()

    failed = 0
    for case_file, stored_file, label in RUNS:
        solution, text = run_report(REPO / case_file)
        stored = (REPO / stored_file).read_text(encoding="utf-8")
        diff = list(difflib.unified_diff(report_lines(stored), report_lines(text),
                                         "stored", "this run", lineterm="", n=0))
        print(f"{'MATCH   ' if not diff else 'DIFFERS '} {label:<38} {case_file}")
        if diff:
            failed += 1
            print("\n".join("    " + line for line in diff[:40]))
        if args.figures is not None:
            folder = args.figures / Path(case_file).stem
            sim.save_figures(solution, folder)
            if solution.design is not None:
                sim.save_design_print(solution, folder / "design_print.pdf")
    if args.figures is not None:
        print(f"Figures written to {args.figures.resolve()}")
    print(f"\n{len(RUNS) - failed} of {len(RUNS)} reports match the stored output.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
