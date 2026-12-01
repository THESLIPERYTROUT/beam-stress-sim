"""
Command line entry point.

    python -m beam_stress_sim                       -> runs DEFAULT_CASE
    python -m beam_stress_sim path/to/case.toml     -> runs that case
    python -m beam_stress_sim case.toml --print shaft.pdf
                                                    -> also saves the design print (pdf, png or svg)
    python -m beam_stress_sim case.toml --no-plots  -> report only, no plot windows
    python -m beam_stress_sim case.toml --save-plots figures
                                                    -> writes every figure as a png instead of showing it
"""

import argparse
import sys
from pathlib import Path

from .case import DEFAULT_CASE, load_case
from .plots.print import save_design_print
from .solver import plot_case, print_report, save_figures, solve_case


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m beam_stress_sim",
        description="Shaft and beam stress analysis. Prints the report, then shows the plots.")
    parser.add_argument("case", nargs="?", type=Path, default=DEFAULT_CASE,
                        help="TOML case file (default: cases/gear_shaft_stepped_shaft.toml)")
    parser.add_argument("--print", dest="print_path", type=Path, metavar="FILE",
                        help="save the design print (pdf, png or svg); needs [shaft_design] in the case")
    parser.add_argument("--no-plots", action="store_true", help="print the report only")
    parser.add_argument("--save-plots", type=Path, metavar="DIR",
                        help="save every figure as a png in DIR instead of opening plot windows")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.case.is_file():
        sys.exit(f"Case file not found: {args.case}")
    if args.save_plots is not None:
        # Nothing is shown, so no display or GUI toolkit is needed.
        import matplotlib
        matplotlib.use("Agg")
    # The report uses a few non-ASCII characters; keep them intact when output is redirected.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    solution = solve_case(load_case(args.case))
    print_report(solution)
    if args.print_path is not None:
        if solution.design is None:
            sys.exit("--print needs a [shaft_design] section in the case")
        print(f"Design print saved to {save_design_print(solution, args.print_path)}")
    if args.save_plots is not None:
        for path in save_figures(solution, args.save_plots):
            print(f"Saved {path}")
    elif not args.no_plots:
        plot_case(solution)


if __name__ == "__main__":
    main()
