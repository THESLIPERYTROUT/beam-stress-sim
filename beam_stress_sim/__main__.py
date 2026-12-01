"""
Command line entry point.

    python -m beam_stress_sim                       -> runs DEFAULT_CASE
    python -m beam_stress_sim path/to/case.toml     -> runs that case
    python -m beam_stress_sim case.toml --print shaft.pdf
                                                    -> also saves the design print (pdf, png or svg)
"""

import sys
from pathlib import Path

from .case import DEFAULT_CASE, load_case
from .plots.print import save_design_print
from .solver import plot_case, print_report, solve_case


def main():
    args = sys.argv[1:]
    print_path = None
    if "--print" in args:
        at = args.index("--print")
        if at + 1 >= len(args):
            sys.exit("--print needs a file name, e.g. --print shaft.pdf")
        print_path = Path(args[at + 1])
        del args[at:at + 2]
    case_path = Path(args[0]) if args else DEFAULT_CASE
    if not case_path.is_file():
        sys.exit(f"Case file not found: {case_path}")
    solution = solve_case(load_case(case_path))
    print_report(solution)
    if print_path is not None:
        if solution.design is None:
            sys.exit("--print needs a [shaft_design] section in the case")
        print(f"Design print saved to {save_design_print(solution, print_path)}")
    plot_case(solution)


if __name__ == "__main__":
    main()
