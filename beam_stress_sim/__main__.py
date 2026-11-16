"""
Command line entry point.

    python -m beam_stress_sim                       -> runs DEFAULT_CASE
    python -m beam_stress_sim path/to/case.toml     -> runs that case
"""

import sys
from pathlib import Path

from .case import DEFAULT_CASE, load_case
from .solver import run_case


def main():
    case_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CASE
    if not case_path.is_file():
        sys.exit(f"Case file not found: {case_path}")
    run_case(load_case(case_path))


if __name__ == "__main__":
    main()
