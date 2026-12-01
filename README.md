# beam-stress-sim

Stress analysis and design of a round, stepped shaft or beam, following Shigley's
*Mechanical Engineering Design*: support reactions, internal loads, deflection, static
stress, infinite-life fatigue, bearing selection, key sizing and AGMA gear rating. It can
also size the shaft itself (standard diameters, fits and tolerances) and draw it as a
design print.

A case is one TOML file. The solver works in SI and reports in the case's unit system
(SI or Imperial). Running a case prints a report in the terminal and then shows the plots.

This is the solver behind the ME341 paper *Powertrain Gearbox Design for Zero Turn Mowers*.
The paper, its case files and the solver output it quotes are in [`ME341/`](ME341/); see
[Reproducing the ME341 paper](#reproducing-the-me341-paper).

## Contents

- [Install](#install)
- [Run it](#run-it)
- [Command line options](#command-line-options)
- [Writing your own case](#writing-your-own-case)
- [Reproducing the ME341 paper](#reproducing-the-me341-paper)
- [Notebook](#notebook)
- [Use from Python](#use-from-python)
- [How the solver is laid out](#how-the-solver-is-laid-out)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Limits of the model](#limits-of-the-model)

## Install

You need **Python 3.11 or newer** (the case files are read with the standard library's
`tomllib`, which arrived in 3.11) and git. The only dependencies are numpy and matplotlib.
Check your Python first:

```bash
python --version
```

If that prints a version below 3.11, or the command is not found, install Python from
[python.org](https://www.python.org/downloads/). On Windows `py --version` may work where
`python` does not; on macOS and Linux the command is usually `python3`. Use whichever
works in place of `python` in step 2 only. Once the virtual environment is active,
`python` is always the right one.

**1. Get the code**

```bash
git clone https://github.com/THESLIPERYTROUT/beam-stress-sim.git
```

```bash
cd beam-stress-sim
```

Every command below is run from this folder, the repo root.

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate it**

Windows, PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Windows, Command Prompt:

```bat
.venv\Scripts\activate.bat
```

macOS or Linux:

```bash
source .venv/bin/activate
```

The prompt now starts with `(.venv)`. Activate it again in every new terminal.

**4. Install the solver and its dependencies**

```bash
python -m pip install -e .
```

Keep the `-e` (editable install). It runs the code straight from this folder, which is
where the solver looks for the example `cases/`.

**5. Check that it works**

```bash
python -m unittest
```

This takes about 15 seconds and should end with `OK`. It also re-runs every case from
the paper and compares the output with the stored reports.

## Run it

```bash
python -m beam_stress_sim
```

With no argument this runs `cases/gear_shaft_stepped_shaft.toml`. It prints the report,
then opens the plot windows one group at a time: close a window to get the next one. The
program ends when the last window is closed.

Run any other case by giving its path:

```bash
python -m beam_stress_sim cases/hanger_bar.toml
```

The example cases:

| Case | What it is |
|---|---|
| `cases/gear_shaft_stepped_shaft.toml` | Stepped gear shaft with every optional section; the documented example of every setting (Imperial) |
| `cases/gear_shaft_AISI1020.toml` | Uniform 0.5 in gear shaft, AISI 1020 steel |
| `cases/gear_shaft_cast_iron.toml` | The same shaft in ASTM A48 class 30 cast iron |
| `cases/hanger_bar.toml` | Small bar on a fixed support, in SI units |
| `cases/pully_shaft.toml` | Pulley shaft on two bearings, entered as point loads and moments |

## Command line options

```text
python -m beam_stress_sim [case.toml] [--no-plots] [--save-plots DIR] [--print FILE]
```

| Option | What it does |
|---|---|
| `--no-plots` | Print the report only, open no windows |
| `--save-plots DIR` | Save every figure as a PNG in `DIR` instead of opening windows |
| `--print FILE` | Also save the design print; the extension picks the format (`.pdf`, `.png`, `.svg`). The case needs a `[shaft_design]` section |
| `-h`, `--help` | Show the options |

Save the report to a file:

```bash
python -m beam_stress_sim cases/hanger_bar.toml --no-plots > report.txt
```

Save all the figures and the design print:

```bash
python -m beam_stress_sim cases/gear_shaft_stepped_shaft.toml --save-plots figures --print shaft.pdf
```

The figures are named `design_print`, `preview`, `loads`, `deflection`, `mohr`,
`static_envelope`, `section`, `fatigue_fos` and `fatigue_diagram`. The fatigue figures
need a `[fatigue]` section and the design print a `[shaft_design]` section.

After the install, `beam-stress-sim` is also available as a command and takes the same
arguments as `python -m beam_stress_sim`.

## Writing your own case

Copy `cases/gear_shaft_stepped_shaft.toml` and edit it. Every setting is commented there.
A case always has units, the beam, its material, `[[geometry]]` segments, `[[supports]]`
and `[[loads]]`. These sections are optional, and each one turns on a stage:

| Section | Adds |
|---|---|
| `[fatigue]` | Marin factors, stress concentration at shoulders, fatigue factor of safety and required diameters |
| `[bearings]` | Minimum catalog C10 at each bearing for a design life and reliability |
| `[keys]` | Standard key and required key length at each gear |
| `[gears]` | AGMA bending and contact rating of spur and helical gears, recommended face width |
| `[shaft_design]` | Sizes the shaft and produces the design print (below) |

### Designing the shaft

With a `[shaft_design]` section the `[[geometry]]` diameters are only a starting layout.
The solver finds the diameter each section needs, rounds it up to a standard size (bearing
seats to bearing bores, the rest to preferred diameters), keeps every shoulder of the
layout, and repeats until nothing has to grow. Bearings, keys and gears are then worked
out on that as-designed shaft. Without the section, the geometry is analyzed exactly as
written.

## Reproducing the ME341 paper

**Paper:** *Powertrain Gearbox Design for Zero Turn Mowers*, by Sirena Stoddard, Chapin
Turkel, Daniel Sabogal and Zachary Sprouse (White Tundra LLC and GMU CEC), written for
ME341. It analyzes the countershaft of a zero-turn mower gearbox, finds why the existing
shaft fails, and redesigns the shaft, bearings and gears with this solver.

Everything is in [`ME341/`](ME341/):

| Path | Contents |
|---|---|
| `ME341/main.pdf` | The paper |
| `ME341/main.tex`, `ME341/figures/` | Its LaTeX source and figures |
| `ME341/solver_runs/*.toml` | The case files behind the paper's tables |
| `ME341/solver_runs/*.txt` | The solver report for each case, as quoted in the paper and its appendix |
| `ME341/solver_runs/redesign_v0_print.pdf` | The design print of the redesigned shaft |
| `ME341/reproduce.py` | Re-runs every case and compares it with the stored report |

### Check everything at once

After the [install](#install), from the repo root:

```bash
python ME341/reproduce.py
```

It solves all eight cases and compares each report, line by line, with the stored one.
The expected output ends with:

```text
8 of 8 reports match the stored output.
```

A case that no longer matches is listed as `DIFFERS` with the changed lines, and the
script exits with code 1. The only line not compared is `Case :`, which just records the
path the case was run from.

To also regenerate the figures and design prints of every case:

```bash
python ME341/reproduce.py --figures ME341/out
```

Each case gets its own folder under `ME341/out/`, which git ignores.

### Case by case

Each row is one solver run. Run the command and compare with the stored report, or with
the table in the paper.

| In the paper | Case file | Stored report |
|---|---|---|
| Uniform 0.5 in shaft, AISI 1020: stress and FOS comparison table, static envelope, FOS and fatigue figures | `cases/gear_shaft_AISI1020.toml` | `ME341/solver_runs/report_aisi1020.txt` |
| Uniform 0.5 in shaft, A48 cast iron: the same table and figures | `cases/gear_shaft_cast_iron.toml` | `ME341/solver_runs/report_castiron.txt` |
| Stepped Geometry Analysis: stress concentration, uniform vs. stepped, and required diameter tables | `ME341/solver_runs/stepped_asbuilt.toml` | `ME341/solver_runs/report_stepped_asbuilt.txt` |
| Redesign: redesigned sections, bearing C10 and first-pass gear rating tables, design print | `ME341/solver_runs/redesign_v0.toml` | `ME341/solver_runs/redesign_v0.txt` |
| Gear 4 design options table, option A (4 teeth/in, 240 HB) | `ME341/solver_runs/option_A_pd4.toml` | `ME341/solver_runs/option_A_pd4.txt` |
| Option B (300 HB) | `ME341/solver_runs/option_B_pd4_300HB.toml` | `ME341/solver_runs/option_B_pd4_300HB.txt` |
| Option C (carburized) | `ME341/solver_runs/option_C_pd4_carburized.toml` | `ME341/solver_runs/option_C_pd4_carburized.txt` |
| Option D (300 HB, 3,000 h life) | `ME341/solver_runs/option_D_pd4_300HB_3000h.toml` | `ME341/solver_runs/option_D_pd4_300HB_3000h.txt` |

`ME341/solver_runs/report_redesign_v0.txt` is the same report as `redesign_v0.txt`, as
printed in the appendix.

One run, report only:

```bash
python -m beam_stress_sim ME341/solver_runs/redesign_v0.toml --no-plots
```

The same run with its figures and the design print:

```bash
python -m beam_stress_sim ME341/solver_runs/redesign_v0.toml --save-plots ME341/out/redesign_v0 --print ME341/out/redesign_v0/design_print.pdf
```

The solver figures in the paper correspond to these PNGs: `static_envelope.png` for the
static failure envelopes, `fatigue_fos.png` for the factor of safety along the shaft,
`fatigue_diagram.png` for the fatigue diagrams, `loads.png` and `deflection.png` for the
loading and deflection plots, `section.png` for the stress heatmap, and
`design_print.png` for the design print. Some figures in the paper were made with
earlier versions of the solver, so their styling may differ from what you get now.

### Version

The paper's results were produced with commit `8ac7d8e`. The solver's numbers have not
changed since; `python -m unittest` fails if a later change alters any of the eight
reports. To run the exact code the paper used:

```bash
git checkout 8ac7d8e
```

At that commit there is no `--no-plots` option and no `ME341/` folder, so copy the case
files out first and close each plot window as it appears. Return with `git checkout main`.

### Rebuilding the PDF

Only needed if you edit the paper. With a LaTeX distribution installed, from `ME341/`:

```bash
pdflatex main.tex
```

Run it twice so the cross-references resolve.

## Notebook

A [marimo](https://marimo.io) notebook walks through the same results stage by stage,
with the equations. Install marimo once:

```bash
python -m pip install -e ".[notebook]"
```

Then open the notebook in your browser:

```bash
python -m marimo edit notebooks/walkthrough.py
```

## Use from Python

```python
import beam_stress_sim as sim

case = sim.load_case("cases/hanger_bar.toml")
solution = sim.solve_case(case)        # a Solution: stations, loads, stresses, ...
sim.print_report(solution)
sim.plot_case(solution)                # or sim.save_figures(solution, "figures")
```

`solution` holds every result in SI: `solution.x`, `solution.results`, `solution.stresses`,
`solution.fatigue`, `solution.bearings`, `solution.keys`, `solution.gears` and
`solution.design`. The optional ones are `None` when the case has no such section.

## How the solver is laid out

Each stage is one module in `beam_stress_sim/`, and `solver.py` calls them in order.
Reading `analyze_case` and `solve_case` in `solver.py` top to bottom is the quickest way in.

| Stage | Module | What it does |
|---|---|---|
| Input | `case.py` | Reads the TOML case, converts every input to SI, validates it |
| | `units.py` | Unit conversion tables, number formatting, `ReportUnits` for display |
| | `geometry.py` | Section properties (I, J, A, c), station layout, segment lookup |
| 1 | `loads.py` | Turns gears into forces and couples on the shaft centerline |
| 2 | `reactions.py` | Support reactions from global equilibrium, and the equilibrium check |
| 3 | `internal_loads.py` | Shear, bending, torsion and axial load by singularity functions |
| 4 | `deflection.py` | Slope and deflection by integrating curvature twice |
| 5 | `stress.py` | Nominal and principal stresses, MSST factor of safety, static sizing |
| 6 | `fatigue.py` | Marin factors, stress concentration, fatigue criteria, fatigue sizing |
| 7 | `bearings.py` | Minimum catalog C10 at each bearing support |
| 8 | `keys.py` | Standard key and required key length at each gear |
| 9 | `gears.py` | AGMA bending and contact rating of spur and helical gears, face width |
| Design | `shaft_design.py` | Sizes the shaft: classifies sections, rounds to standard sizes, re-analyzes |
| | `sizes.py` | Bearing bores, preferred diameters and ISO tolerance classes |
| Output | `report.py` | The terminal report |
| | `plots/` | One module per group of figures: preview, diagrams, section, fatigue, print |
| | `solver.py` | `analyze_case`, `solve_case`, `plot_case`, `save_figures`, `run_case` and the `Solution` they pass around |
| | `__main__.py` | The command line |

Stages 6 to 9 only run when the case has a `[fatigue]`, `[bearings]`, `[keys]` or `[gears]` section.

## Tests

```bash
python -m unittest
```

Run from the repo root. The tests are split the same way as the solver, under `tests/`.
One file on its own:

```bash
python -m unittest tests.test_gears
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'tomllib'` | Python is older than 3.11. Install 3.11 or newer and recreate `.venv` with it |
| `No module named beam_stress_sim` | The virtual environment is not active, or step 4 of the install was skipped. Activate `.venv` and run `python -m pip install -e .` |
| `No module named numpy` or `matplotlib` | Same as above |
| `Case file not found: ...` | The path is relative to the folder you are in. Run from the repo root, or give the full path |
| PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again, or skip activation and call `.venv\Scripts\python` in place of `python` |
| The program seems to hang after the report | A plot window is open, possibly behind other windows. Close it to continue, or use `--no-plots` |
| No plot windows appear, or `FigureCanvasAgg is non-interactive` | No display or GUI toolkit is available (remote shell, WSL, some Linux installs). Use `--save-plots DIR`; on Linux, installing `python3-tk` restores the windows |
| `python -m unittest` reports `Ran 0 tests` | It was run from the wrong folder. `cd` to the repo root |
| `No module named marimo` | Run `python -m pip install -e ".[notebook]"` |
| `ME341/reproduce.py` prints `DIFFERS` | The solver or a case file was changed. `git status` and `git diff` show what; `git stash` puts the changes aside |

## Limits of the model

These are worth knowing before trusting a result:

- The beam is a round shaft on statically determinate supports, analyzed statically;
  fatigue is infinite life only.
- Bearings are rated on radial load. A thrust load is reported but not combined into an
  equivalent load (no X and Y factors).
- Keyseats are sized, but their stress concentration is not fed back into the shaft's
  fatigue check.
- Gears are spur or helical. Only the gears on the shaft are rated, not their mates. The
  bending geometry factor J is estimated from a table for 20 degree teeth unless the case
  gives it.
- The tables of standard sizes, ISO tolerance classes and key sizes in `sizes.py` and
  `keys.py` cover common sizes only. Check a critical dimension against the standard or
  the supplier's catalog.
- The shaft design does not check assembly order or hub length.
