# beam-stress-sim

Stress analysis of a round, stepped shaft or beam: support reactions, internal loads,
deflection, static stress, infinite-life fatigue, bearing selection, key sizing and gear rating. It can also
size the shaft itself: standard diameters, fits and tolerances, drawn as a design print. A case is one
TOML file; the solver works in SI and reports in the case's unit system (SI or Imperial).

## Run it

```bash
python -m beam_stress_sim
```

```bash
python -m beam_stress_sim cases/hanger_bar.toml
```

With no argument it runs `cases/gear_shaft_stepped_shaft.toml`, which is also the
documented example of every case-file setting. It prints the report, then shows the plots.

The notebook walks through the same results stage by stage, with the equations:

```bash
marimo edit notebooks/walkthrough.py
```

Needs Python 3.11+, numpy and matplotlib (and marimo for the notebook).

## How the solver is laid out

Each stage is one module in `beam_stress_sim/`, and `solver.py` calls them in order.
Reading `solve_case` in `solver.py` top to bottom is the quickest way in.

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
| | `plots/` | One module per group of figures: preview, diagrams, section, fatigue |
| | `solver.py` | `solve_case`, `plot_case`, `run_case` and the `Solution` they pass around |

Stages 6 to 9 only run when the case has a `[fatigue]`, `[bearings]`, `[keys]` or `[gears]` section.

## Designing the shaft

With a `[shaft_design]` section the `[[geometry]]` diameters are only a starting layout. The
solver finds the diameter each section needs, rounds it up to a standard size (bearing seats
to bearing bores, the rest to preferred diameters), keeps every shoulder of the layout, and
repeats until nothing has to grow. Bearings, keys and gears are then worked out on that
as-designed shaft. Save its drawing with:

```bash
python -m beam_stress_sim cases/gear_shaft_stepped_shaft.toml --print shaft.pdf
```

Without the section, the geometry is analyzed exactly as written.

From Python:

```python
import beam_stress_sim as sim

case = sim.load_case("cases/hanger_bar.toml")
solution = sim.solve_case(case)      # a Solution: stations, loads, stresses, ...
sim.print_report(solution)
sim.plot_case(solution)
```

## Tests

```bash
python -m unittest
```

Run from the repo root. The tests are split the same way as the solver, under `tests/`.
