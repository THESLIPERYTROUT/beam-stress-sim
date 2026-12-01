# ME341 final report

*Powertrain Gearbox Design for Zero Turn Mowers*, by Sirena Stoddard, Chapin Turkel,
Daniel Sabogal and Zachary Sprouse (White Tundra LLC and GMU CEC).

| Path | Contents |
|---|---|
| `main.pdf` | The paper |
| `main.tex`, `figures/` | Its LaTeX source and figures |
| `solver_runs/*.toml` | The case files behind the paper's tables |
| `solver_runs/*.txt` | The solver report for each case, as quoted in the paper |
| `solver_runs/redesign_v0_print.pdf` | The design print of the redesigned shaft |
| `reproduce.py` | Re-runs every case and compares it with the stored report |

To reproduce the results, install the solver as described in the
[main README](../README.md#install), then from the repo root:

```bash
python ME341/reproduce.py
```

The [main README](../README.md#reproducing-the-me341-paper) maps each table and figure of
the paper to its case file and explains the options.
