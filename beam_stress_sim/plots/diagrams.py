"""Internal load, slope and deflection diagrams along the shaft."""

import matplotlib.pyplot as plt

from ..units import ReportUnits


def plot_diagrams(x_arr, results, critical_x, unit_system="SI"):
    units = ReportUnits(unit_system)
    x_plot = x_arr / units.scales["length"]
    critical_plot = critical_x / units.scales["length"]
    groups = [
        ((3, 2), (16, 10), "steelblue", [
            ("V_y", "Shear V_y", "force"), ("V_z", "Shear V_z", "force"),
            ("M_y", "Bending M_y", "moment"), ("M_z", "Bending M_z", "moment"),
            ("T", "Torsion T", "moment"), ("N", "Axial N", "force"),
        ]),
        ((2, 2), (14, 8), "darkorange", [
            ("theta_y", "Slope theta_y", "slope"), ("theta_z", "Slope theta_z", "slope"),
            ("delta_y", "Deflection delta_y", "deflection"),
            ("delta_z", "Deflection delta_z", "deflection"),
        ]),
    ]
    for shape, size, color, diagrams in groups:
        fig, axes = plt.subplots(*shape, figsize=size)
        for ax, (key, title, quantity) in zip(axes.flat, diagrams):
            values = results[key] / units.scales[quantity]
            ax.plot(x_plot, values, color=color, linewidth=1.5)
            ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
            ax.axvline(critical_plot, color="red", linewidth=1, linestyle="--", label="critical section")
            ax.fill_between(x_plot, values, alpha=0.15, color=color)
            ax.set_title(f"{title} ({units.labels[quantity]})")
            ax.set_xlabel(f"x ({units.labels['length']})")
            ax.set_ylabel(units.labels[quantity])
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
