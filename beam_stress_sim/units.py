"""Unit conversion for case inputs (to SI) and for reports and plots (from SI)."""

import numpy as np

# Multipliers to convert a gear's "power" value to watts, keyed by "power_unit".
POWER_UNITS = {
    "W":  1.0,
    "kW": 1e3,
    "MW": 1e6,
    "hp": 745.69987,   # mechanical / imperial horsepower
    "PS": 735.49875,   # metric horsepower
}
# Multipliers from case input units to SI. Imperial density is mass density,
# in lbm/in^3, not weight density. Angles (deg), speed (RPM), Poisson's ratio
# and factor of safety have the same conventions in both systems.
INCH_TO_M = 0.0254
LBM_TO_KG = 0.45359237
LBF_TO_N = LBM_TO_KG * 9.80665
INPUT_UNITS = {
    "SI": {
        "length": 1.0, "force": 1.0, "moment": 1.0,
        "stress": 1.0, "density": 1.0, "power_unit": "W",
    },
    "Imperial": {
        "length": INCH_TO_M,
        "force": LBF_TO_N,
        "moment": LBF_TO_N * INCH_TO_M,
        "stress": LBF_TO_N / INCH_TO_M**2,
        "density": LBM_TO_KG / INCH_TO_M**3,
        "power_unit": "hp",
    },
}


def format_number(value):
    """Compact terminal numbers without hiding small, nonzero results."""
    value = float(value)
    if np.isnan(value):
        return "n/a"
    if np.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == 0:
        return "0"
    if abs(value) < 0.01 or abs(value) >= 1e7:
        return f"{value:.4e}"
    decimals = max(0, min(4, 5 - int(np.floor(np.log10(abs(value))))))
    formatted = f"{value:,.{decimals}f}"
    return formatted.rstrip("0").rstrip(".") if decimals else formatted


class ReportUnits:
    """Convert SI results only for display; never mutate solver data."""

    def __init__(self, system="SI"):
        units = INPUT_UNITS[system]
        imperial = system == "Imperial"
        self.scales = {
            "length": units["length"],
            "diameter": units["length"] if imperial else 0.001,
            "deflection": units["length"] if imperial else 0.001,
            "force": units["force"],
            "moment": units["moment"],
            "stress": units["stress"] if imperial else 1e6,
            "power": POWER_UNITS[units["power_unit"]],
            "angle": 1.0, "slope": 1.0, "ratio": 1.0,
        }
        self.labels = {
            "length": "in" if imperial else "m",
            "diameter": "in" if imperial else "mm",
            "deflection": "in" if imperial else "mm",
            "force": "lbf" if imperial else "N",
            "moment": "lbf*in" if imperial else "N*m",
            "stress": "psi" if imperial else "MPa",
            "power": units["power_unit"],
            "angle": "deg", "slope": "rad", "ratio": "-",
        }

    def number(self, value, quantity):
        return format_number(value / self.scales[quantity])

    def row(self, name, value, quantity):
        return (name, self.number(value, quantity), self.labels[quantity])
