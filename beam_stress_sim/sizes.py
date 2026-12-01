"""
Standard shaft sizes and tolerances: what a diameter is rounded up to, and
what limits a tolerance class puts on it.

Sizes come in two lists per standard: bearing bores (what bearings are made
in) and preferred diameters (bar stock / reamer / gear bore sizes, used for
gear seats and free sections).
"""

import re
from fractions import Fraction

from .units import INCH_TO_M

STANDARDS = ("inch", "metric")


def _inch_steps(*spans):
    """Fractions from (start, stop, step) spans, stop inclusive."""
    sizes = []
    for start, stop, step in spans:
        value = Fraction(start)
        while value <= Fraction(stop):
            sizes.append(value)
            value += Fraction(step)
    return tuple(sorted(set(sizes)))


# Inch-series ball bearing bores.
INCH_BEARING_BORES = (
    Fraction(1, 8), Fraction(3, 16), Fraction(1, 4), Fraction(5, 16), Fraction(3, 8), Fraction(1, 2),
    Fraction(5, 8), Fraction(3, 4), Fraction(7, 8), Fraction(1), Fraction(9, 8), Fraction(5, 4),
    Fraction(11, 8), Fraction(3, 2), Fraction(13, 8), Fraction(7, 4), Fraction(15, 8), Fraction(2),
    Fraction(9, 4), Fraction(5, 2), Fraction(11, 4), Fraction(3), Fraction(7, 2), Fraction(4),
)
# Preferred inch diameters: 1/16 steps to 1 in, 1/8 to 3 in, 1/4 to 6 in.
INCH_PREFERRED = _inch_steps(("1/8", 1, "1/16"), (1, 3, "1/8"), (3, 6, "1/4"))
# Metric bearing bores (mm): the 00-03 bore codes, then 5 mm steps.
METRIC_BEARING_BORES = (3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, *range(20, 115, 5), 120, 130, 140, 150)
# Preferred metric shaft diameters (mm).
METRIC_PREFERRED = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 25, 28, 30, 32, 35, 38, 40,
                    42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120, 130, 140, 150)


def size_list(fit, standard):
    """Standard diameters (m), ascending, for a fit ("bearing", "gear" or "free")."""
    if standard == "inch":
        sizes = INCH_BEARING_BORES if fit == "bearing" else INCH_PREFERRED
        return [float(s) * INCH_TO_M for s in sizes]
    sizes = METRIC_BEARING_BORES if fit == "bearing" else METRIC_PREFERRED
    return [s * 1e-3 for s in sizes]


def round_up_size(diameter, fit, standard):
    """Smallest standard diameter (m) that is at least `diameter`."""
    for size in size_list(fit, standard):
        if size >= diameter * (1 - 1e-9):
            return size
    # Past the end of the list: keep going in the list's coarsest step.
    step = 0.25 * INCH_TO_M if standard == "inch" else 0.010
    steps = -(-diameter * (1 - 1e-9) // step)
    return steps * step


def size_text(diameter, standard):
    """A standard diameter as drawing text: '1.2500' / '1 1/4' for inch, '25' for metric."""
    if standard == "inch":
        value = Fraction(diameter / INCH_TO_M).limit_denominator(64)
        whole, part = divmod(value, 1)
        fraction = " ".join(str(v) for v in (whole, part) if v) or "0"
        return f"{diameter / INCH_TO_M:.4f} ({fraction})" if part else f"{diameter / INCH_TO_M:.4f}"
    return f"{diameter * 1e3:g}"


# ---------------------------------------------------------------------------
# ISO 286 shaft tolerances, for nominal sizes up to 120 mm. Values in micrometres.
# ---------------------------------------------------------------------------
ISO_SIZE_LIMITS = (3, 6, 10, 18, 30, 50, 80, 120)   # upper end of each size range, mm
ISO_IT = {
    5: (4, 5, 6, 8, 9, 11, 13, 15),
    6: (6, 8, 9, 11, 13, 16, 19, 22),
    7: (10, 12, 15, 18, 21, 25, 30, 35),
}
# Fundamental deviation: the limit nearest zero. f, g, h give the upper
# deviation; k, m, n, p the lower.
ISO_UPPER = {
    "f": (-6, -10, -13, -16, -20, -25, -30, -36),
    "g": (-2, -4, -5, -6, -7, -9, -10, -12),
    "h": (0, 0, 0, 0, 0, 0, 0, 0),
}
ISO_LOWER = {
    "k": (0, 1, 1, 1, 2, 2, 2, 3),
    "m": (2, 4, 6, 7, 8, 9, 11, 13),
    "n": (4, 8, 10, 12, 15, 17, 20, 23),
    "p": (6, 12, 15, 18, 22, 26, 32, 37),
}
# j is tabulated by grade; js is symmetric.
ISO_J_LOWER = {
    5: (-2, -2, -2, -3, -4, -5, -7, -9),
    6: (-2, -2, -2, -3, -4, -5, -7, -9),
    7: (-4, -4, -5, -6, -8, -10, -12, -15),
}
_ISO_CLASS = re.compile(r"^(js|[fghjkmnp])([567])$")


def is_iso_class(text):
    return bool(_ISO_CLASS.match(str(text).strip()))


def iso_limits(diameter, tolerance_class):
    """(upper, lower) deviations in m for an ISO shaft tolerance class such as 'k6'."""
    match = _ISO_CLASS.match(str(tolerance_class).strip())
    if not match:
        raise ValueError(f"Unknown tolerance class '{tolerance_class}' (use f, g, h, js, j, k, m, n or p "
                         "with grade 5, 6 or 7, e.g. k6)")
    letter, grade = match.group(1), int(match.group(2))
    d_mm = diameter * 1e3
    if not 0 < d_mm <= ISO_SIZE_LIMITS[-1] * (1 + 1e-9):
        raise ValueError(f"ISO tolerance table covers diameters up to {ISO_SIZE_LIMITS[-1]} mm; "
                         f"give [upper, lower] limits for {d_mm:g} mm")
    row = next(i for i, limit in enumerate(ISO_SIZE_LIMITS) if d_mm <= limit * (1 + 1e-9))
    it = ISO_IT[grade][row]
    if letter == "js":
        upper, lower = it / 2, -it / 2
    elif letter == "j":
        lower = ISO_J_LOWER[grade][row]
        upper = lower + it
    elif letter in ISO_UPPER:
        upper = ISO_UPPER[letter][row]
        lower = upper - it
    else:
        lower = ISO_LOWER[letter][row]
        upper = lower + it
    return upper * 1e-6, lower * 1e-6
