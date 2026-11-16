"""
Stage 8 - parallel keys for the gears (Shigley sec. 7-7).

Each gear gets the standard key for its shaft diameter, then the key length
needed to carry the gear's torque in shear and in crushing (bearing):

    F = T / (d / 2)                       force at the shaft surface
    L_shear = F n / (w Ssy)               Ssy = 0.577 Sy (distortion energy)
    L_crush = F n / (h_eng Sy)            h_eng = key height engaged in one part

Crushing uses the weaker of the key and shaft yield strengths.
"""

from fractions import Fraction as F

from .geometry import section_at
from .loads import GEAR_TYPES
from .units import INCH_TO_M

KEY_TYPES = ("square", "rectangular")
KEY_STANDARDS = ("inch", "metric")
# Keys longer than this multiple of the shaft diameter twist along their length
# and stop sharing load evenly (Shigley sec. 7-7).
DEFAULT_MAX_LENGTH_RATIO = 1.5

# Inch keys, Shigley Table 7-6: shaft diameter over / to (inclusive), width w,
# then height h for rectangular and for square keys. Keyseat depth is h / 2.
# The smallest size has no separate rectangular key.
INCH_KEYS = (
    (F(5, 16), F(7, 16), F(3, 32), F(3, 32), F(3, 32)),
    (F(7, 16), F(9, 16), F(1, 8),  F(3, 32), F(1, 8)),
    (F(9, 16), F(7, 8),  F(3, 16), F(1, 8),  F(3, 16)),
    (F(7, 8),  F(5, 4),  F(1, 4),  F(3, 16), F(1, 4)),
    (F(5, 4),  F(11, 8), F(5, 16), F(1, 4),  F(5, 16)),
    (F(11, 8), F(7, 4),  F(3, 8),  F(1, 4),  F(3, 8)),
    (F(7, 4),  F(9, 4),  F(1, 2),  F(3, 8),  F(1, 2)),
    (F(9, 4),  F(11, 4), F(5, 8),  F(7, 16), F(5, 8)),
    (F(11, 4), F(13, 4), F(3, 4),  F(1, 2),  F(3, 4)),
)
# Metric keys, DIN 6885 / ISO 773: shaft diameter over / to (inclusive) in mm,
# width b, height h, shaft keyseat depth t1. One size per diameter range:
# square up to 6 x 6, rectangular above.
METRIC_KEYS = (
    (6, 8, 2, 2, 1.2), (8, 10, 3, 3, 1.8), (10, 12, 4, 4, 2.5), (12, 17, 5, 5, 3.0),
    (17, 22, 6, 6, 3.5), (22, 30, 8, 7, 4.0), (30, 38, 10, 8, 5.0), (38, 44, 12, 8, 5.0),
    (44, 50, 14, 9, 5.5), (50, 58, 16, 10, 6.0), (58, 65, 18, 11, 7.0), (65, 75, 20, 12, 7.5),
    (75, 85, 22, 14, 9.0), (85, 95, 25, 14, 9.0), (95, 110, 28, 16, 10.0),
)


def _inch_text(value):
    """A fraction of an inch as shop text: 3/8, 1/2, 1 1/4."""
    whole, part = divmod(value, 1)
    return " ".join(str(v) for v in (whole, part) if v) or "0"


def standard_key(diameter, key_type="square", standard="inch"):
    """
    The standard parallel key for a shaft diameter (m), or None when the
    diameter is outside the table. Dimensions are returned in m.
    """
    if standard == "inch":
        d = diameter / INCH_TO_M
        for low, high, w, h_rect, h_square in INCH_KEYS:
            # The tolerance keeps a diameter that is exactly a table limit in the lower row.
            if low < d <= float(high) * (1 + 1e-9):
                h = h_square if key_type == "square" else h_rect
                return {
                    "width": float(w) * INCH_TO_M, "height": float(h) * INCH_TO_M,
                    "seat_depth": float(h) / 2 * INCH_TO_M,
                    "designation": f"{_inch_text(w)} x {_inch_text(h)} in",
                }
        return None
    d = diameter * 1e3
    for low, high, b, h, t1 in METRIC_KEYS:
        if low < d <= high * (1 + 1e-9):
            return {"width": b * 1e-3, "height": h * 1e-3, "seat_depth": t1 * 1e-3,
                    "designation": f"{b} x {h} mm"}
    return None


def required_key_length(torque, diameter, key, key_yield, shaft_yield, factor_of_safety):
    """Key length (m) needed in shear and in crushing for a torque (N*m) on a shaft diameter (m)."""
    force = abs(torque) / (diameter / 2)
    # The key bears on the shaft keyseat and on the hub keyway; the shallower one governs.
    engaged = min(key["seat_depth"], key["height"] - key["seat_depth"])
    shear = force * factor_of_safety / (key["width"] * 0.577 * key_yield)
    crushing = force * factor_of_safety / (engaged * min(key_yield, shaft_yield))
    return {"force": force, "L_shear": shear, "L_crushing": crushing,
            "L_required": max(shear, crushing)}


def compute_keys(case, all_loads):
    """Standard key and required key length at every gear, from the solved loads."""
    settings = case["keys"]
    rows = []
    for load in all_loads:
        if load["type"] not in GEAR_TYPES:
            continue
        diameter = section_at(load["position"], case["geometry"])["diameter"]
        torque = abs(load["moment"][0])
        row = {"position": load["position"], "gear": load["type"], "diameter": diameter,
               "torque": torque, "L_max": settings["max_length_ratio"] * diameter,
               "key": standard_key(diameter, settings["type"], settings["standard"])}
        if row["key"] is None:
            row["status"] = "no standard key"
        else:
            row.update(required_key_length(torque, diameter, row["key"], settings["yield_strength"],
                                           case["yield_strength"], settings["factor_of_safety"]))
            row["status"] = "ok" if row["L_required"] <= row["L_max"] else "TOO LONG"
        rows.append(row)
    return {"keys": rows}
