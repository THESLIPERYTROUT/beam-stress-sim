"""Read a TOML case file, convert every dimensional input to SI and validate it."""

import tomllib
from pathlib import Path

import numpy as np

from .units import INPUT_UNITS, POWER_UNITS
from .loads import MESH_DIRECTIONS
from .fatigue import FATIGUE_CRITERIA, SURFACE_FINISH
from .bearings import BEARING_DEFAULTS, BEARING_EXPONENTS
from .keys import DEFAULT_MAX_LENGTH_RATIO, KEY_STANDARDS, KEY_TYPES

# Case files shipped with the repo, next to the package.
CASES_DIR = Path(__file__).resolve().parent.parent / "cases"
DEFAULT_CASE = CASES_DIR / "gear_shaft_stepped_shaft.toml"

FATIGUE_KEYS = {"criterion", "surface_finish", "reliability", "temperature",
                "endurance_limit", "torque_alternating_fraction"}
BEARING_KEYS = {"design_life", "speed", "reliability", "application_factor", "type",
                *BEARING_DEFAULTS}
KEY_KEYS = {"type", "standard", "yield_strength", "factor_of_safety", "max_length_ratio"}


def _require(table, key, section):
    if key not in table:
        raise KeyError(f"Config section [{section}] is missing required key '{key}'")
    return table[key]


def load_fatigue_settings(table, unit_system, ultimate_strength):
    """Validate the optional [fatigue] section; stresses to SI, temperature to deg F."""
    if not isinstance(table, dict):
        raise ValueError("Use a [fatigue] table for fatigue settings")
    unknown = set(table) - FATIGUE_KEYS
    if unknown:
        raise KeyError(f"[fatigue] has unknown key(s): {', '.join(sorted(unknown))} "
                       f"(expected {', '.join(sorted(FATIGUE_KEYS))})")
    if ultimate_strength is None:
        raise KeyError("[fatigue] requires [material] ultimate_strength")

    criterion = str(table.get("criterion", "goodman")).strip().casefold()
    if criterion not in FATIGUE_CRITERIA:
        raise ValueError(f"[fatigue] criterion must be one of {', '.join(FATIGUE_CRITERIA)}")
    finish = str(table.get("surface_finish", "machined")).strip().casefold()
    if finish not in SURFACE_FINISH:
        raise ValueError(f"[fatigue] surface_finish must be one of {', '.join(SURFACE_FINISH)}")
    reliability = float(table.get("reliability", 0.5))
    if not 0.5 <= reliability < 1:
        raise ValueError("[fatigue] reliability must be in [0.5, 1)")

    temperature = table.get("temperature")
    temperature_f = None
    if temperature is not None:
        temperature = float(temperature)
        temperature_f = temperature if unit_system == "Imperial" else temperature * 9 / 5 + 32
        if not temperature_f <= 1000:
            raise ValueError("[fatigue] temperature must be at most 1000 F / 538 C "
                             "(limit of the Marin temperature factor fit)")

    endurance_limit = None
    if "endurance_limit" in table:
        endurance_limit = float(table["endurance_limit"]) * INPUT_UNITS[unit_system]["stress"]
        if not endurance_limit > 0:
            raise ValueError("[fatigue] endurance_limit must be positive")

    torque_fraction = float(table.get("torque_alternating_fraction", 0.0))
    if not torque_fraction >= 0:
        raise ValueError("[fatigue] torque_alternating_fraction must be nonnegative")

    return {
        "criterion": criterion,
        "surface_finish": finish,
        "reliability": reliability,
        "temperature": temperature,      # as written, deg F (Imperial) or deg C (SI)
        "temperature_f": temperature_f,
        "endurance_limit": endurance_limit,
        "torque_alternating_fraction": torque_fraction,
    }


def load_bearing_settings(table, loads):
    """Validate the optional [bearings] section (all values are unit-system independent)."""
    if not isinstance(table, dict):
        raise ValueError("Use a [bearings] table for bearing settings")
    unknown = set(table) - BEARING_KEYS
    if unknown:
        raise KeyError(f"[bearings] has unknown key(s): {', '.join(sorted(unknown))} "
                       f"(expected {', '.join(sorted(BEARING_KEYS))})")

    design_life = float(_require(table, "design_life", "bearings"))
    if not (np.isfinite(design_life) and design_life > 0):
        raise ValueError("[bearings] design_life must be positive (hours)")
    if "speed" in table:
        speed = float(table["speed"])
    else:
        driving = next((load for load in loads if load["type"] == "driving gear"), None)
        if driving is None:
            raise KeyError("[bearings] needs speed (RPM) when the case has no driving gear")
        speed = driving["speed"]
    if not (np.isfinite(speed) and speed > 0):
        raise ValueError("[bearings] speed must be positive (RPM)")
    reliability = float(table.get("reliability", 0.90))
    if not 0 < reliability < 1:
        raise ValueError("[bearings] reliability must be between 0 and 1")
    application_factor = float(table.get("application_factor", 1.0))
    if not application_factor > 0:
        raise ValueError("[bearings] application_factor must be positive")
    bearing_type = str(table.get("type", "ball")).strip().casefold()
    if bearing_type not in BEARING_EXPONENTS:
        raise ValueError(f"[bearings] type must be one of {', '.join(BEARING_EXPONENTS)}")

    values = {key: float(table.get(key, default)) for key, default in BEARING_DEFAULTS.items()}
    if not values["rating_life"] > 0:
        raise ValueError("[bearings] rating_life must be positive (revolutions)")
    if not values["weibull_x0"] >= 0:
        raise ValueError("[bearings] weibull_x0 must be nonnegative")
    if not values["weibull_theta"] > values["weibull_x0"]:
        raise ValueError("[bearings] weibull_theta must be greater than weibull_x0")
    if not values["weibull_b"] > 0:
        raise ValueError("[bearings] weibull_b must be positive")

    return {
        "design_life": design_life,    # hours
        "speed": speed,                # RPM
        "reliability": reliability,    # per bearing
        "application_factor": application_factor,
        "type": bearing_type,
        **values,
    }


def load_key_settings(table, unit_system, yield_strength, target_fos):
    """Validate the optional [keys] section; the key yield strength is converted to SI."""
    if not isinstance(table, dict):
        raise ValueError("Use a [keys] table for key settings")
    unknown = set(table) - KEY_KEYS
    if unknown:
        raise KeyError(f"[keys] has unknown key(s): {', '.join(sorted(unknown))} "
                       f"(expected {', '.join(sorted(KEY_KEYS))})")
    key_type = str(table.get("type", "square")).strip().casefold()
    if key_type not in KEY_TYPES:
        raise ValueError(f"[keys] type must be one of {', '.join(KEY_TYPES)}")
    standard = str(table.get("standard", "inch" if unit_system == "Imperial" else "metric")).strip().casefold()
    if standard not in KEY_STANDARDS:
        raise ValueError(f"[keys] standard must be one of {', '.join(KEY_STANDARDS)}")
    # Key stock defaults to the shaft material and the case's design factor of safety.
    key_yield = yield_strength
    if "yield_strength" in table:
        key_yield = float(table["yield_strength"]) * INPUT_UNITS[unit_system]["stress"]
    if not key_yield > 0:
        raise ValueError("[keys] yield_strength must be positive")
    factor_of_safety = float(table.get("factor_of_safety", target_fos))
    if not factor_of_safety > 0:
        raise ValueError("[keys] factor_of_safety must be positive")
    max_length_ratio = float(table.get("max_length_ratio", DEFAULT_MAX_LENGTH_RATIO))
    if not max_length_ratio > 0:
        raise ValueError("[keys] max_length_ratio must be positive")
    return {"type": key_type, "standard": standard, "yield_strength": key_yield,
            "factor_of_safety": factor_of_safety, "max_length_ratio": max_length_ratio}


def load_case(path):
    """Read a TOML case file, convert all dimensional inputs to SI, and validate."""
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    units_config = raw.get("units", {})
    if not isinstance(units_config, dict):
        raise ValueError('Use [units] with system = "SI" or "Imperial"')
    system_input = str(units_config.get("system", "SI")).strip().casefold()
    unit_system = {"si": "SI", "imperial": "Imperial"}.get(system_input)
    if unit_system is None:
        raise ValueError('[units] system must be "SI" or "Imperial"')
    units = INPUT_UNITS[unit_system]

    for section in ("beam", "material", "supports", "geometry", "loads"):
        if section not in raw:
            raise KeyError(f"Config file {path} is missing required section [{section}]")

    beam = raw["beam"]
    length = float(_require(beam, "length", "beam")) * units["length"]
    mesh_density_factor = float(_require(beam, "mesh_density_factor", "beam")) * units["length"]
    if length <= 0 or mesh_density_factor <= 0:
        raise ValueError("[beam] length and mesh_density_factor must be positive")

    material = raw["material"]
    material_properties = {
        "young_modulus": float(_require(material, "young_modulus", "material")) * units["stress"],
        "poisson_ratio": float(material.get("poisson_ratio", 0.3)),
        "density":       float(material["density"]) * units["density"] if "density" in material else 7850.0,
    }
    yield_strength = float(_require(material, "yield_strength", "material")) * units["stress"]
    ultimate_strength = None
    if "ultimate_strength" in material:
        ultimate_strength = float(material["ultimate_strength"]) * units["stress"]
        if not ultimate_strength >= yield_strength:
            raise ValueError("[material] ultimate_strength must be at least yield_strength")

    design = raw.get("design", {})
    target_fos = design.get("target_factor_of_safety", 2)

    fatigue = None
    if "fatigue" in raw:
        fatigue = load_fatigue_settings(raw["fatigue"], unit_system, ultimate_strength)

    supports = [dict(s) for s in raw["supports"]]
    for s in supports:
        s["position"] = float(_require(s, "position", "supports")) * units["length"]
        _require(s, "type", "supports")

    geometry = sorted((dict(g) for g in raw["geometry"]), key=lambda g: g["start"])
    for g in geometry:
        for key in ("start", "end", "diameter"):
            g[key] = float(_require(g, key, "geometry")) * units["length"]
        # Optional shoulder details at this segment's start (fatigue only).
        if "fillet_radius" in g:
            g["fillet_radius"] = float(g["fillet_radius"]) * units["length"]
            if not g["fillet_radius"] > 0:
                raise ValueError("[[geometry]] fillet_radius must be positive")
        for key in ("kf", "kfs"):
            if key in g:
                g[key] = float(g[key])
                if not g[key] >= 1:
                    raise ValueError(f"[[geometry]] {key} must be at least 1")
    if not np.isclose(geometry[0]["start"], 0.0):
        raise ValueError("First [[geometry]] segment must start at 0")
    if not np.isclose(geometry[-1]["end"], length):
        raise ValueError(f"Last [[geometry]] segment must end at the beam length ({length})")
    for a, b in zip(geometry, geometry[1:]):
        if not np.isclose(a["end"], b["start"]):
            raise ValueError(f"[[geometry]] segments are not contiguous at x={a['end']} / {b['start']}")
    if any(key in geometry[0] for key in ("fillet_radius", "kf", "kfs")):
        raise ValueError("[[geometry]] fillet_radius / kf / kfs describe the shoulder at a segment's "
                         "start, so they cannot be set on the first segment")

    loads = []
    for raw_load in raw["loads"]:
        load = dict(raw_load)
        _require(load, "type", "loads")
        load["position"] = float(_require(load, "position", "loads")) * units["length"]
        if load["type"] in ("driving gear", "driven gear"):
            load["diameter"] = float(_require(load, "diameter", "loads")) * units["length"]
            orientation = str(_require(load, "meshing orientation", "loads")).strip().casefold()
            if orientation not in MESH_DIRECTIONS:
                raise ValueError("[loads] meshing orientation must be top, right, bottom, or left")
            load["meshing orientation"] = orientation
            load["tooth_angle"] = float(_require(load, "tooth_angle", "loads"))
            if not np.isfinite(load["diameter"]) or load["diameter"] <= 0:
                raise ValueError("[loads] gear diameter must be positive and finite")
            if not 0 < load["tooth_angle"] < 90:
                raise ValueError("[loads] tooth_angle is the pressure angle and must be between 0 and 90 degrees")
        if load["type"] == "driving gear":
            unit = str(load.get("power_unit", units["power_unit"]))
            if unit not in POWER_UNITS:
                raise ValueError(
                    f"Load at x={load['position']}: unknown power_unit '{unit}' "
                    f"(choose from {', '.join(POWER_UNITS)})"
                )
            load["power_unit"] = unit
            load["power_input"] = float(_require(load, "power", "loads"))  # as written in the case file
            load["power"] = load["power_input"] * POWER_UNITS[unit]        # solver works in W
            load["speed"] = float(_require(load, "speed", "loads"))
            if not np.isfinite(load["power"]) or load["power"] < 0:
                raise ValueError("[loads] gear power must be nonnegative and finite")
            if not np.isfinite(load["speed"]) or load["speed"] <= 0:
                raise ValueError("[loads] gear speed must be positive and finite (RPM magnitude)")
        # TOML arrays come in as lists; the solver expects (Fx, Fy, Fz) / (Mx, My, Mz) tuples
        load["force"]  = tuple(float(v) * units["force"] for v in load.get("force",  (0, 0, 0)))
        load["moment"] = tuple(float(v) * units["moment"] for v in load.get("moment", (0, 0, 0)))
        if len(load["force"]) != 3 or len(load["moment"]) != 3:
            raise ValueError(f"Load at x={load['position']}: force/moment must have 3 components")
        loads.append(load)

    for item in supports + loads:
        if not 0 <= item["position"] <= length:
            raise ValueError(f"Position {item['position']} is outside the beam [0, {length}]")

    bearings = None
    if "bearings" in raw:
        bearings = load_bearing_settings(raw["bearings"], loads)

    keys = None
    if "keys" in raw:
        keys = load_key_settings(raw["keys"], unit_system, yield_strength, target_fos)

    return {
        "bearings": bearings,
        "keys": keys,
        "case_path": path,
        "unit_system": unit_system,
        "length": length,
        "mesh_density_factor": mesh_density_factor,
        "simulated_points": int(length / mesh_density_factor),
        "supports": supports,
        "material_properties": material_properties,
        "yield_strength": yield_strength,
        "ultimate_strength": ultimate_strength,
        "target_factor_of_safety": target_fos,
        "fatigue": fatigue,
        "geometry": geometry,
        "loads": loads,
    }
