"""
Stage 9 - spur and helical gear rating (AGMA method, Shigley ch. 14).

Each gear on the shaft is rated against its mating gear for tooth bending and
surface contact (pitting) at the design life:

    bending   sigma   = Wt Ko Kv Ks (Pd / F) (Km KB / J)      KB from the rim left around the shaft
              SF      = (St YN / (KT KR)) / sigma
    contact   sigma_c = Cp sqrt( Wt Ko Kv Ks (Km / (dP F)) (Cf / I) )
              SH      = (Sc ZN CH / (KT KR)) / sigma_c

The stage recommends the smallest face width F that meets both target safety
factors. If the case gives a face_width, that width is rated instead and the
life it reaches at the target safety factors is reported.

The AGMA factor equations are in US customary units, so this module converts
from SI on the way in and back on the way out.
"""

import numpy as np

from .geometry import section_at
from .loads import GEAR_TYPES
from .units import INCH_TO_M, LBF_TO_N

PSI = LBF_TO_N / INCH_TO_M**2
FT_PER_MIN = 0.3048 / 60          # m/s
GEAR_DEFAULTS = {
    "reliability": 0.99, "quality": 6, "overload_factor": 1.0, "hardness": 240.0,
    "elastic_modulus": 30e6 * PSI, "poisson_ratio": 0.30,
}
# Face width guideline: 3 to 5 circular pitches (Shigley sec. 14-19).
FACE_WIDTH_PITCHES = (3.0, 5.0)

# Lewis form factor Y, 20 deg full-depth teeth (Shigley Table 14-2). Used only in the size factor Ks.
LEWIS_TEETH = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 30, 34, 38, 43, 50, 60, 75,
               100, 150, 300, 400)
LEWIS_Y = (0.245, 0.261, 0.277, 0.290, 0.296, 0.303, 0.309, 0.314, 0.322, 0.328, 0.331, 0.337, 0.346,
           0.353, 0.359, 0.371, 0.384, 0.397, 0.409, 0.422, 0.435, 0.447, 0.460, 0.472, 0.480)

# Bending geometry factor J for 20 deg full-depth spur teeth loaded at the
# highest point of single-tooth contact: J_TABLE[i][j] is J of a gear with
# J_TEETH[i] teeth meshing with a mate of J_TEETH[j] teeth. An estimate for
# when the case gives no J; read J from AGMA 908-B89 or Shigley Figs 14-6 to
# 14-8 for a real design.
J_TEETH = (17, 21, 26, 35, 55, 135)
J_TABLE = (
    (0.29, 0.29, 0.29, 0.30, 0.30, 0.31),
    (0.33, 0.33, 0.33, 0.34, 0.34, 0.35),
    (0.35, 0.35, 0.35, 0.36, 0.37, 0.38),
    (0.37, 0.37, 0.38, 0.39, 0.40, 0.41),
    (0.40, 0.40, 0.41, 0.42, 0.43, 0.45),
    (0.43, 0.43, 0.44, 0.45, 0.47, 0.49),
)


def lewis_form_factor(teeth):
    return float(np.interp(teeth, LEWIS_TEETH, LEWIS_Y))


def estimate_bending_geometry_factor(teeth, mate_teeth, helix_angle=0.0):
    """
    Estimated J from the spur table. A helical gear is looked up at its
    virtual number of teeth N / cos^3(psi); real helical J is higher, so the
    estimate is conservative there.
    """
    virtual = np.cos(np.radians(helix_angle)) ** 3
    axis = 1 / np.array(J_TEETH, dtype=float)[::-1]          # interpolate in 1/N, ascending
    table = np.array(J_TABLE)[::-1, ::-1]
    row = np.clip(virtual / teeth, axis[0], axis[-1])
    col = np.clip(virtual / mate_teeth, axis[0], axis[-1])
    by_mate = [np.interp(col, axis, table_row) for table_row in table]
    return float(np.interp(row, axis, by_mate))


def dynamic_factor(pitch_line_velocity, quality):
    """Kv (Shigley eq. 14-27) from the pitch-line velocity (m/s) and AGMA quality number Qv."""
    B = 0.25 * (12 - quality) ** (2 / 3)
    A = 50 + 56 * (1 - B)
    return ((A + np.sqrt(pitch_line_velocity / FT_PER_MIN)) / A) ** B


def size_factor(face_width_in, teeth, diametral_pitch):
    """Ks (Shigley sec. 14-10), never below 1."""
    return max(1.0, 1.192 * (face_width_in * np.sqrt(lewis_form_factor(teeth)) / diametral_pitch) ** 0.0535)


def load_distribution_factor(face_width_in, pinion_diameter_in):
    """
    Km = 1 + Cmc (Cpf Cpm + Cma Ce), Shigley eqs 14-30 to 14-35, for uncrowned
    teeth, a straddle-mounted pinion and commercial enclosed gearing.
    """
    F = face_width_in
    ratio = max(F / (10 * pinion_diameter_in), 0.05)
    if F <= 1:
        cpf = ratio - 0.025
    elif F <= 17:
        cpf = ratio - 0.0375 + 0.0125 * F
    else:
        cpf = ratio - 0.1109 + 0.0207 * F - 0.000228 * F**2
    cma = 0.127 + 0.0158 * F - 0.930e-4 * F**2
    return 1 + max(cpf, 0.0) + cma


def reliability_factor(reliability):
    """KR (Shigley eq. 14-38)."""
    if reliability < 0.99:
        return 0.658 - 0.0759 * np.log(1 - reliability)
    return 0.50 - 0.109 * np.log(1 - reliability)


def stress_cycle_factors(cycles):
    """
    (YN, ZN) from Shigley Figs 14-14 and 14-15, upper curves. Below 1e7 cycles
    the curves depend on hardness, so the 1e7 values are used (conservative).
    """
    n = max(cycles, 1e7)
    return 1.3558 * n**-0.0178, 1.4488 * n**-0.023


def cycles_for_factors(yn_required, zn_required):
    """Cycles at which the stress-cycle factors fall to the required values (inverse of the above)."""
    with np.errstate(over="ignore"):
        bending = np.inf if yn_required <= 0 else float(np.float64(yn_required / 1.3558) ** (-1 / 0.0178))
        contact = np.inf if zn_required <= 0 else float(np.float64(zn_required / 1.4488) ** (-1 / 0.023))
    return bending, contact


def elastic_coefficient(modulus, poisson, mate_modulus=None, mate_poisson=None):
    """Cp in sqrt(Pa) (Shigley eq. 14-13)."""
    mate_modulus = modulus if mate_modulus is None else mate_modulus
    mate_poisson = poisson if mate_poisson is None else mate_poisson
    return np.sqrt(1 / (np.pi * ((1 - poisson**2) / modulus + (1 - mate_poisson**2) / mate_modulus)))


def steel_strengths(hardness):
    """(St, Sc) in Pa for grade 1 through-hardened steel from Brinell hardness (Shigley Figs 14-2, 14-5)."""
    return (77.3 * hardness + 12_800) * PSI, (322 * hardness + 29_100) * PSI


def mesh_geometry(pitch_diameter, teeth, mate_teeth, pressure_angle, helix_angle=0.0):
    """
    Geometry of an external mesh. pressure_angle is the normal pressure angle
    and helix_angle the helix angle, both in degrees; pitch_diameter in m.

    Returns the transverse pressure angle, the pinion pitch diameter, the
    load-sharing ratio mN and the pitting geometry factor I (Shigley eqs
    14-23 to 14-27; mN = 1 for spur gears).
    """
    psi, phi_n = np.radians(helix_angle), np.radians(pressure_angle)
    phi_t = np.arctan(np.tan(phi_n) / np.cos(psi))
    mate_diameter = pitch_diameter * mate_teeth / teeth
    d_pinion, d_gear = sorted((pitch_diameter, mate_diameter))
    speed_ratio = d_gear / d_pinion
    transverse_pitch = teeth / pitch_diameter            # teeth per m of pitch diameter
    load_sharing = 1.0
    if helix_angle:
        normal_pitch = transverse_pitch / np.cos(psi)
        addendum = 1 / normal_pitch
        r_p, r_g = d_pinion / 2, d_gear / 2
        third = (r_p + r_g) * np.sin(phi_t)
        first = min(np.sqrt((r_p + addendum) ** 2 - (r_p * np.cos(phi_t)) ** 2), third)
        second = min(np.sqrt((r_g + addendum) ** 2 - (r_g * np.cos(phi_t)) ** 2), third)
        contact_length = first + second - third
        load_sharing = (np.pi / normal_pitch) * np.cos(phi_n) / (0.95 * contact_length)
    pitting = np.cos(phi_t) * np.sin(phi_t) / (2 * load_sharing) * speed_ratio / (speed_ratio + 1)
    return {"phi_t": float(np.degrees(phi_t)), "pinion_diameter": d_pinion, "mate_diameter": mate_diameter,
            "transverse_pitch": transverse_pitch, "circular_pitch": np.pi / transverse_pitch,
            "mN": float(load_sharing), "I": float(pitting)}


def rim_thickness_factor(pitch_diameter, teeth, shaft_diameter, helix_angle=0.0):
    """
    KB for a solid gear bored straight onto the shaft (Shigley eq. 14-40).

    The rim is what is left between the tooth roots and the bore. With backup
    ratio mB = rim thickness / whole tooth depth, KB = 1.6 ln(2.242 / mB) below
    mB = 1.2 and 1 above. Returns (KB, mB); KB is inf when the bore reaches the roots.
    """
    normal_module = pitch_diameter / teeth * np.cos(np.radians(helix_angle))
    root_diameter = pitch_diameter - 2 * 1.25 * normal_module
    backup = (root_diameter - shaft_diameter) / 2 / (2.25 * normal_module)
    if backup <= 0:
        return np.inf, float(backup)
    return (1.6 * np.log(2.242 / backup) if backup < 1.2 else 1.0), float(backup)


def rate_gear(gear, face_width):
    """
    AGMA bending and contact stresses and safety factors of one gear at a face width (m).

    `gear` is the dict compute_gears builds: loads, geometry, strengths and
    the factors that do not depend on face width.
    """
    F = face_width / INCH_TO_M
    Pd = gear["transverse_pitch"] * INCH_TO_M               # teeth per inch
    Wt = gear["Wt"] / LBF_TO_N
    Ks = size_factor(F, gear["teeth"], Pd)
    Km = load_distribution_factor(F, gear["pinion_diameter"] / INCH_TO_M)
    load = Wt * gear["Ko"] * gear["Kv"] * Ks
    bending = load * Pd / F * Km * gear["KB"] / gear["J"] * PSI
    contact = gear["Cp"] * np.sqrt(load * LBF_TO_N * Km / (gear["pinion_diameter"] * face_width) / gear["I"])
    bending_allowable = gear["St"] * gear["YN"] / gear["KR"]
    contact_allowable = gear["Sc"] * gear["ZN"] / gear["KR"]
    return {
        "face_width": face_width, "Ks": Ks, "Km": Km,
        "bending_stress": bending, "contact_stress": contact,
        "SF": bending_allowable / bending if bending > 0 else np.inf,
        "SH": contact_allowable / contact if contact > 0 else np.inf,
    }


def required_face_width(gear, bending_target, contact_target):
    """Smallest face width (m) that meets both target safety factors, by bisection."""
    def passes(width):
        rating = rate_gear(gear, width)
        return rating["SF"] >= bending_target and rating["SH"] >= contact_target

    if gear["Wt"] == 0:
        return 0.0
    low, high = 1e-5, 1e-3
    while not passes(high):
        high *= 2
        if high > 10:                 # 10 m: no realistic face width works
            return np.inf
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (low, mid) if passes(mid) else (mid, high)
    return high


def life_at_targets(gear, rating, bending_target, contact_target, speed):
    """Hours until bending or pitting reaches its target safety factor at this face width."""
    yn = bending_target * rating["bending_stress"] * gear["KR"] / gear["St"]
    zn = contact_target * rating["contact_stress"] * gear["KR"] / gear["Sc"]
    cycles = min(cycles_for_factors(yn, zn))
    # Below 1e7 cycles the factors are held at their 1e7 values, so shorter lives cannot be resolved.
    return {"life_cycles": cycles, "life_hours": cycles / (60 * speed), "life_below_range": cycles < 1e7}


def compute_gears(case, all_loads):
    """Rate every gear on the shaft and recommend its face width."""
    settings = case["gears"]
    driving = next((load for load in all_loads if load["type"] == "driving gear"), None)
    rows = []
    for load in all_loads:
        if load["type"] not in GEAR_TYPES:
            continue
        speed = driving["speed"]
        diameter, teeth, mate_teeth = load["diameter"], load["teeth"], load["mate_teeth"]
        helix = load.get("helix_angle", 0.0)
        mesh = mesh_geometry(diameter, teeth, mate_teeth, load["tooth_angle"], helix)
        torque = abs(load["moment"][0])
        velocity = np.pi * diameter * speed / 60
        cycles = 60 * settings["design_life"] * speed
        hardness = load.get("hardness", settings["hardness"])
        St, Sc = steel_strengths(hardness)
        St = settings["bending_strength"] or St
        Sc = settings["contact_strength"] or Sc
        YN, ZN = stress_cycle_factors(cycles)
        shaft_diameter = section_at(load["position"], case["geometry"])["diameter"]
        KB, backup_ratio = rim_thickness_factor(diameter, teeth, shaft_diameter, helix)
        gear = {
            "shaft_diameter": shaft_diameter, "KB": float(KB), "backup_ratio": backup_ratio,
            **mesh, "position": load["position"], "gear": load["type"],
            "kind": "helical" if helix else "spur", "helix_angle": helix,
            "diameter": diameter, "teeth": teeth, "mate_teeth": mate_teeth,
            "module": diameter / teeth, "torque": torque, "Wt": torque / (diameter / 2),
            "velocity": velocity, "cycles": cycles, "hardness": hardness, "St": St, "Sc": Sc,
            "Ko": settings["overload_factor"], "Kv": float(dynamic_factor(velocity, settings["quality"])),
            "KR": float(reliability_factor(settings["reliability"])), "YN": YN, "ZN": ZN,
            "Cp": float(elastic_coefficient(settings["elastic_modulus"], settings["poisson_ratio"])),
            "J": load.get("J", estimate_bending_geometry_factor(teeth, mate_teeth, helix)),
            "J_estimated": "J" not in load,
        }
        targets = settings["bending_safety_factor"], settings["contact_safety_factor"]
        if not np.isfinite(KB):
            # The shaft at this gear is as large as the gear's root circle: no rim is left.
            gear.update({"face_width_required": np.inf, "face_width_recommended": np.inf,
                         "face_width_given": "face_width" in load, "status": "SHAFT TOO BIG"})
            rows.append(gear)
            continue
        needed = required_face_width(gear, *targets)
        step = settings["face_width_step"]
        recommended = np.ceil(needed / step - 1e-9) * step if np.isfinite(needed) else np.inf
        given = load.get("face_width")
        used = given if given is not None else recommended
        gear.update({"face_width_required": needed, "face_width_recommended": recommended,
                     "face_width_given": given is not None})
        if np.isfinite(used) and used > 0:
            rating = rate_gear(gear, used)
            gear.update(rating)
            gear.update(life_at_targets(gear, rating, *targets, speed))
            low, high = (k * gear["circular_pitch"] for k in FACE_WIDTH_PITCHES)
            gear["face_width_range"] = (low, high)
            gear["status"] = ("FAILS" if rating["SF"] < targets[0] * (1 - 1e-9)
                              or rating["SH"] < targets[1] * (1 - 1e-9)
                              else "narrow (< 3p)" if used < low * (1 - 1e-9)
                              else "wide (> 5p)" if used > high * (1 + 1e-9) else "ok")
        else:
            gear["status"] = "no load" if needed == 0 else "NO WIDTH WORKS"
        rows.append(gear)
    return {"gears": rows}
