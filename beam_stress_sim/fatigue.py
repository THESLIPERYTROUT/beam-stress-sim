"""Stage 6 - infinite-life fatigue of a rotating shaft (Shigley ch. 6-7)."""

import numpy as np
from statistics import NormalDist

from .units import INCH_TO_M, INPUT_UNITS, format_number
from .geometry import is_stress_raiser, section_arrays

FATIGUE_CRITERIA = {
    "goodman": "Modified Goodman", "gerber": "Gerber",
    "asme-elliptic": "ASME elliptic", "soderberg": "Soderberg",
}
# Marin surface factor ka = a * Sut^b with Sut in MPa (Shigley Table 6-2).
SURFACE_FINISH = {
    "ground":     (1.58, -0.085),
    "machined":   (4.51, -0.265),
    "cold-drawn": (4.51, -0.265),
    "hot-rolled": (57.7, -0.718),
    "as-forged":  (272.0, -0.995),
}
# Shoulder-fillet stress concentration of a stepped round shaft,
# Kt = A * (r/d)^b, tabulated by D/d. Power-law fits to Peterson's charts
# (Norton, Machine Design, App. C; cf. Shigley Figs A-15-8 / A-15-9).
KT_BENDING = (  # (D/d, A, b), ascending D/d
    (1.01, 0.91938, -0.17032), (1.02, 0.96048, -0.17711), (1.03, 0.98061, -0.18381),
    (1.05, 0.98137, -0.19653), (1.07, 0.97527, -0.20958), (1.10, 0.95120, -0.23757),
    (1.20, 0.97098, -0.21796), (1.50, 0.93836, -0.25759), (2.00, 0.90879, -0.28598),
    (3.00, 0.89334, -0.30860), (6.00, 0.87868, -0.33243),
)
KT_TORSION = (
    (1.09, 0.90337, -0.12692), (1.20, 0.83425, -0.21649),
    (1.33, 0.84897, -0.23161), (2.00, 0.86331, -0.23865),
)
# Fillet radius assumed for a shoulder with no fillet_radius / kf given:
# a sharp fillet, r/d = 0.02 (Shigley Table 7-1 first-iteration estimate).
DEFAULT_FILLET_RATIO = 0.02
# r/d range covered by the Peterson charts behind the Kt fits above.
KT_FIT_RD_RANGE = (0.01, 0.3)


# ---------------------------------------------------------------------------
# Fatigue (infinite life, rotating shaft) — Shigley ch. 6-7 approach:
#   bending is fully reversed by rotation, torque and axial load are mean,
#   with an optional alternating torque fraction. Kf/Kfs act at stress raisers.
# ---------------------------------------------------------------------------

def shoulder_kt(D, d, r, table):
    """Geometric stress concentration Kt for a shoulder fillet (stepped round shaft)."""
    ratios, A, b = (np.array(column) for column in zip(*table))
    ratio = D / d
    # Inside the table interpolate the fit coefficients; above it use the
    # largest D/d row; below it blend linearly to Kt = 1 at D/d = 1.
    kt = np.interp(ratio, ratios, A) * (r / d) ** np.interp(ratio, ratios, b)
    if ratio < ratios[0]:
        kt = 1 + (kt - 1) * max(ratio - 1, 0.0) / (ratios[0] - 1)
    return max(float(kt), 1.0)


def notch_sensitivity(r, ultimate_strength, torsion=False):
    """Neuber notch sensitivity q (Shigley eqs 6-34, 6-35a/b), r in m, Sut in Pa."""
    # The Neuber constant fit is valid for 50-250 kpsi. Clamping Sut low keeps
    # sqrt(a) from turning negative; clamping it high raises q (conservative).
    sut = np.clip(ultimate_strength / (1e3 * INPUT_UNITS["Imperial"]["stress"]), 50, 250)
    first = 0.190 - 2.51e-3 * sut if torsion else 0.246 - 3.08e-3 * sut
    sqrt_a = first + (1.35e-5 if torsion else 1.51e-5) * sut**2 - 2.67e-8 * sut**3  # sqrt(in)
    return 1 / (1 + sqrt_a / np.sqrt(r / INCH_TO_M))


def stress_raisers(geometry, ultimate_strength):
    """Kt, q and Kf (bending) / Kts, qs and Kfs (torsion) at each stress raiser."""
    raisers = []
    for prev, seg in zip(geometry, geometry[1:]):
        if not is_stress_raiser(prev, seg):
            continue
        d, D = sorted((prev["diameter"], seg["diameter"]))
        r = seg.get("fillet_radius", DEFAULT_FILLET_RATIO * d)
        kt = shoulder_kt(D, d, r, KT_BENDING)
        kts = shoulder_kt(D, d, r, KT_TORSION)
        q = notch_sensitivity(r, ultimate_strength)
        qs = notch_sensitivity(r, ultimate_strength, torsion=True)
        warnings = []
        # Outside the charted r/d range the power-law fit is extrapolated; for
        # large r/d it drops toward Kt = 1 and the shoulder silently stops
        # counting, which is how a units slip (in vs mm) would show up.
        low, high = KT_FIT_RD_RANGE
        if not ("kf" in seg and "kfs" in seg) and not low <= r / d <= high:
            warnings.append(f"r/d = {format_number(r / d)} is outside the Kt fit range "
                            f"{low:g}-{high:g}; check fillet_radius units or set kf/kfs")
        raisers.append({
            "position": seg["start"], "d": d, "D": D, "r": r,
            "r_assumed": "fillet_radius" not in seg,
            "Kt": kt, "Kts": kts, "q": q, "qs": qs,
            "Kf": seg.get("kf", 1 + q * (kt - 1)),
            "Kfs": seg.get("kfs", 1 + qs * (kts - 1)),
            "override": "kf" in seg or "kfs" in seg,
            "warnings": warnings,
        })
    return raisers


def marin_factors(d, ultimate_strength, fatigue):
    """Marin factors and the endurance limit Se (Pa) for diameter(s) d (m)."""
    sut_mpa = ultimate_strength / 1e6
    a, b = SURFACE_FINISH[fatigue["surface_finish"]]
    ka = a * sut_mpa**b
    # Size factor for rotating round sections; outside 2.79-254 mm the fit is
    # held at its end values.
    d_mm = np.clip(np.asarray(d, dtype=float) * 1e3, 2.79, 254)
    kb = np.where(d_mm <= 51, 1.24 * d_mm**-0.107, 1.51 * d_mm**-0.157)
    kc = 1.0  # bending; torsion enters through von Mises, not kc
    T = fatigue["temperature_f"]
    if T is None or T <= 70:
        kd = 1.0
    else:
        kd = 0.975 + 0.432e-3 * T - 0.115e-5 * T**2 + 0.104e-8 * T**3 - 0.595e-12 * T**4
    z_a = NormalDist().inv_cdf(fatigue["reliability"])
    ke = 1 - 0.08 * z_a
    se_prime = fatigue["endurance_limit"]
    if se_prime is None:
        se_prime = 0.5 * ultimate_strength if sut_mpa <= 1400 else 700e6
    return {"ka": ka, "kb": kb, "kc": kc, "kd": kd, "ke": ke,
            "Se_prime": se_prime, "Se": ka * kb * kc * kd * ke * se_prime}


def fatigue_stress_state(d, M, T, N, Kf, Kfs, torque_fraction):
    """Alternating/mean stress components (Pa) for a rotating round shaft."""
    sigma_a = Kf * 32 * M / (np.pi * d**3)        # fully reversed bending
    sigma_m = Kf * 4 * np.abs(N) / (np.pi * d**2)  # steady axial (sign ignored: conservative)
    tau_m = Kfs * 16 * np.abs(T) / (np.pi * d**3)
    tau_a = torque_fraction * tau_m
    return {
        "sigma_a": sigma_a, "sigma_m": sigma_m, "tau_a": tau_a, "tau_m": tau_m,
        "vm_a": np.sqrt(sigma_a**2 + 3 * tau_a**2),
        "vm_m": np.sqrt(sigma_m**2 + 3 * tau_m**2),
        "vm_max": np.sqrt((sigma_a + sigma_m)**2 + 3 * (tau_a + tau_m)**2),
    }


def fatigue_fos(vm_a, vm_m, Se, Sut, Sy, criterion):
    """Infinite-life factor of safety from von Mises alternating/mean stress."""
    vm_a, vm_m = np.broadcast_arrays(np.asarray(vm_a, float), np.asarray(vm_m, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        if criterion == "gerber":
            # n = (Sut^2 sa / 2 sm^2 Se)(-1 + sqrt(1 + (2 sm Se / Sut sa)^2)), written
            # in a form that stays finite for sa -> 0 (n -> Sut/sm) and sm -> 0 (n -> Se/sa).
            denominator = vm_a + np.sqrt(vm_a**2 + (2 * vm_m * Se / Sut)**2)
            return np.where(denominator > 0, 2 * Se / denominator, np.inf)
        if criterion == "goodman":
            inverse = vm_a / Se + vm_m / Sut
        elif criterion == "soderberg":
            inverse = vm_a / Se + vm_m / Sy
        elif criterion == "asme-elliptic":
            inverse = np.hypot(vm_a / Se, vm_m / Sy)
        else:
            raise ValueError(f"Unknown fatigue criterion '{criterion}'")
        return np.where(inverse > 0, 1 / inverse, np.inf)


def _fatigue_and_yield_fos(d, M, T, N, Kf, Kfs, case, criterion=None):
    fatigue = case["fatigue"]
    state = fatigue_stress_state(d, M, T, N, Kf, Kfs, fatigue["torque_alternating_fraction"])
    marin = marin_factors(d, case["ultimate_strength"], fatigue)
    n_f = fatigue_fos(state["vm_a"], state["vm_m"], marin["Se"],
                      case["ultimate_strength"], case["yield_strength"],
                      criterion or fatigue["criterion"])
    with np.errstate(divide="ignore"):
        n_y = np.where(state["vm_max"] > 0, case["yield_strength"] / state["vm_max"], np.inf)
    return state, marin, n_f, n_y


def required_diameter_fatigue(M, T, N, Kf, Kfs, case, target, criterion=None, iterations=60):
    """
    Smallest diameter at each station meeting the target FOS for both fatigue
    and first-cycle (Langer) yield. Kf/Kfs are held fixed; the size factor kb
    is re-evaluated at every trial diameter, so this is solved by bisection.
    """
    def governing(d):
        _, _, n_f, n_y = _fatigue_and_yield_fos(d, M, T, N, Kf, Kfs, case, criterion)
        return np.minimum(n_f, n_y)

    lo = np.full(np.shape(M), 1e-6)
    hi = np.full(np.shape(M), 1e-3)
    for _ in range(40):  # grow the bracket until every station passes
        short = governing(hi) < target
        if not np.any(short):
            break
        hi = np.where(short, hi * 2, hi)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        passes = governing(mid) >= target
        hi = np.where(passes, mid, hi)
        lo = np.where(passes, lo, mid)
    unloaded = (M == 0) & (T == 0) & (N == 0)
    return np.where(unloaded, 0.0, hi)


def compute_fatigue(x_arr, results, geometry, case):
    """
    Fatigue and Langer-yield factors of safety along the shaft.

    Every criterion in FATIGUE_CRITERIA is evaluated (fos_by_criterion,
    d_required_by_criterion); the case's selected criterion drives
    fos_fatigue, the critical section and d_required.
    """
    sec = section_arrays(x_arr, geometry)
    d = sec["diameter"]
    raisers = stress_raisers(geometry, case["ultimate_strength"])
    Kf = np.ones(len(x_arr))
    Kfs = np.ones(len(x_arr))
    raiser_idx = []
    for raiser in raisers:
        hits = np.flatnonzero(x_arr == raiser["position"])
        if len(hits) == 0:
            raise ValueError(f"Station list is missing the stress raiser at x={raiser['position']}; "
                             "build x_arr with build_stations()")
        Kf[hits] = raiser["Kf"]
        Kfs[hits] = raiser["Kfs"]
        raiser_idx.extend(hits)

    M = np.hypot(results["M_y"], results["M_z"])
    T, N = results["T"], results["N"]
    state, marin, _, n_y = _fatigue_and_yield_fos(d, M, T, N, Kf, Kfs, case)
    target = case["target_factor_of_safety"]
    selected = case["fatigue"]["criterion"]
    fos_by_criterion = {
        criterion: fatigue_fos(state["vm_a"], state["vm_m"], marin["Se"],
                               case["ultimate_strength"], case["yield_strength"], criterion)
        for criterion in FATIGUE_CRITERIA
    }
    d_required_by_criterion = {
        criterion: required_diameter_fatigue(M, T, N, Kf, Kfs, case, target, criterion)
        for criterion in FATIGUE_CRITERIA
    }
    n_f = fos_by_criterion[selected]
    return {
        **state, **marin,
        "Kf": Kf, "Kfs": Kfs, "diameter": d,
        "M": M, "T": T, "N": N,
        "fos_fatigue": n_f, "fos_yield": n_y,
        "fos_by_criterion": fos_by_criterion,
        "d_required_by_criterion": d_required_by_criterion,
        "critical_idx": int(np.argmin(n_f)),
        "yield_critical_idx": int(np.argmin(n_y)),
        "raisers": raisers, "raiser_idx": sorted(raiser_idx),
        "d_required": d_required_by_criterion[selected],
    }


def criterion_envelope(sm, Se, Sut, Sy, criterion):
    """Alternating strength on the failure line at mean stress sm (NaN past its end)."""
    with np.errstate(invalid="ignore"):
        return {
            "goodman": Se * (1 - sm / Sut),
            "gerber": Se * (1 - (sm / Sut)**2),
            "asme-elliptic": Se * np.sqrt(1 - (sm / Sy)**2),
            "soderberg": Se * (1 - sm / Sy),
        }[criterion]
