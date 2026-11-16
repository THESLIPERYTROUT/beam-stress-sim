"""Shaft geometry: section properties, station layout and segment lookup."""

import numpy as np


def prepare_geometry(geometry):
    """Pre-compute cross-section properties for each segment."""
    for seg in geometry:
        d = seg["diameter"]
        seg["I"] = np.pi * d**4 / 64
        seg["J"] = np.pi * d**4 / 32
        seg["A"] = np.pi * d**2 / 4
        seg["c"] = d / 2


def section_indices(x_arr, geometry):
    """
    Index of the geometry segment containing each position in x_arr.

    At a shoulder (x exactly on a segment boundary) the smaller-diameter
    segment is chosen, since it carries the higher stress.
    """
    x_arr = np.asarray(x_arr, dtype=float)
    starts = np.array([seg["start"] for seg in geometry])
    ends = np.array([seg["end"] for seg in geometry])
    diameters = np.array([seg["diameter"] for seg in geometry])
    outside = (x_arr < starts[0]) | (x_arr > ends[-1])
    if np.any(outside):
        x = x_arr[outside][0]
        raise ValueError(f"x={x:.4f} is outside the beam geometry [{starts[0]}, {ends[-1]}]")
    idx = np.searchsorted(ends, x_arr, side="left")
    on_boundary = (idx + 1 < len(geometry)) & (x_arr == ends[np.minimum(idx, len(ends) - 1)])
    next_idx = np.minimum(idx + 1, len(geometry) - 1)
    return np.where(on_boundary & (diameters[next_idx] < diameters[idx]), next_idx, idx)


def section_at(x, geometry):
    """Return the geometry segment containing position x (smaller side at a shoulder)."""
    return geometry[section_indices([x], geometry)[0]]


def section_arrays(x_arr, geometry):
    """Per-station cross-section properties (I, J, A, c, diameter) as arrays."""
    idx = section_indices(x_arr, geometry)
    return {key: np.array([seg[key] for seg in geometry])[idx]
            for key in ("I", "J", "A", "c", "diameter")}


def is_stress_raiser(prev_seg, seg):
    """A segment boundary is a stress raiser if the diameter steps or kf/kfs/fillet is given."""
    return (not np.isclose(prev_seg["diameter"], seg["diameter"])
            or any(key in seg for key in ("fillet_radius", "kf", "kfs")))


def stress_raiser_positions(geometry):
    """x positions of shoulders and other marked stress raisers between segments."""
    return [b["start"] for a, b in zip(geometry, geometry[1:]) if is_stress_raiser(a, b)]


def build_stations(length, n_points, geometry):
    """Evenly spaced stations plus every stress raiser, so steps are always evaluated."""
    return np.union1d(np.linspace(0, length, n_points), stress_raiser_positions(geometry))
