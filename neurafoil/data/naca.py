"""Helpers for generating procedural NACA airfoils on the model's chord stations."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .grid import FloatArray, grid_name, physical_stations

RE_MIN = 2e6
RE_MAX = 6e6

# Median distance from (1, 0) to the last wall-face centre on the 1,440
# training surfaces, rounded to six decimal places in chord units.
_LAST_FACE_DISTANCE = 0.000354

_NACA5_NORMAL_PARAMS = {
    1: (0.0580, 361.4),
    2: (0.1260, 51.64),
    3: (0.2025, 15.957),
    4: (0.2900, 6.643),
    5: (0.3910, 3.230),
}

_NACA5_REFLEX_PARAMS = {
    2: (0.1300, 51.99, 0.000764),
    3: (0.2170, 15.793, 0.00677),
    4: (0.3180, 6.520, 0.0303),
    5: (0.4410, 3.191, 0.1355),
}


def _validate_naca_code(naca_code: str) -> str:
    code = str(naca_code).strip()
    if not code.isascii() or not code.isdigit():
        raise ValueError(f"NACA code must contain digits only: {naca_code!r}")
    if len(code) not in (4, 5):
        raise ValueError(f"Only NACA 4-digit and 5-digit codes are supported: {naca_code!r}")
    if code[-2:] == "00":
        raise ValueError("NACA thickness must be positive")
    if code[0] == "0" and int(code[1:-2]) != 0:
        raise ValueError(f"Symmetric NACA section {code!r} must use a zero camber line")
    if code[0] != "0" and code[1] == "0":
        raise ValueError(f"Cambered NACA section {code!r} must specify a positive camber position")
    return code


def _build_thickness_distribution(x: NDArray[np.float64], thickness: float) -> NDArray[np.float64]:
    """Return local half-thickness with a closed trailing edge, as in AirfRANS."""
    return (
        5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )


def _build_naca4_camber_line(code: str, x: NDArray[np.float64]) -> NDArray[np.float64]:
    max_camber = int(code[0]) / 100.0
    max_camber_pos = int(code[1]) / 10.0

    camber = np.zeros_like(x)
    if max_camber == 0:
        return camber

    before_peak = x <= max_camber_pos
    after_peak = ~before_peak
    camber[before_peak] = (
        max_camber / (max_camber_pos**2) * (2.0 * max_camber_pos * x[before_peak] - x[before_peak] ** 2)
    )
    camber[after_peak] = (
        max_camber
        / ((1.0 - max_camber_pos) ** 2)
        * ((1.0 - 2.0 * max_camber_pos) + 2.0 * max_camber_pos * x[after_peak] - x[after_peak] ** 2)
    )
    return camber


def _build_naca5_camber_line(code: str, x: NDArray[np.float64]) -> NDArray[np.float64]:
    design_cl_digit = int(code[0])
    max_camber_digit = int(code[1])
    reflex_digit = int(code[2])

    if design_cl_digit == 0:
        return np.zeros_like(x)
    if reflex_digit not in (0, 1):
        raise ValueError(f"Unsupported NACA 5-digit reflex flag in {code!r}: expected 0 or 1")

    cl_scale = design_cl_digit / 2.0

    if reflex_digit == 0:
        params = _NACA5_NORMAL_PARAMS.get(max_camber_digit)
        if params is None:
            raise ValueError(
                f"Unsupported NACA 5-digit code {code!r}: second digit must be 1-5 for non-reflex mean lines"
            )
        m, k1 = params
        k1 *= cl_scale

        camber = np.zeros_like(x)
        before_peak = x < m
        after_peak = ~before_peak
        camber[before_peak] = (k1 / 6.0) * (
            x[before_peak] ** 3 - 3.0 * m * x[before_peak] ** 2 + m**2 * (3.0 - m) * x[before_peak]
        )
        camber[after_peak] = (k1 / 6.0) * m**3 * (1.0 - x[after_peak])
        return camber

    reflex_params = _NACA5_REFLEX_PARAMS.get(max_camber_digit)
    if reflex_params is None:
        raise ValueError(
            f"Unsupported NACA 5-digit code {code!r}: second digit must be 2-5 for reflex mean lines"
        )
    m, k1, k2_over_k1 = reflex_params
    k1 *= cl_scale

    camber = np.zeros_like(x)
    before_peak = x < m
    after_peak = ~before_peak
    camber[before_peak] = (k1 / 6.0) * (
        (x[before_peak] - m) ** 3
        - k2_over_k1 * (1.0 - m) ** 3 * x[before_peak]
        - m**3 * x[before_peak]
        + m**3
    )
    camber[after_peak] = (k1 / 6.0) * (
        k2_over_k1 * (x[after_peak] - m) ** 3
        - k2_over_k1 * (1.0 - m) ** 3 * x[after_peak]
        - m**3 * x[after_peak]
        + m**3
    )
    return camber


def _contour(naca_code: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Trace the upper surface from the trailing edge and return along the lower surface."""
    code = _validate_naca_code(naca_code)
    # Resolve the nose before projecting normal offsets onto the requested grid.
    x = (1 - np.cos(np.linspace(0, np.pi, 4097))) / 2
    thickness = int(code[-2:]) / 100.0
    half_width = _build_thickness_distribution(x, thickness)
    if len(code) == 4:
        camber = _build_naca4_camber_line(code, x)
    else:
        camber = _build_naca5_camber_line(code, x)

    half_width[-1] = 0.0  # Remove roundoff at the closed trailing edge.
    theta = np.arctan(np.gradient(camber, x))
    dx, dy = half_width * np.sin(theta), half_width * np.cos(theta)
    return (
        np.concatenate(((x - dx)[::-1], (x + dx)[1:])),
        np.concatenate(((camber + dy)[::-1], (camber - dy)[1:])),
    )


def generate_naca_geometry(naca_code: str, x_grid: ArrayLike) -> dict[str, FloatArray]:
    """Return the common Chebyshev grid, surface heights and physical nose position.

    The stations span the full section from its most upstream point to the trailing edge.
    """
    grid = np.asarray(x_grid, dtype=np.float32)
    grid_name(grid)
    x, y = _contour(naca_code)
    # The return arc of a cambered nose can cross x/c = 0 on the lower branch.
    # Split the complete contour once so both branches share the same nose.
    nose = int(np.argmin(x))
    upper, lower = slice(nose, None, -1), slice(nose, None)
    x_le = np.asarray(x[nose], dtype=np.float32)
    stations = physical_stations(grid, x_le)

    branches = []
    for side in (upper, lower):
        if np.any(np.diff(x[side]) <= 0):
            raise ValueError(f"NACA {naca_code} cannot be represented by two monotone chordwise branches")
        branch = np.interp(stations, x[side], y[side])
        branch[0] = y[nose]  # Avoid splitting the nose when x_le rounds to float32.
        branches.append(branch)
    return {"cp_x": grid, "x_le": x_le, "airfoil_y": np.stack(branches).astype(np.float32)}


def generate_naca_airfoil_y(naca_code: str, x_grid: ArrayLike) -> FloatArray:
    """Sample a closed NACA section on the checkpoint grid, upper surface first."""
    return generate_naca_geometry(naca_code, x_grid)["airfoil_y"]


def build_flow_params(aoa_deg: float, re: float) -> FloatArray:
    """Build the model's flow-condition input vector."""
    re_norm = (float(re) - RE_MIN) / (RE_MAX - RE_MIN)
    aoa_rad = np.radians(float(aoa_deg))
    return np.array([np.sin(aoa_rad), np.cos(aoa_rad), re_norm], dtype=np.float32)


def _model_ordinates(stations: FloatArray, airfoil_y: FloatArray) -> FloatArray:
    """Approximate the constant endpoint extension used for CFD face centres.

    The input is a closed outline. Distance to the tip is measured in the
    section plane, so the two sides can have different numbers of affected nodes.
    """
    result: FloatArray = airfoil_y.copy()
    dx = 1.0 - stations.astype(np.float64)
    for y in result:
        distance = np.hypot(dx, y.astype(np.float64))
        # The nose is outside the radius and the closed tip lies inside it.
        i = np.flatnonzero(distance >= _LAST_FACE_DISTANCE)[-1]
        radii = distance[i : i + 2][::-1]
        heights = y[i : i + 2][::-1]
        y[i + 1 :] = np.interp(_LAST_FACE_DISTANCE, radii, heights)
    return result


def generate_naca_sample(
    naca_code: str, x_grid: ArrayLike, aoa_deg: float, re: float
) -> dict[str, FloatArray]:
    """Build model inputs for a procedural airfoil. Use generate_naca_geometry for its closed outline."""
    geometry = generate_naca_geometry(naca_code, x_grid)
    stations = physical_stations(geometry["cp_x"], geometry["x_le"])
    return {
        **geometry,
        "airfoil_y": _model_ordinates(stations, geometry["airfoil_y"]),
        "flow_params": build_flow_params(aoa_deg, re),
    }
