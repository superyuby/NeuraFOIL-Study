"""Helpers for generating procedural NACA airfoils on the model's chord stations.

NACA airfoils are a famous family of shapes that you can draw from a short code. For a 4-digit
code such as 2412:

- 2: the middle line rises to 2% of the chord (the camber, or how curved the airfoil is).
- 4: the highest point of that line is at 40% of the chord.
- 12: the airfoil is 12% as thick as it is long.

A 5-digit code such as 23012 also ends with the thickness, but uses other formulas for the middle
line.

Every shape is built in two steps. First draw the middle line (the camber line). Then add half of
the thickness above it and half below it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .grid import FloatArray, physical_stations, validate_grid

# The range of Reynolds numbers used for scaling. 2 million becomes 0 and 6 million becomes 1.
RE_MIN = 2e6
RE_MAX = 6e6

# Median distance from (1, 0) to the last wall-face centre on the 1,440
# training surfaces, rounded to six decimal places in chord units.
_LAST_FACE_DISTANCE = 0.000354

# Published constants for the middle line of 5-digit airfoils. The key is the second digit of the
# code. The values are m (where the front formula changes to the rear formula) and k1 (how
# strongly the line is curved).
_NACA5_NORMAL_PARAMS = {
    1: (0.0580, 361.4),
    2: (0.1260, 51.64),
    3: (0.2025, 15.957),
    4: (0.2900, 6.643),
    5: (0.3910, 3.230),
}

# The same for "reflex" airfoils, whose middle line bends up again near the tail. They need a
# third constant, the ratio k2/k1.
_NACA5_REFLEX_PARAMS = {
    2: (0.1300, 51.99, 0.000764),
    3: (0.2170, 15.793, 0.00677),
    4: (0.3180, 6.520, 0.0303),
    5: (0.4410, 3.191, 0.1355),
}


def _validate_naca_code(naca_code: str) -> str:
    """Check a NACA code and explain what is wrong with it.

    The code stays a string, because 0012 as a number would lose its zeros.

    Args:
        naca_code: The code as typed by the user.

    Returns:
        The code without spaces around it.

    Raises:
        ValueError: If this code cannot be drawn.
    """
    code = str(naca_code).strip()
    if not code.isascii() or not code.isdigit():
        raise ValueError(f"NACA code must contain digits only: {naca_code!r}")
    if len(code) not in (4, 5):
        raise ValueError(f"Only NACA 4-digit and 5-digit codes are supported: {naca_code!r}")
    if code[-2:] == "00":
        raise ValueError("NACA thickness must be positive")
    # A first digit of 0 means "not curved". Then the position of the curve must be 0 as well.
    if code[0] == "0" and int(code[1:-2]) != 0:
        raise ValueError(f"Symmetric NACA section {code!r} must use a zero camber line")
    # And the other way around: a curved airfoil needs a position for its highest point.
    if code[0] != "0" and code[1] == "0":
        raise ValueError(f"Cambered NACA section {code!r} must specify a positive camber position")
    return code


def _build_thickness_distribution(x: NDArray[np.float64], thickness: float) -> NDArray[np.float64]:
    """Compute the local half-thickness with a closed trailing edge, as in AirfRANS.

    This is the standard NACA formula. The square root makes the nose round. With the last number,
    0.1036, the thickness becomes 0 at the tail, so the shape closes in a sharp point.

    Args:
        x: Positions along the chord, from 0 to 1.
        thickness: The largest thickness as a fraction of the chord, for example 0.12.

    Returns:
        Half of the thickness at each position.
    """
    return (
        5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )


def _build_naca4_camber_line(code: str, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute the middle line for a 4-digit code.

    The line consists of two parabolas that meet at the highest point.

    Args:
        code: A valid 4-digit code.
        x: Positions along the chord, from 0 to 1.

    Returns:
        The height of the middle line at each position.
    """
    # The first digit counts in 1/100 of the chord, the second one in 1/10 of it.
    max_camber = int(code[0]) / 100.0
    max_camber_pos = int(code[1]) / 10.0

    camber = np.zeros_like(x)
    # A symmetric airfoil has a flat middle line.
    if max_camber == 0:
        return camber

    # Two True/False masks: stations in front of the highest point and stations behind it.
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
    """Compute the middle line for a 5-digit code.

    The first digit sets the lift the airfoil was designed for, the second one the position of the
    highest point, and the third one is 1 for a reflex tail and 0 for a normal one.

    Args:
        code: A valid 5-digit code.
        x: Positions along the chord, from 0 to 1.

    Returns:
        The height of the middle line at each position.

    Raises:
        ValueError: If the tables have no constants for this code.
    """
    design_cl_digit = int(code[0])
    max_camber_digit = int(code[1])
    reflex_digit = int(code[2])

    if design_cl_digit == 0:
        return np.zeros_like(x)
    if reflex_digit not in (0, 1):
        raise ValueError(f"Unsupported NACA 5-digit reflex flag in {code!r}: expected 0 or 1")

    # The constants in the tables are for a first digit of 2. Other values scale in proportion.
    cl_scale = design_cl_digit / 2.0

    if reflex_digit == 0:
        params = _NACA5_NORMAL_PARAMS.get(max_camber_digit)
        if params is None:
            raise ValueError(
                f"Unsupported NACA 5-digit code {code!r}: second digit must be 1-5 for non-reflex mean lines"
            )
        m, k1 = params
        k1 *= cl_scale

        # A cubic curve in the front part, followed by a straight line down to the tail.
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

    # Reflex airfoils use a cubic curve in both parts, so that the tail can bend up.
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
    """Trace the upper surface from the trailing edge and return along the lower surface.

    The result is one closed line around the airfoil: tail -> top -> nose -> bottom -> tail.

    Args:
        naca_code: The code of the airfoil.

    Returns:
        The x and y values of the points.
    """
    code = _validate_naca_code(naca_code)
    # Use 4,097 points here, many more than the final 200, so that the shape is very accurate
    # before we sample it.
    #
    # Resolve the nose before projecting normal offsets onto the requested grid.
    x = (1 - np.cos(np.linspace(0, np.pi, 4097))) / 2
    thickness = int(code[-2:]) / 100.0
    half_width = _build_thickness_distribution(x, thickness)
    if len(code) == 4:
        camber = _build_naca4_camber_line(code, x)
    else:
        camber = _build_naca5_camber_line(code, x)

    half_width[-1] = 0.0  # Remove roundoff at the closed trailing edge.
    # The thickness is added at a right angle to the middle line and not straight up. theta is the
    # slope of the middle line as an angle. dx and dy split the half-thickness into a horizontal
    # and a vertical part.
    theta = np.arctan(np.gradient(camber, x))
    dx, dy = half_width * np.sin(theta), half_width * np.cos(theta)
    # [::-1] reverses the upper surface so that it starts at the tail. [1:] skips the first point
    # of the lower surface, because the nose is already in the list.
    return (
        np.concatenate(((x - dx)[::-1], (x + dx)[1:])),
        np.concatenate(((camber + dy)[::-1], (camber - dy)[1:])),
    )


def generate_naca_geometry(naca_code: str, x_grid: ArrayLike) -> dict[str, FloatArray]:
    """Draw a NACA airfoil on the model's stations.

    The stations span the full section from its most upstream point to the trailing edge.

    Args:
        naca_code: The code of the airfoil, for example "2412".
        x_grid: The shared Chebyshev stations.

    Returns:
        The stations "station_grid", the nose position "x_le" and the heights "airfoil_y" [2, 200].

    Raises:
        ValueError: If the code is invalid or the shape cannot be split into two surfaces.
    """
    grid = np.asarray(x_grid, dtype=np.float32)
    validate_grid(grid)
    x, y = _contour(naca_code)
    # The return arc of a cambered nose can cross x/c = 0 on the lower branch.
    # Split the complete contour once so both branches share the same nose.
    nose = int(np.argmin(x))
    # Go from the nose back to the start of the list for the upper surface, and from the nose to
    # the end for the lower one. Both now run from nose to tail.
    upper, lower = slice(nose, None, -1), slice(nose, None)
    x_le = np.asarray(x[nose], dtype=np.float32)
    stations = physical_stations(grid, x_le)

    branches = []
    for side in (upper, lower):
        # x must always increase from nose to tail. Otherwise one x would have two heights and we
        # could not interpolate.
        if np.any(np.diff(x[side]) <= 0):
            raise ValueError(f"NACA {naca_code} cannot be represented by two monotone chordwise branches")
        # Read the height of the fine outline at each of our 200 stations.
        branch = np.interp(stations, x[side], y[side])
        branch[0] = y[nose]  # Avoid splitting the nose when x_le rounds to float32.
        branches.append(branch)
    return {"station_grid": grid, "x_le": x_le, "airfoil_y": np.stack(branches).astype(np.float32)}


def build_flow_params(aoa_deg: float, re: float) -> FloatArray:
    """Build the model's flow-condition input vector.

    The three numbers are the sine of the angle, the cosine of the angle, and the Reynolds number
    scaled so that 2 to 6 million becomes 0 to 1.

    Args:
        aoa_deg: Angle of attack in degrees.
        re: Reynolds number.

    Returns:
        An array with three numbers.
    """
    re_norm = (float(re) - RE_MIN) / (RE_MAX - RE_MIN)
    aoa_rad = np.radians(float(aoa_deg))
    return np.array([np.sin(aoa_rad), np.cos(aoa_rad), re_norm], dtype=np.float32)


def model_ordinates(stations: FloatArray, airfoil_y: FloatArray) -> FloatArray:
    """Extend the estimated final wall-face height to the edge, as in CFD preprocessing.

    In the training data, the last known point of each surface is the center of the last wall
    face, just before the tail. Its height is repeated up to the tail, so the two surfaces do not
    quite meet there. A shape from a formula closes perfectly. To give the model the kind of input
    it was trained on, we copy that small effect here.

    Args:
        stations: The real x positions, [200].
        airfoil_y: The heights of a closed outline or a prepared case, [2, 200].

    Returns:
        A copy with the closed tip converted. Open or already prepared tails stay unchanged.
    """
    result: FloatArray = airfoil_y.copy()
    # The radius calculation assumes both sides end at (1, 0). A prepared tail has a gap,
    # even when rounding makes its last two samples differ slightly. Leave collapsed tips for
    # the shape warning so that a malformed tail cannot be silently repaired.
    if np.any(np.abs(result[:, -1]) > 1e-7) or result[0, -2] - result[1, -2] <= 1e-7:
        return result
    # Horizontal distance from each station to the tail at x = 1.
    dx = 1.0 - stations.astype(np.float64)
    for y in result:
        # Straight-line distance from each surface point to the tip of the tail at (1, 0).
        distance = np.hypot(dx, y.astype(np.float64))
        # Bracket the last face independently on each side of the closed section.
        i = np.flatnonzero(distance >= _LAST_FACE_DISTANCE)[-1]
        # Interpolate the height at exactly that distance, using the stations just before and just
        # after it. np.interp needs increasing positions, and the distance shrinks towards the
        # tail, so reverse both lists with [::-1].
        radii = distance[i : i + 2][::-1]
        heights = y[i : i + 2][::-1]
        # Give all stations behind that point the same height.
        y[i + 1 :] = np.interp(_LAST_FACE_DISTANCE, radii, heights)
    return result


def generate_naca_sample(
    naca_code: str, x_grid: ArrayLike, aoa_deg: float, re: float
) -> dict[str, FloatArray]:
    """Build model inputs for a procedural airfoil.

    This has the same input arrays as a prepared CFD case, but no Cp, Cf, Cl or Cd, because nobody
    simulated this airfoil. Use generate_naca_geometry for its closed outline.

    Args:
        naca_code: The code of the airfoil, for example "2412".
        x_grid: The shared Chebyshev stations.
        aoa_deg: Angle of attack in degrees.
        re: Reynolds number.

    Returns:
        The arrays station_grid, x_le, airfoil_y and flow_params.
    """
    geometry = generate_naca_geometry(naca_code, x_grid)
    stations = physical_stations(geometry["station_grid"], geometry["x_le"])
    return {
        **geometry,
        "airfoil_y": model_ordinates(stations, geometry["airfoil_y"]),
        "flow_params": build_flow_params(aoa_deg, re),
    }
