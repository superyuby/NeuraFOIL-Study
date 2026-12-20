"""Helpers for generating procedural NACA airfoils on the repo's fixed x-grid."""

from __future__ import annotations

import numpy as np

RE_MIN = 2e6
RE_MAX = 6e6
X_GRID_POINT_COUNT = 200
X_GRID = np.linspace(0.0, 1.0, X_GRID_POINT_COUNT, dtype=np.float32)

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
    if not code.isdigit():
        raise ValueError(f"NACA code must contain digits only: {naca_code!r}")
    if len(code) not in (4, 5):
        raise ValueError(f"Only NACA 4-digit and 5-digit codes are supported: {naca_code!r}")
    return code


def _build_thickness_distribution(x: np.ndarray, thickness: float) -> np.ndarray:
    return (
        5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    )


def _build_naca4_camber_line(code: str, x: np.ndarray) -> np.ndarray:
    max_camber = int(code[0]) / 100.0
    max_camber_pos = int(code[1]) / 10.0

    camber = np.zeros_like(x)
    if max_camber <= 0.0 or max_camber_pos <= 0.0:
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


def _build_naca5_camber_line(code: str, x: np.ndarray) -> np.ndarray:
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

    params = _NACA5_REFLEX_PARAMS.get(max_camber_digit)
    if params is None:
        raise ValueError(
            f"Unsupported NACA 5-digit code {code!r}: second digit must be 2-5 for reflex mean lines"
        )
    m, k1, k2_over_k1 = params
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


def generate_naca_airfoil_y(naca_code: str, x_grid) -> np.ndarray:
    """Generate upper/lower surface y-values on a shared x-grid."""
    code = _validate_naca_code(naca_code)
    x = np.asarray(x_grid, dtype=np.float64)

    thickness = int(code[-2:]) / 100.0
    thickness_dist = _build_thickness_distribution(x, thickness)
    if len(code) == 4:
        camber = _build_naca4_camber_line(code, x)
    else:
        camber = _build_naca5_camber_line(code, x)

    upper_y = camber + thickness_dist
    lower_y = camber - thickness_dist
    return np.stack([upper_y, lower_y], axis=0).astype(np.float32)


def build_flow_params(aoa_deg: float, re: float) -> np.ndarray:
    """Build the model's flow-condition input vector."""
    re_norm = (float(re) - RE_MIN) / (RE_MAX - RE_MIN)
    aoa_rad = np.radians(float(aoa_deg))
    return np.array([np.sin(aoa_rad), np.cos(aoa_rad), re_norm], dtype=np.float32)


def generate_naca_sample(naca_code: str, x_grid, aoa_deg: float, re: float):
    """Generate a procedural sample dict for predict.py."""
    return {
        "airfoil_y": generate_naca_airfoil_y(naca_code, x_grid),
        "flow_params": build_flow_params(aoa_deg, re),
        "cp_x": np.asarray(x_grid, dtype=np.float32),
    }
