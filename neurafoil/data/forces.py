"""Reconstruct section forces from sampled pressure and drag-direction wall shear."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .grid import physical_stations


def reconstruct_forces(cases: Mapping[str, ArrayLike]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the sampled fields on a closed, counterclockwise contour.

    Args:
        cases: A batch from read_cases with a common normalized cp_x grid,
            one x_le per case and upper/lower fields in physical units.

    Returns:
        Pressure lift and total drag coefficients, each shaped (batch,).
        The stored Cf is already projected along the freestream, so the
        viscous contribution to lift cannot be recovered from it.
    """
    xi = np.asarray(cases["cp_x"])
    x_le = np.asarray(cases["x_le"])
    flow = np.asarray(cases["flow_params"], dtype=np.float64)
    if xi.ndim != 1 or xi.size < 2 or not np.isfinite(xi).all() or np.any(np.diff(xi) <= 0):
        raise ValueError("Expected one increasing cp_x grid shared by all cases")
    if x_le.ndim != 1 or flow.shape != (x_le.size, 3) or not np.isfinite(flow).all():
        raise ValueError("Expected one x_le and three finite flow_params per case")
    x = physical_stations(xi, x_le).astype(np.float64)

    def contour(field: str) -> NDArray[np.float64]:
        values = np.asarray(cases[field], dtype=np.float64)
        if values.shape != (len(x_le), 2, x.shape[1]) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {field} on both surfaces of each case")
        # Follow the lower surface to the tail and the upper surface back to the nose.
        return np.concatenate((values[:, 1], values[:, 0, ::-1], values[:, 1, :1]), axis=1)

    # Straight connectors across any edge gaps have zero dx but contribute dy and length.
    dx = np.diff(np.concatenate((x, x[:, ::-1], x[:, :1]), axis=1))
    dy = np.diff(contour("airfoil_y"))
    cp, cf = contour("cp"), contour("cf")
    cp_mid = (cp[:, :-1] + cp[:, 1:]) / 2
    cf_mid = (cf[:, :-1] + cf[:, 1:]) / 2
    axial = -(cp_mid * dy).sum(axis=1)
    normal = (cp_mid * dx).sum(axis=1)
    friction_drag = (cf_mid * np.hypot(dx, dy)).sum(axis=1)
    sin_alpha, cos_alpha = flow[:, 0], flow[:, 1]
    lift_pressure = normal * cos_alpha - axial * sin_alpha
    drag = axial * cos_alpha + normal * sin_alpha + friction_drag
    return lift_pressure, drag
