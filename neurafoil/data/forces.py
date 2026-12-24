"""Reconstruct section forces from sampled pressure and drag-direction wall shear.

This is a check of our data and is not used for training. If the 200 stations describe the surface
well, adding up the pressure and friction along it should give almost the same drag as the
original simulation.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .grid import physical_stations


def reconstruct_forces(cases: Mapping[str, ArrayLike]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the sampled fields on a closed, counterclockwise contour.

    Walk once around the airfoil in small straight steps. On each step, pressure pushes at a right
    angle to the surface and friction pulls along the wind. Add up all these small forces.

    Args:
        cases: A batch from read_cases with a common normalized station_grid grid, one x_le per case and
            upper/lower fields in physical units.

    Returns:
        Pressure lift and total drag coefficients, each shaped (batch,). The stored Cf is already
        projected along the freestream, so the viscous contribution to lift cannot be recovered
        from it.

    Raises:
        ValueError: If the arrays do not fit together or contain NaN or infinity.
    """
    # Load the inputs and check that they fit together.
    xi = np.asarray(cases["station_grid"])
    x_le = np.asarray(cases["x_le"])
    flow = np.asarray(cases["flow_params"], dtype=np.float64)
    if xi.ndim != 1 or xi.size < 2 or not np.isfinite(xi).all() or np.any(np.diff(xi) <= 0):
        raise ValueError("Expected one increasing station_grid grid shared by all cases")
    if x_le.ndim != 1 or flow.shape != (x_le.size, 3) or not np.isfinite(flow).all():
        raise ValueError("Expected one x_le and three finite flow_params per case")
    # The real x position of every station, one row per airfoil.
    x = physical_stations(xi, x_le).astype(np.float64)

    # Arrange a field in the order in which we walk around the airfoil.
    def contour(field: str) -> NDArray[np.float64]:
        values = np.asarray(cases[field], dtype=np.float64)
        if values.shape != (len(x_le), 2, x.shape[1]) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {field} on both surfaces of each case")
        # Index 1 is the lower surface and index 0 the upper one. [::-1] reverses the direction.
        # The first point is repeated at the end to close the loop.
        #
        # Follow the lower surface to the tail and the upper surface back to the nose.
        return np.concatenate((values[:, 1], values[:, 0, ::-1], values[:, 1, :1]), axis=1)

    # np.diff gives the difference between neighbors, so dx and dy are the horizontal and vertical
    # size of each step.
    #
    # Straight connectors across any edge gaps have zero dx but contribute dy and length.
    dx = np.diff(np.concatenate((x, x[:, ::-1], x[:, :1]), axis=1))
    dy = np.diff(contour("airfoil_y"))
    cp, cf = contour("cp"), contour("cf")
    # Use the average of both ends as the value on each step.
    cp_mid = (cp[:, :-1] + cp[:, 1:]) / 2
    cf_mid = (cf[:, :-1] + cf[:, 1:]) / 2
    # Force = pressure x length, at a right angle to the surface. For a step (dx, dy), this gives
    # a part along the chord (axial) and a part at a right angle to the chord (normal). The signs
    # follow from walking counterclockwise.
    axial = -(cp_mid * dy).sum(axis=1)
    normal = (cp_mid * dx).sum(axis=1)
    # hypot(dx, dy) is the length of the step. Cf already points along the wind, so it adds
    # directly to the drag.
    friction_drag = (cf_mid * np.hypot(dx, dy)).sum(axis=1)
    # So far, the forces follow the airfoil. Lift and drag are defined relative to the wind, so
    # rotate them by the angle of attack.
    sin_alpha, cos_alpha = flow[:, 0], flow[:, 1]
    lift_pressure = normal * cos_alpha - axial * sin_alpha
    drag = axial * cos_alpha + normal * sin_alpha + friction_drag
    return lift_pressure, drag
