"""Chord stations shared by preprocessing, model inputs and checkpoints.

Each surface is described at 200 positions along the chord. They are not evenly spaced. There are
many near the nose and the tail, where things change quickly, and fewer in the middle.

Two kinds of position are used:

- ξ (xi, stored as station_grid): always runs from exactly 0 to 1 and is the same for every airfoil.
- physical x/c: the real position. It can start slightly below 0, because the nose of a curved
  airfoil can stick out in front of the nominal origin.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

N_STATIONS = 200
FloatArray = NDArray[np.float32]


def chebyshev_grid(count: int = N_STATIONS) -> FloatArray:
    """Return ascending Chebyshev–Lobatto nodes on [0, 1], including both edges.

    Picture points spread evenly along a half circle, and look straight down at them. Seen from
    above, they are close together at both ends and further apart in the middle. That is this
    grid.

    Args:
        count: Number of stations.

    Returns:
        The positions from 0 to 1, in increasing order.

    Raises:
        ValueError: If count is less than 2.
    """
    if count < 2:
        raise ValueError("A chord needs at least two stations")
    # Evenly spaced angles along the half circle, from 0 to 180 degrees.
    angles = np.linspace(0.0, np.pi, count)
    # The cosine gives the position seen from above, from 1 down to -1. The rest of the formula
    # flips and shrinks that range so it runs from 0 up to 1.
    return ((1.0 - np.cos(angles)) / 2.0).astype(np.float32)


# Built once here, so the whole project uses exactly the same numbers.
CHEBYSHEV = chebyshev_grid()
# Reference for the sampling plot only.
UNIFORM = np.linspace(0, 1, N_STATIONS, dtype=np.float32)


def physical_stations(xi: ArrayLike, x_le: ArrayLike) -> FloatArray:
    """Map shared nodes ξ to physical x/c from each profile's nose to x/c = 1.

    ξ = 0 becomes the nose position x_le and ξ = 1 stays at 1. Everything in between is stretched
    evenly. The affine form below preserves both endpoints even for a negative nose x.

    Args:
        xi: The shared positions, from 0 to 1.
        x_le: The nose position. Either one number, or one per airfoil.

    Returns:
        One grid for a single nose, or one row per airfoil.

    Raises:
        ValueError: If an input is invalid or the positions do not increase.
    """
    nodes = np.asarray(xi, dtype=np.float32)
    nose = np.asarray(x_le, dtype=np.float32)
    if nodes.ndim != 1 or nodes.size < 2 or not np.all((0 <= nodes) & (nodes <= 1)):
        raise ValueError("Expected a sequence of chord stations in [0, 1]")
    if nose.ndim > 1 or not np.isfinite(nose).all() or np.any(nose >= 1):
        raise ValueError("Expected a finite x_le upstream of x/c = 1")
    # nose[..., None] adds a dimension at the end, so NumPy combines every nose with all stations.
    # The result has one row of stations per nose.
    stations = np.asarray(nodes + nose[..., None] * (1 - nodes), dtype=np.float32)
    # Distinct nodes can round to the same float32 value for nearly zero chords.
    if np.any(np.diff(stations, axis=-1) <= 0):
        raise ValueError("Chord nodes and x_le must yield strictly increasing float32 stations")
    return stations


def validate_grid(x: ArrayLike) -> None:
    """Check that these are the shared Chebyshev–Lobatto stations.

    A trained model only works with the stations it was trained on. This stops any other grid with
    a clear error.

    Args:
        x: The stations to check.

    Raises:
        ValueError: If these are not the 200 Chebyshev stations.
    """
    values = np.asarray(x, dtype=np.float32)
    if not np.array_equal(values, CHEBYSHEV):
        raise ValueError(f"Expected the Chebyshev grid with {N_STATIONS} stations")
