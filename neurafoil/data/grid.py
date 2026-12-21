"""Chord stations shared by preprocessing, model inputs and checkpoints."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

N_STATIONS = 200
FloatArray = NDArray[np.float32]


def chebyshev_grid(count: int = N_STATIONS) -> FloatArray:
    """Return ascending Chebyshev–Lobatto nodes on [0, 1], including both edges."""
    if count < 2:
        raise ValueError("A chord needs at least two stations")
    angles = np.linspace(0.0, np.pi, count)
    return ((1.0 - np.cos(angles)) / 2.0).astype(np.float32)


CHEBYSHEV = chebyshev_grid()
# Reference for the sampling plot only.
UNIFORM = np.linspace(0, 1, N_STATIONS, dtype=np.float32)


def physical_stations(xi: ArrayLike, x_le: ArrayLike) -> FloatArray:
    """Map shared nodes ξ to physical x/c from each profile's nose to x/c = 1.

    A scalar leading edge gives a single grid. A vector gives one row per case.
    The affine form below preserves both endpoints even for a negative nose x.
    """
    nodes = np.asarray(xi, dtype=np.float32)
    nose = np.asarray(x_le, dtype=np.float32)
    if nodes.ndim != 1 or nodes.size < 2 or not np.all((0 <= nodes) & (nodes <= 1)):
        raise ValueError("Expected a sequence of chord stations in [0, 1]")
    if nose.ndim > 1 or not np.isfinite(nose).all() or np.any(nose >= 1):
        raise ValueError("Expected a finite x_le upstream of x/c = 1")
    stations = np.asarray(nodes + nose[..., None] * (1 - nodes), dtype=np.float32)
    # Distinct nodes can round to the same float32 value for nearly zero chords.
    if np.any(np.diff(stations, axis=-1) <= 0):
        raise ValueError("Chord nodes and x_le must yield strictly increasing float32 stations")
    return stations


def grid_name(x: ArrayLike) -> str:
    """Validate the common Chebyshev–Lobatto nodes before mapping them to a profile."""
    values = np.asarray(x, dtype=np.float32)
    if not np.array_equal(values, CHEBYSHEV):
        raise ValueError(f"Expected the Chebyshev grid with {N_STATIONS} stations")
    return "chebyshev"
