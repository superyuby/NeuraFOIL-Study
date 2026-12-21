"""Fit input statistics and fixed target scales on the training partition."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from .grid import N_STATIONS, grid_name
from .io import SHAPES

# Store plain Python values so checkpoints work with torch.load(weights_only=True).
Stats = dict[str, float | list[float] | list[list[float]]]


def training_stats(train: Mapping[str, ArrayLike]) -> Stats:
    """Fit the distribution with equal weight on original and reflected airfoils.

    Standardize the inputs. Center each target on its median predictor and
    divide by that predictor's training MAE, one scalar per quantity. The
    resulting absolute residuals weight all cases and stations equally.
    """
    x = np.asarray(train["cp_x"], dtype=np.float32)
    grid_name(x)
    nose = np.asarray(train["x_le"], dtype=np.float32)
    stats: Stats = {
        "cp_x": x.tolist(),
        "x_le_range": [float(np.min(nose)), float(np.max(nose))],
    }
    y = np.asarray(train["airfoil_y"], dtype=np.float64)
    flow = np.asarray(train["flow_params"], dtype=np.float64)
    for prefix, original, reflected in (
        ("airfoil_y", y, -y[:, ::-1, :]),
        ("flow", flow, flow * [-1, 1, 1]),
    ):
        values = np.concatenate((original, reflected), axis=0)
        std = values.std(axis=0)
        stats[f"{prefix}_mean"] = values.mean(axis=0).astype(np.float32).tolist()
        stats[f"{prefix}_std"] = np.where(std < 1e-8, 1, std).astype(np.float32).tolist()

    for field in ("cp", "cf"):
        # Reflection swaps surfaces. Pooling them gives the same median profile
        # as explicitly adding mirrors, without duplicating all the field data.
        values = np.asarray(train[field], dtype=np.float64)
        median = np.median(values, axis=(0, 1))
        stats[f"{field}_median"] = median.astype(np.float32).tolist()
        stats[f"{field}_scale"] = float(np.float32(np.abs(values - median).mean()))

    forces = np.asarray(train["coeffs"], dtype=np.float64)
    forces = np.concatenate((forces, forces * [-1, 1]), axis=0)
    center = np.median(forces, axis=0)
    stats["coeff_median"] = center.astype(np.float32).tolist()
    stats["coeff_scale"] = np.abs(forces - center).mean(axis=0).astype(np.float32).tolist()
    validate_stats(stats)
    return stats


def target_scales(stats: Mapping[str, ArrayLike]) -> dict[str, float]:
    """Expose the four training MAEs in physical units for study plans and reports."""
    cl, cd = np.asarray(stats["coeff_scale"])
    return {
        "cp": float(np.asarray(stats["cp_scale"])),
        "cf": float(np.asarray(stats["cf_scale"])),
        "cl": float(cl),
        "cd": float(cd),
    }


def validate_stats(stats: Mapping[str, ArrayLike]) -> None:
    """Reject missing, nonfinite or broadcastable but incorrectly shaped checkpoint statistics."""
    grid_name(stats["cp_x"])
    limits = np.asarray(stats.get("x_le_range", []), dtype=np.float32)
    if limits.shape != (2,) or not np.isfinite(limits).all() or not limits[0] <= limits[1] < 1:
        raise ValueError("Expected a finite, ordered x_le_range below 1")
    shapes = {
        "airfoil_y_mean": SHAPES["airfoil_y"],
        "airfoil_y_std": SHAPES["airfoil_y"],
        "flow_mean": SHAPES["flow_params"],
        "flow_std": SHAPES["flow_params"],
        "cp_median": (N_STATIONS,),
        "cf_median": (N_STATIONS,),
        "cp_scale": (),
        "cf_scale": (),
        "coeff_median": SHAPES["coeffs"],
        "coeff_scale": SHAPES["coeffs"],
    }
    for key, shape in shapes.items():
        values = np.asarray(stats.get(key, []), dtype=np.float32)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Expected finite {key} with shape {shape}")
        if key.endswith(("_std", "_scale")) and np.any(values <= 0):
            raise ValueError(f"Expected positive {key}. Check for constant training targets.")


def same_stats(left: Mapping[str, ArrayLike], right: Mapping[str, ArrayLike]) -> bool:
    """Compare every field, including the grid and the output scales, on the CPU."""
    return left.keys() == right.keys() and all(np.array_equal(left[k], right[k]) for k in left)
