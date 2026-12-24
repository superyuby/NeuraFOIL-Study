"""Fit input statistics and fixed target scales on the training partition.

Neural networks learn best when all numbers have a similar size, roughly between -3 and 3. Our
quantities do not: Cp can be around -5 while Cf is around 0.003. So we shift and scale each
quantity, and undo that after the prediction.

Inputs (shape and flow) use the mean and the standard deviation. Targets (Cp, Cf, Cl, Cd) use the
median and the average distance to the median. The median is the middle value and does not react
much to a few extreme cases.

All numbers come from the training cases only. The validation and test cases must stay unknown to
the model.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from .grid import N_STATIONS, validate_grid
from .io import SHAPES

# Store plain Python values so checkpoints work with torch.load(weights_only=True).
Stats = dict[str, float | list[float] | list[list[float]]]


def training_stats(train: Mapping[str, ArrayLike]) -> Stats:
    """Fit the distribution with equal weight on original and reflected airfoils.

    During training, half of the airfoils are flipped upside down (see dataset.py). The statistics
    therefore count every airfoil twice, once in each orientation.

    Standardize the inputs. Center each target on its median predictor and divide by that
    predictor's training MAE, one scalar per quantity. The resulting absolute residuals weight all
    cases and stations equally.

    The "median predictor" is the simplest model you can think of: it always answers with the
    median of the training data. After scaling, that model has an error of 1. So a loss of 0.1
    means that, on average, our network makes ten times smaller errors than this simple guess.

    Args:
        train: The training cases in real units.

    Returns:
        The averages and scales by name, as plain Python numbers and lists.
    """
    x = np.asarray(train["station_grid"], dtype=np.float32)
    validate_grid(x)
    nose = np.asarray(train["x_le"], dtype=np.float32)
    stats: Stats = {
        "station_grid": x.tolist(),
        "x_le_range": [float(np.min(nose)), float(np.max(nose))],
    }
    y = np.asarray(train["airfoil_y"], dtype=np.float64)
    flow = np.asarray(train["flow_params"], dtype=np.float64)
    # How to flip each input. For the shape, swap upper and lower ([:, ::-1]) and change the sign
    # of the heights. For the flow, only the sine of the angle changes sign.
    for prefix, original, reflected in (
        ("airfoil_y", y, -y[:, ::-1, :]),
        ("flow", flow, flow * [-1, 1, 1]),
    ):
        values = np.concatenate((original, reflected), axis=0)
        # axis=0 averages over the cases, so each station gets its own mean and spread. If a value
        # never changes, its spread is 0, and we use 1 to avoid dividing by zero.
        std = values.std(axis=0)
        stats[f"{prefix}_mean"] = values.mean(axis=0).astype(np.float32).tolist()
        stats[f"{prefix}_std"] = np.where(std < 1e-8, 1, std).astype(np.float32).tolist()

    for field in ("cp", "cf"):
        # The median has one value per station. The scale is a single number for the whole curve,
        # so that an error of the same size costs the same everywhere on the airfoil.
        #
        # Reflection swaps surfaces. Pooling them gives the same median profile
        # as explicitly adding mirrors, without duplicating all the field data.
        values = np.asarray(train[field], dtype=np.float64)
        median = np.median(values, axis=(0, 1))
        stats[f"{field}_median"] = median.astype(np.float32).tolist()
        stats[f"{field}_scale"] = float(np.float32(np.abs(values - median).mean()))

    # Flipping an airfoil reverses its lift and keeps its drag. Lift and drag each get their own
    # median and scale.
    forces = np.asarray(train["coeffs"], dtype=np.float64)
    forces = np.concatenate((forces, forces * [-1, 1]), axis=0)
    center = np.median(forces, axis=0)
    stats["coeff_median"] = center.astype(np.float32).tolist()
    stats["coeff_scale"] = np.abs(forces - center).mean(axis=0).astype(np.float32).tolist()
    validate_stats(stats)
    return stats


def target_scales(stats: Mapping[str, ArrayLike]) -> dict[str, float]:
    """Return the typical size of each quantity the network predicts.

    These are the numbers by which each error is divided in the loss.

    Args:
        stats: The result of training_stats.

    Returns:
        One number each for "cp", "cf", "cl" and "cd".
    """
    cl, cd = np.asarray(stats["coeff_scale"])
    return {
        "cp": float(np.asarray(stats["cp_scale"])),
        "cf": float(np.asarray(stats["cf_scale"])),
        "cl": float(cl),
        "cd": float(cd),
    }


def validate_stats(stats: Mapping[str, ArrayLike]) -> None:
    """Reject missing, nonfinite or broadcastable but incorrectly shaped checkpoint statistics.

    The statistics are saved together with the weights. Wrong statistics would give wrong
    predictions without any error message, so check them each time a model is loaded.

    Args:
        stats: The statistics to check.

    Raises:
        ValueError: If an entry is missing, has the wrong shape or an impossible value.
    """
    validate_grid(stats.get("station_grid", []))
    # x_le_range holds the smallest and largest nose position in the training cases.
    limits = np.asarray(stats.get("x_le_range", []), dtype=np.float32)
    if limits.shape != (2,) or not np.isfinite(limits).all() or not limits[0] <= limits[1] < 1:
        raise ValueError("Expected a finite, ordered x_le_range below 1")
    # The expected shape of each entry. () means a single number.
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
        # We divide by these values, so they must be larger than zero.
        if key.endswith(("_std", "_scale")) and np.any(values <= 0):
            raise ValueError(f"Expected positive {key}. Check for constant training targets.")


def same_stats(left: Mapping[str, ArrayLike], right: Mapping[str, ArrayLike]) -> bool:
    """Compare every field, including the grid and the output scales, on the CPU.

    Two models can only be compared fairly if they used exactly the same scaling.

    Args:
        left: The first set of statistics.
        right: The second set.

    Returns:
        True if all names and numbers are equal.
    """
    return left.keys() == right.keys() and all(np.array_equal(left[k], right[k]) for k in left)
