"""Field and force errors in physical units, paired by airfoil and seed.

This file answers two questions. How wrong is one model? And is the difference between two models
real, or could it come from the particular test cases we happened to pick?

The main measure is the MAE (mean absolute error): take prediction minus truth, drop the sign, and
average.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data.forces import reconstruct_forces

# One line of the results table: column name -> value.
Row = dict[str, str | int | float]
# One array of errors per quantity, with one number per airfoil.
ErrorArrays = dict[str, NDArray[np.float64]]
# The quantities for which we compare the two models airfoil by airfoil.
PAIRED_METRICS = ("cp", "cf", "cl", "cd")


def error_metrics(
    predictions: Mapping[str, np.ndarray], cases: Mapping[str, np.ndarray]
) -> tuple[dict[str, float], ErrorArrays]:
    """Compute the errors of one model on one split.

    Cp and Cf MAEs weight stations equally on both surfaces. For the suction peak, compare the two
    minimum Cp values independently on each surface in the first 10% of the normalized chord,
    regardless of their exact locations.

    Args:
        predictions: The model's answers, with "cp" and "cf" [cases, 2, stations] and "coeffs"
            [cases, 2].
        cases: The true values under the same names, plus "station_grid" (the stations) and "flow_params".

    Returns:
        Two dictionaries. The first has one number per metric for the whole split. The second has
        one absolute Cp, Cf, Cl and Cd error per airfoil, which we need later to compare two models
        case by case.

    Raises:
        ValueError: If a shape is wrong, there are no cases, or an error is not a finite number.
    """
    # x holds the shared station positions, from 0 (nose) to 1 (tail).
    x = cases["station_grid"]
    if x.ndim != 1 or not np.isfinite(x).all() or not (x <= 0.1).any():
        raise ValueError("Expected normalized chord stations covering the leading edge")
    count = len(cases["flow_params"])
    if not count:
        raise ValueError("Expected at least one case")
    errors: ErrorArrays = {}
    # Compute |prediction - truth| for each quantity.
    #
    # Shapes: Cp and Cf are [cases, 2 surfaces, stations]. The coefficients are [cases, 2], where
    # the 2 stands for lift and drag.
    for key in ("cp", "cf", "coeffs"):
        shape = (count, 2) if key == "coeffs" else (count, 2, len(x))
        # NumPy can silently stretch ("broadcast") an array of the wrong shape to make a
        # subtraction work. That would give a wrong error without any warning, so check the shapes
        # first.
        if predictions[key].shape != shape or cases[key].shape != shape:
            raise ValueError(f"Expected {key} predictions and targets of shape {shape}")
        # float64 has more digits than the stored float32, so the average stays accurate.
        errors[key] = np.abs(np.subtract(predictions[key], cases[key], dtype=np.float64))
        if not np.isfinite(errors[key]).all():
            raise ValueError(f"Non-finite error for {key}")

    # .T swaps rows and columns, so this splits the [cases, 2] table into a lift column and a drag
    # column.
    cl, cd = errors["coeffs"].T
    # axis=(1, 2) averages over surfaces and stations but keeps the cases apart. The result has
    # one number per airfoil.
    per_case = {
        "cp": errors["cp"].mean(axis=(1, 2)),
        "cf": errors["cf"].mean(axis=(1, 2)),
        "cl": cl,
        "cd": cd,
    }
    # The suction peak is the lowest Cp near the nose. It matters a lot for lift. "leading" is a
    # True/False mask that selects the stations in the first 10%.
    leading = x <= 0.1
    predicted_peak = predictions["cp"][..., leading].min(axis=-1)
    observed_peak = cases["cp"][..., leading].min(axis=-1)
    metrics = {
        # Now average over the airfoils to get one number per metric.
        "cp": float(per_case["cp"].mean()),
        "cf": float(per_case["cf"].mean()),
        "cp_peak": float(np.abs(predicted_peak - observed_peak).mean(dtype=np.float64)),
        "cl": float(cl.mean()),
        "cd": float(cd.mean()),
        # 95% of the airfoils have a drag error below this value. It shows how bad the difficult
        # cases are, which an average can hide.
        "cd_p95": float(np.percentile(cd, 95)),
    }
    # Also report the drag error for steep angles only (above 12.5 degrees up or down), where the
    # flow is harder to predict. The cosine gets smaller as the angle grows in either direction,
    # so "small cosine" means "steep angle".
    #
    # Compare in the stored precision so cases exactly on the boundary are excluded.
    cosine = cases["flow_params"][:, 1]
    high = cosine < np.asarray(np.cos(np.deg2rad(12.5)), dtype=cosine.dtype)
    # Skip this metric when the split has no steep cases. The mean of nothing is undefined.
    if high.any():
        metrics["cd_high"] = float(cd[high].mean())
    return metrics, per_case


def field_metrics(predictions: Mapping[str, np.ndarray], cases: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Compute exploratory metrics after error_metrics validates the predictions."""
    grid = np.asarray(cases["station_grid"], dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("Expected strictly increasing stations from 0 to 1")
    # Take the absolute value before integration to prevent cancellation.
    widths = np.diff(grid)
    result = {}
    for key in ("cp", "cf"):
        error = np.abs(np.subtract(predictions[key], cases[key], dtype=np.float64))
        midpoint = 0.5 * (error[..., :-1] + error[..., 1:])
        result[f"{key}_chord"] = float(np.mean(np.sum(midpoint * widths, axis=-1)))

    fields = {**cases, "cp": predictions["cp"], "cf": predictions["cf"]}
    lift, drag = reconstruct_forces(fields)
    pressure_reference, _ = reconstruct_forces(cases)
    # Cf is projected along the freestream and cannot supply the viscous part of lift.
    result["cl_pressure"] = float(np.abs(lift - pressure_reference).mean())
    result["cl_from_cp"] = float(np.abs(lift - cases["coeffs"][:, 0]).mean())
    result["cd_from_fields"] = float(np.abs(drag - cases["coeffs"][:, 1]).mean())
    result["cd_gap"] = float(np.abs(drag - predictions["coeffs"][:, 1]).mean())
    return result


def paired_interval(differences: ArrayLike) -> tuple[float, float, float]:
    """Compute the mean paired MAE difference and its 95% case bootstrap interval.

    The bootstrap works like this. Pretend we could collect the test set again by drawing the same
    number of cases from it at random, where a case can be drawn twice. Do that 5,000 times and
    see how much the average moves. The range that holds the middle 95% of those averages is the
    interval. If it does not contain zero, the difference is unlikely to come from the choice of
    cases.

    Resampling cases after averaging seeds conditions on the fitted models. In other words, the
    interval says nothing about how much the result would change if we trained the models again.

    Args:
        differences: A table of [seeds, cases]. Each column is the same CFD case across seeds.

    Returns:
        The mean, the lower end and the upper end of the interval.

    Raises:
        ValueError: If the table is empty, has the wrong shape or contains NaN or infinity.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty [seeds, cases] matrix of error differences")
    # First average over seeds, so each airfoil has a single difference.
    by_case = values.mean(axis=0)
    # Draw 5,000 new test sets. The fixed 42 makes the "random" draws the same on every run, so
    # the report does not change when you repeat it.
    draws = np.random.default_rng(42).choice(by_case, size=(5000, len(by_case)))
    # Average each drawn test set, then cut off the lowest 2.5% and the highest 2.5%.
    lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return float(by_case.mean()), float(lo), float(hi)
