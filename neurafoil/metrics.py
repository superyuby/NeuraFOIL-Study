"""Field and force errors in physical units, paired by airfoil and seed."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

Row = dict[str, str | int | float]
ErrorArrays = dict[str, NDArray[np.float64]]
PAIRED_METRICS = ("cp", "cf", "cd")


def error_metrics(
    predictions: Mapping[str, np.ndarray], cases: Mapping[str, np.ndarray]
) -> tuple[dict[str, float], ErrorArrays]:
    """Return split summaries and one absolute Cp, Cf and Cd error per case.

    Cp and Cf MAEs weight stations equally on both surfaces. For the suction
    peak, compare the two minimum Cp values independently on each surface in
    the first 10% of the normalized chord, regardless of their exact locations.
    """
    x = cases["cp_x"]
    if x.ndim != 1 or not np.isfinite(x).all() or not (x <= 0.1).any():
        raise ValueError("Expected normalized chord stations covering the leading edge")
    count = len(cases["flow_params"])
    if not count:
        raise ValueError("Expected at least one case")
    errors: ErrorArrays = {}
    for key in ("cp", "cf", "coeffs"):
        shape = (count, 2) if key == "coeffs" else (count, 2, len(x))
        if predictions[key].shape != shape or cases[key].shape != shape:
            raise ValueError(f"Expected {key} predictions and targets of shape {shape}")
        errors[key] = np.abs(np.subtract(predictions[key], cases[key], dtype=np.float64))
        if not np.isfinite(errors[key]).all():
            raise ValueError(f"Non-finite error for {key}")

    cl, cd = errors["coeffs"].T
    per_case = {"cp": errors["cp"].mean(axis=(1, 2)), "cf": errors["cf"].mean(axis=(1, 2)), "cd": cd}
    leading = x <= 0.1
    predicted_peak = predictions["cp"][..., leading].min(axis=-1)
    observed_peak = cases["cp"][..., leading].min(axis=-1)
    metrics = {
        "cp": float(per_case["cp"].mean()),
        "cf": float(per_case["cf"].mean()),
        "cp_peak": float(np.abs(predicted_peak - observed_peak).mean(dtype=np.float64)),
        "cl": float(cl.mean()),
        "cd": float(cd.mean()),
        "cd_p95": float(np.percentile(cd, 95)),
    }
    # Compare in the stored precision so cases exactly on the boundary are excluded.
    cosine = cases["flow_params"][:, 1]
    high = cosine < np.asarray(np.cos(np.deg2rad(12.5)), dtype=cosine.dtype)
    if high.any():
        metrics["cd_high"] = float(cd[high].mean())
    return metrics, per_case


def paired_interval(differences: ArrayLike) -> tuple[float, float, float]:
    """Return the mean paired MAE difference and the 95% case bootstrap interval.

    Each row is one seed, each column the same CFD case across seeds.
    Resampling cases after averaging seeds conditions on the fitted models.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty [seeds, cases] matrix of error differences")
    by_case = values.mean(axis=0)
    draws = np.random.default_rng(42).choice(by_case, size=(5000, len(by_case)))
    lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return float(by_case.mean()), float(lo), float(hi)
