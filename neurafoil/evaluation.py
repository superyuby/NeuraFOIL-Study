"""Evaluate paired checkpoints on a shared validation or test split.

This file loads the trained models, lets them predict all cases of one split, and compares the
results with the simulation. The CNN and the self-attention model of the same seed always form a
pair.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .data.dataset import TensorMap, read_split
from .data.io import read_cases, read_manifest
from .data.normalization import same_stats, target_scales, training_stats
from .inference import Checkpoint, load_checkpoints, predict_cases
from .metrics import PAIRED_METRICS, ErrorArrays, Row, error_metrics, field_metrics
from .model import AirfoilCpNet, Predictions
from .provenance import (
    check_test_split,
    matches_data_fingerprint,
    read_study_plan,
    source_fingerprint,
    split_fingerprint,
    validate_distinct_inputs,
    validate_seeds,
)
from .training import objective


def _distant_response(
    model: AirfoilCpNet, stats: TensorMap, cases: TensorMap, original: TensorMap
) -> dict[str, float]:
    """Measure how a small change at the nose affects validation predictions near the tail."""
    xi = cases["station_grid"]
    # A smooth bump on the upper surface peaks at 0.001 chord at 5% and ends at 10%.
    u = (xi / 0.1).clamp(0, 1)
    modified = cases["airfoil_y"].clone()
    modified[:, 0] += 0.001 * (4 * u * (1 - u)).square()
    perturbed = predict_cases(model, stats, {**cases, "airfoil_y": modified})
    response = {}
    for key in ("cp", "cf"):
        change = (perturbed[key] - original[key])[..., xi >= 0.7].abs()
        per_case = change.mean(dim=(1, 2)).tolist()
        response[f"far_{key}"] = sum(per_case) / len(per_case)
    return response


def _weights_fingerprint(model: AirfoilCpNet) -> str:
    """Hash CPU parameters and buffers independently of checkpoint serialization."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}".encode() + b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _validated_pairs(folder: Path, seeds: list[int], split: str) -> dict[int, dict[str, Checkpoint]]:
    """Require every scheduled pair to finish before looking at any test results."""
    required = seeds
    # A subset request must still check the full test cohort.
    settings = read_study_plan(folder / "run.json") if split == "test" else None
    if settings is not None:
        required = settings["seeds"]
        if not set(seeds).issubset(required) or settings.get("variants") != ["cnn", "self_attention"]:
            raise ValueError("Test evaluation requires paired seeds from the study plan")

    # Load all pairs. This already checks that the two models of each pair match.
    pairs = {seed: load_checkpoints(folder, seed=seed) for seed in required}
    # Now compare every seed with the first one.
    reference = pairs[seeds[0]]["cnn"]
    for seed, pair in pairs.items():
        cnn = pair["cnn"]
        if not same_stats(cnn.stats, reference.stats):
            raise ValueError(f"Seed {seed} uses different normalization from seed {seeds[0]}")
        if cnn.recipe != reference.recipe:
            raise ValueError(f"Seed {seed} uses a different training recipe from seed {seeds[0]}")
    # Finally, the models must match what the plan promised.
    if settings is not None and any(settings.get(k) != v for k, v in reference.recipe.items()):
        raise ValueError("Checkpoint recipe does not match the study plan")
    if settings is not None and settings.get("target_scales") != target_scales(reference.stats):
        raise ValueError("Checkpoint target scales do not match the study plan")
    return pairs


def _validation_predictions(
    pairs: dict[int, dict[str, Checkpoint]], stats: TensorMap, cases: TensorMap
) -> dict[tuple[int, str], TensorMap]:
    """Check all saved losses before opening test data. Reuse these predictions for validation."""

    def scaled(values: TensorMap) -> Predictions:
        return (
            values["cp"] / stats["cp_scale"],
            values["cf"] / stats["cf_scale"],
            values["coeffs"] / stats["coeff_scale"],
        )

    targets = scaled(cases)
    predictions = {}
    for seed, pair in pairs.items():
        for name, fit in pair.items():
            output = predict_cases(fit.model, stats, cases)
            loss = objective(scaled(output), targets).item()
            # Allow for differences across devices. A match cannot rule out smaller changes.
            if not math.isfinite(loss) or abs(loss - fit.val_loss) > 0.05 * fit.val_loss:
                raise ValueError(
                    f"Seed {seed} {name} had a validation loss of {fit.val_loss:.5f} in training and has "
                    f"{loss:.5f} now. Check the code and numerical settings used for training."
                )
            predictions[seed, name] = output
    return predictions


def evaluate(data: Path, folder: Path, seeds: list[int], split: str) -> tuple[list[Row], ErrorArrays]:
    """Score all models and compare each pair case by case.

    The validation split also supplies an input perturbation diagnostic. Test inputs are evaluated
    only in their original form.

    Args:
        data: The folder with the prepared cases.
        folder: The folder with the trained models.
        seeds: The seeds to score.
        split: "val" or "test".

    Returns:
        The table with one row per model, and the paired differences. The differences have one
        array of [seeds, cases] per quantity, computed as self-attention error minus CNN error. A
        negative number means that self-attention was better on that case.

    Raises:
        ValueError: If the models, the data, the settings or the code do not belong together.
    """
    validate_seeds(seeds)
    if split not in ("val", "test"):
        raise ValueError("Compare models on val or test")
    # Remember which version of the code did the scoring.
    evaluation_hash = source_fingerprint()
    pairs = _validated_pairs(folder, seeds, split)
    reference = pairs[seeds[0]]["cnn"]
    stats, recipe = reference.stats, reference.recipe
    # Check that this is the data the models were trained on: recompute the statistics and the
    # fingerprint, and compare both with the saved ones.
    train = read_cases(data, "train")
    if not same_stats(training_stats(train), stats):
        raise ValueError(f"Seed {seeds[0]} normalization does not match the supplied training split")
    validation = read_cases(data, "val")
    if not matches_data_fingerprint(recipe["data_sha256"], data, train, validation):
        raise ValueError("Checkpoint data fingerprint does not match the training and validation data")
    val_cases = {key: torch.from_numpy(value) for key, value in validation.items()}
    val_predictions = _validation_predictions(pairs, stats, val_cases)

    # Load the cases we want to score. Before using the test cases, make sure that none of them
    # also appears in training or validation.
    if split == "val":
        cases = val_cases
    else:
        cases = read_split(data, split)
        validate_distinct_inputs(train=train, val=validation, test=cases)
    if not torch.equal(cases["station_grid"], stats["station_grid"]):
        raise ValueError(f"{split} and checkpoint have different chord grids")
    names = read_manifest(data / "manifest.json", prepared=True)[f"full_{split}"]
    split_hash = split_fingerprint(names, cases)
    if split == "test":
        check_test_split(folder / "test.csv", split_hash)
    scales = target_scales(stats)

    # Score every model and collect its results.
    targets = {key: value.numpy() for key, value in cases.items()}
    rows: list[Row] = []
    differences: dict[str, list[np.ndarray]] = {key: [] for key in PAIRED_METRICS}
    for seed in seeds:
        # Keep the per-case errors of both models of this seed, so we can subtract them below.
        paired: dict[str, ErrorArrays] = {}
        for name, fit in pairs[seed].items():
            output = val_predictions[seed, name] if split == "val" else predict_cases(fit.model, stats, cases)
            predicted = {k: v.numpy() for k, v in output.items()}
            metrics, paired[name] = error_metrics(predicted, targets)
            metrics.update(field_metrics(predicted, targets))
            if split == "val":
                metrics.update(_distant_response(fit.model, stats, cases, output))
            # One row of the results table: who, how it was trained, fingerprints, and scores.
            rows.append(
                {
                    "split": split,
                    "seed": seed,
                    "variant": name,
                    "grid": "chebyshev",
                    "geometry_stats": "symmetric",
                    "best_epoch": fit.best_epoch,
                    "completed_epochs": fit.completed_epochs,
                    "best_val_loss": fit.val_loss,
                    "loss": recipe["loss"],
                    **{f"{key}_scale": scale for key, scale in scales.items()},
                    "weights_sha256": _weights_fingerprint(fit.model),
                    "training_source_sha256": recipe["source_sha256"],
                    "training_data_sha256": recipe["data_sha256"],
                    "evaluation_source_sha256": evaluation_hash,
                    "split_sha256": split_hash,
                    **metrics,
                }
            )
        # Subtract case by case: self-attention error minus CNN error.
        for key in PAIRED_METRICS:
            differences[key].append(paired["self_attention"][key] - paired["cnn"][key])

    # Turn each list of per-seed rows into one [seeds, cases] array.
    return rows, {key: np.stack(values) for key, values in differences.items()}
