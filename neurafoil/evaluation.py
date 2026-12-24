"""Evaluate paired checkpoints on a shared validation or test split.

This file loads the trained models, lets them predict all cases of one split, and compares the
results with the simulation. The CNN and the self-attention model of the same seed always form a
pair.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data.dataset import TensorMap, read_split
from .data.io import read_cases, read_manifest
from .data.normalization import same_stats, target_scales, training_stats
from .diagnostics import distant_response
from .inference import Checkpoint, load_checkpoints, predict_cases
from .metrics import PAIRED_METRICS, ErrorArrays, Row, error_metrics
from .model import AirfoilCpNet, Predictions
from .provenance import (
    data_fingerprint,
    source_fingerprint,
    split_fingerprint,
    validate_distinct_inputs,
    validate_seeds,
)
from .training import objective


def errors(model: AirfoilCpNet, stats: TensorMap, cases: TensorMap) -> tuple[dict[str, float], ErrorArrays]:
    """Predict all cases and compare them with the simulation, keeping the order of the cases.

    The order matters because we later subtract the errors of two models case by case.

    Args:
        model: A trained model in eval mode.
        stats: The averages and scales the model was trained with.
        cases: The cases to score.

    Returns:
        The result of error_metrics: scores for the split, and errors per airfoil.
    """
    predictions = {key: value.numpy() for key, value in predict_cases(model, stats, cases).items()}
    return error_metrics(predictions, {k: v.numpy() for k, v in cases.items()})


def _weights_fingerprint(model: AirfoilCpNet) -> str:
    """Identify the CPU parameters and buffers independently of checkpoint serialization.

    This is a fingerprint of the weights themselves, stored in the results table. It shows exactly
    which model produced a score.

    Args:
        model: A model on the CPU.

    Returns:
        The fingerprint as 64 hexadecimal characters.
    """
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}".encode() + b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _validated_pairs(folder: Path, seeds: list[int], split: str) -> dict[int, dict[str, Checkpoint]]:
    """Check all requested fits before opening held-out data, including the full study cohort.

    A study may only look at the test cases when all its models are finished. Otherwise someone
    could look at early test results and then decide to change the experiment.

    Args:
        folder: The folder with the trained models.
        seeds: The seeds we want to score.
        split: "val" or "test".

    Returns:
        The pairs as {seed: {"cnn": ..., "self_attention": ...}}.

    Raises:
        ValueError: If models do not match each other or the study plan.
    """
    required = seeds
    # run.json is the plan written by study.py. If it exists, every seed in the plan must be
    # finished, even if we only ask for some of them.
    plan = folder / "run.json"
    settings = None
    if split == "test" and (plan.exists() or plan.is_symlink()):
        settings = json.loads(plan.read_bytes())
        if not isinstance(settings, dict) or not isinstance(settings.get("seeds"), list):
            raise ValueError("Invalid study plan. Expected a list of seeds in run.json")
        required = settings["seeds"]
        try:
            validate_seeds(required)
        except ValueError as exc:
            raise ValueError(f"Invalid study plan. {exc}") from exc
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


def _check_saved_loss(pairs: dict[int, dict[str, Checkpoint]], stats: TensorMap, cases: TensorMap) -> None:
    """Stop if the current code no longer gives the validation loss saved during training.

    A small edit, for example another activation function, can still load the old weights and then
    give wrong predictions. Editing a comment changes nothing here and is fine.

    Args:
        pairs: The trained models by seed.
        stats: The averages and scales they share.
        cases: The validation cases.

    Raises:
        ValueError: If a model gives another loss than it did in training.
    """

    def scaled(values: TensorMap) -> Predictions:
        return (
            values["cp"] / stats["cp_scale"],
            values["cf"] / stats["cf_scale"],
            values["coeffs"] / stats["coeff_scale"],
        )

    for seed, pair in pairs.items():
        for name, fit in pair.items():
            loss = objective(scaled(predict_cases(fit.model, stats, cases)), scaled(cases)).item()
            # NVIDIA GPUs calculate convolutions with fewer digits, which can change the loss by
            # about 1%.
            if not math.isclose(loss, fit.val_loss, rel_tol=0.05):
                raise ValueError(
                    f"Seed {seed} {name} had a validation loss of {fit.val_loss:.5f} in training and has "
                    f"{loss:.5f} now. Restore the code that trained it."
                )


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
    if recipe["data_sha256"] != data_fingerprint(data, train, validation):
        raise ValueError("Checkpoint data fingerprint does not match the training and validation data")
    val_cases = {key: torch.from_numpy(value) for key, value in validation.items()}
    _check_saved_loss(pairs, stats, val_cases)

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
    scales = target_scales(stats)

    # Score every model and collect its results.
    rows: list[Row] = []
    differences: dict[str, list[np.ndarray]] = {key: [] for key in PAIRED_METRICS}
    for seed in seeds:
        # Keep the per-case errors of both models of this seed, so we can subtract them below.
        paired: dict[str, ErrorArrays] = {}
        for name, fit in pairs[seed].items():
            metrics, paired[name] = errors(fit.model, stats, cases)
            # The nose bump test (see diagnostics.py) is only done on validation cases.
            if split == "val":
                metrics.update(distant_response(fit.model, stats, cases))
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
