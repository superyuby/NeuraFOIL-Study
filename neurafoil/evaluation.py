"""Evaluate paired checkpoints on a shared validation or test split."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data.dataset import TensorMap, read_split
from .data.grid import grid_name
from .data.io import read_cases, read_manifest
from .data.normalization import same_stats, target_scales, training_stats
from .diagnostics import distant_response
from .inference import Checkpoint, load_checkpoints, predict
from .metrics import PAIRED_METRICS, ErrorArrays, Row, error_metrics
from .model import AirfoilCpNet
from .provenance import (
    data_fingerprint,
    source_fingerprint,
    split_fingerprint,
    validate_distinct_inputs,
    validate_seeds,
)


def errors(model: AirfoilCpNet, stats: TensorMap, cases: TensorMap) -> tuple[dict[str, float], ErrorArrays]:
    """Evaluate in small batches without changing the order of the held-out cases."""
    results = []
    for start in range(0, len(cases["airfoil_y"]), 32):
        batch = slice(start, start + 32)
        nose = cases["x_le"][batch]
        results.append(
            predict(model, stats, cases["airfoil_y"][batch], cases["flow_params"][batch], x_le=nose)
        )
    predictions = {
        key: torch.cat([batch[key] for batch in results]).numpy() for key in ("cp", "cf", "coeffs")
    }
    return error_metrics(predictions, {k: v.numpy() for k, v in cases.items()})


def _weights_fingerprint(model: AirfoilCpNet) -> str:
    """Identify the CPU parameters and buffers independently of checkpoint serialization."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}".encode() + b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _validated_pairs(folder: Path, seeds: list[int], split: str) -> dict[int, dict[str, Checkpoint]]:
    """Check all requested fits before opening held-out data, including the full study cohort."""
    required = seeds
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

    pairs = {seed: load_checkpoints(folder, seed=seed) for seed in required}
    reference = pairs[seeds[0]]["cnn"]
    for seed, pair in pairs.items():
        cnn = pair["cnn"]
        if not same_stats(cnn.stats, reference.stats):
            raise ValueError(f"Seed {seed} uses different normalization from seed {seeds[0]}")
        if cnn.recipe != reference.recipe:
            raise ValueError(f"Seed {seed} uses a different training recipe from seed {seeds[0]}")
    if settings is not None and any(settings.get(k) != v for k, v in reference.recipe.items()):
        raise ValueError("Checkpoint recipe does not match the study plan")
    if settings is not None and settings.get("target_scales") != target_scales(reference.stats):
        raise ValueError("Checkpoint target scales do not match the study plan")
    return pairs


def evaluate(data: Path, folder: Path, seeds: list[int], split: str) -> tuple[list[Row], ErrorArrays]:
    """Return model scores and self-attention minus CNN errors by seed and case.

    The validation split also supplies an input perturbation diagnostic. Test
    inputs are evaluated only in their original form.
    """
    validate_seeds(seeds)
    if split not in ("val", "test"):
        raise ValueError("Compare models on val or test")
    evaluation_hash = source_fingerprint()
    pairs = _validated_pairs(folder, seeds, split)
    reference = pairs[seeds[0]]["cnn"]
    stats, recipe = reference.stats, reference.recipe
    grid = grid_name(stats["cp_x"])
    train = read_cases(data, "train")
    if not same_stats(training_stats(train), stats):
        raise ValueError(f"Seed {seeds[0]} normalization does not match the supplied training split")
    validation = read_cases(data, "val")
    if recipe["data_sha256"] != data_fingerprint(data, train, validation):
        raise ValueError("Checkpoint data fingerprint does not match the training and validation data")

    if split == "val":
        cases = {key: torch.from_numpy(value) for key, value in validation.items()}
    else:
        cases = read_split(data, split)
        validate_distinct_inputs(train=train, val=validation, test=cases)
    if not torch.equal(cases["cp_x"], stats["cp_x"]):
        raise ValueError(f"{split} and checkpoint have different chord grids")
    names = read_manifest(data / "manifest.json", prepared=True)[f"full_{split}"]
    split_hash = split_fingerprint(names, cases)
    scales = target_scales(stats)

    rows: list[Row] = []
    differences: dict[str, list[np.ndarray]] = {key: [] for key in PAIRED_METRICS}
    for seed in seeds:
        paired: dict[str, ErrorArrays] = {}
        for name, fit in pairs[seed].items():
            metrics, paired[name] = errors(fit.model, stats, cases)
            if split == "val":
                metrics.update(distant_response(fit.model, stats, cases))
            rows.append(
                {
                    "split": split,
                    "seed": seed,
                    "variant": name,
                    "grid": grid,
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
        for key in PAIRED_METRICS:
            differences[key].append(paired["self_attention"][key] - paired["cnn"][key])

    return rows, {key: np.stack(values) for key, values in differences.items()}
