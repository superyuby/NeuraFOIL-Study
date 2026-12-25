"""Paired training with checkpoint selection by minimum validation loss.

Each fit publishes its best weights (.pt). Periodic snapshots additionally record
optimizer and random states (.resume.pt) and the loss history (.csv).
"""

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from .data.dataset import Cases, Sample, read_split, tensors
from .data.io import check_archive
from .data.normalization import Stats, training_stats
from .model import AirfoilCpNet, Predictions
from .paths import checkpoint_path
from .provenance import LOSS_WEIGHTS, Recipe, data_fingerprint, training_recipe, validate_seeds

# One entry per epoch: epoch number, learning rate, training loss, validation loss.
History = list[tuple[int, float, float, float]]


def validate_device(device: str) -> None:
    """Reject unavailable devices before creating experiment files."""
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unknown device {device!r}. Choose cpu, cuda or mps.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment. Use --device cpu.")


def _save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Atomically replace a checkpoint so an interruption preserves the previous one."""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _save_history(history: History, output: Path) -> None:
    """Publish the complete CSV history alongside the checkpoint using atomic replacement."""
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "learning_rate", "train_loss", "val_loss"])
        writer.writerows(history)
    temporary.replace(output.with_suffix(".csv"))


def objective(outputs: Predictions, targets: Sequence[Tensor]) -> Tensor:
    """Compute weighted MAE on outputs and targets scaled by training reference errors.

    Cp and Cf each receive weight 0.4 across both surfaces and all stations. The
    coefficient head averages lift and drag, giving each an effective weight of 0.1.
    """
    cp, cf, coeffs = outputs
    true_cp, true_cf, true_coeffs = targets
    loss: Tensor = (
        LOSS_WEIGHTS["cp"] * F.l1_loss(cp, true_cp)
        + LOSS_WEIGHTS["cf"] * F.l1_loss(cf, true_cf)
        + LOSS_WEIGHTS["coeffs"] * F.l1_loss(coeffs, true_coeffs)
    )
    return loss


def epoch(
    model: AirfoilCpNet,
    loader: DataLoader[Sample],
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Return mean loss per airfoil, updating weights only when an optimizer is supplied."""
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            geometry, flow, *targets = [value.to(device) for value in batch]
            if optimizer is not None:
                optimizer.zero_grad()
            loss = objective(model(geometry, flow), targets)
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # Weight by batch size because the last batch can be smaller.
            total += loss.item() * len(geometry)
            count += len(geometry)
    if not count:
        raise ValueError("An epoch requires at least one sample")
    return total / count


def _load_recovery(
    output: Path, seed: int, attention: bool, recipe: Recipe, stats: Stats
) -> tuple[dict[str, Any] | None, bool]:
    """Validate a recovery snapshot against the requested job and its best checkpoint.

    Return the snapshot and whether the completed weights have already been published.
    A missing snapshot is valid only when there are no existing results for the job.
    """
    progress = output.with_suffix(".resume.pt")
    if not progress.exists():
        if output.exists() or output.with_suffix(".csv").exists():
            raise FileNotFoundError(f"Cannot resume {output} because {progress} is missing")
        return None, False

    def matches_job(record: dict[str, Any]) -> bool:
        if not isinstance(record, dict):
            return False
        config = record.get("model_kwargs")
        return (
            # Reject booleans as seeds.
            type(record.get("seed")) is int
            and record["seed"] == seed
            and isinstance(config, dict)
            and set(config) == {"attention"}
            and config["attention"] is attention
        )

    check_archive(progress)
    state: dict[str, Any] = torch.load(progress, map_location="cpu", weights_only=True)
    if not matches_job(state):
        raise ValueError(f"{progress} does not match the requested encoder or seed")
    if state.get("recipe") != recipe:
        raise ValueError(f"{progress} has a different training recipe, data or source code")
    history = state["history"]
    epochs = recipe["epochs"]
    if (
        not history
        or len(history) > epochs
        or [row[0] for row in history] != list(range(1, len(history) + 1))
    ):
        raise ValueError(f"Invalid training history in {progress}")

    def check_best(record: dict[str, Any], path: Path) -> int:
        if not matches_job(record) or record.get("recipe") != recipe or record.get("stats") != stats:
            raise ValueError(f"Best checkpoint in {path} does not match this training run")
        epoch, done = record.get("epoch"), record.get("completed_epochs")
        if type(epoch) is not int or type(done) is not int or not 1 <= epoch <= done <= epochs:
            raise ValueError(f"Invalid training progress in {path}")
        if not isinstance(record.get("model"), dict) or not record["model"]:
            raise ValueError(f"Missing best weights in {path}")
        return done

    # Match the first minimum, as fit() only replaces a checkpoint on strict improvement.
    best = state["best_checkpoint"]
    best_epoch, _, _, loss = min(history, key=lambda row: row[3])
    if check_best(best, progress) != len(history) or (best["epoch"], best["val_loss"]) != (best_epoch, loss):
        raise ValueError(f"Best checkpoint disagrees with the history in {progress}")
    if output.exists():
        check_archive(output)
        published = torch.load(output, map_location="cpu", weights_only=True)
        # A partial improvement can legitimately lead the latest snapshot.
        # Final weights, however, are always published after the final snapshot.
        if check_best(published, output) == epochs:
            if len(history) < epochs:
                raise ValueError(f"Stale snapshot {progress} would overwrite completed weights in {output}")
            weights = published["model"]
            if (
                (published["epoch"], published["val_loss"]) != (best_epoch, loss)
                or weights.keys() != best["model"].keys()
                or any(not torch.equal(value, best["model"][key]) for key, value in weights.items())
            ):
                raise ValueError(f"Completed weights in {output} disagree with {progress}")
            return state, True
    return state, False


def _save_snapshot(
    path: Path,
    metadata: dict[str, Any],
    model: AirfoilCpNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    history: History,
    best_checkpoint: dict[str, Any],
    device: str,
) -> None:
    """Save both current and best weights with the state needed to replay later epochs."""
    _save_checkpoint(
        {
            **metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_checkpoint": best_checkpoint,
            # Shuffling and reflection consume CPU randomness. Dropout runs on the model device.
            "cpu_rng": torch.get_rng_state(),
            "device_rng": None if device == "cpu" else getattr(torch, device).get_rng_state(),
        },
        path,
    )


def _restore_snapshot(
    state: dict[str, Any],
    model: AirfoilCpNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str,
) -> None:
    """Restore optimization and random states for the next epoch."""
    # Validate the best checkpoint first, then resume from the latest weights.
    model.load_state_dict(state["best_checkpoint"]["model"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    if device != "cpu":
        getattr(torch, device).set_rng_state(state["device_rng"])


def fit(
    train: Cases,
    val: Cases,
    stats: Stats,
    *,
    attention: bool,
    seed: int,
    recipe: Recipe,
    output: Path,
    save_every: int | None = None,
    resume: bool = False,
) -> None:
    """Fit one model and retain the weights with the lowest validation loss.

    Resetting the seed for each variant pairs shared initialization, shuffling,
    reflection and dropout. With save_every set, save recovery state after the first
    epoch, at each interval and after the final epoch. Resume from the last snapshot
    when requested.
    """
    epochs, batch, device = recipe["epochs"], recipe["batch"], recipe["device"]
    torch.manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch)
    metadata = {"model_kwargs": {"attention": attention}, "seed": seed, "recipe": recipe}
    model = AirfoilCpNet(attention=attention).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=recipe["minimum_learning_rate"]
    )
    best = math.inf
    best_checkpoint: dict[str, Any] = {}
    history: History = []
    progress = output.with_suffix(".resume.pt")
    state, published = _load_recovery(output, seed, attention, recipe, stats) if resume else (None, False)
    if state is not None:
        history = state["history"]
        best_checkpoint = state["best_checkpoint"]
        best = best_checkpoint["val_loss"]
        _restore_snapshot(state, model, optimizer, scheduler, device)
        # A newer best file may belong to epochs after this snapshot. Restore
        # the exact pair of weights and history before replaying those epochs.
        if not published:
            _save_checkpoint(best_checkpoint, output)
        if not published or not output.with_suffix(".csv").exists():
            _save_history(history, output)
        print(f"{output.name} restored at {len(history)}/{epochs}", flush=True)

    for step in range(len(history) + 1, epochs + 1):
        lr = float(scheduler.get_last_lr()[0])
        train_loss = epoch(model, train_loader, device, optimizer)
        val_loss = epoch(model, val_loader, device)
        scheduler.step()
        if not math.isfinite(train_loss + val_loss):
            raise RuntimeError(f"Non-finite loss at epoch {step}")
        improved = val_loss < best
        if improved:
            best = val_loss
            best_checkpoint = {
                **metadata,
                # CPU tensors must not alias live weights or BatchNorm buffers.
                "model": {key: value.to("cpu", copy=True) for key, value in model.state_dict().items()},
                "stats": stats,
                "epoch": step,
                "val_loss": best,
            }
        # Track the completed budget separately so a partial fit cannot enter a comparison.
        best_checkpoint["completed_epochs"] = step
        if save_every:
            history.append((step, lr, train_loss, val_loss))
            # Publish recovery state before any standalone weights can exist.
            if step == 1 or step % save_every == 0 or step == epochs:
                _save_snapshot(
                    progress, metadata, model, optimizer, scheduler, history, best_checkpoint, device
                )
                _save_history(history, output)
        # Republish at completion even if the best epoch came earlier.
        if improved or step == epochs:
            _save_checkpoint(best_checkpoint, output)
        if step == 1 or step % 10 == 0 or step == epochs:
            print(
                f"{output.name} {step}/{epochs} train={train_loss:.5f} val={val_loss:.5f} best={best:.5f}",
                flush=True,
            )


def train(
    *,
    data: Path,
    output: Path,
    seeds: list[int],
    variants: tuple[bool, ...],
    epochs: int,
    batch: int,
    device: str,
    learning_rate: float = 8e-4,
    save_every: int | None = None,
    resume: bool = False,
    expected_recipe: Recipe | None = None,
) -> None:
    """Fit each requested seed and variant using shared training statistics.

    When expected_recipe is supplied, the data and code must match the preflight checks.
    Resuming requires periodic snapshots enabled by save_every.
    """
    validate_seeds(seeds)
    if not variants or min(batch, epochs) < 1:
        raise ValueError("Provide variants and positive batch size and epochs")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or (save_every is not None and save_every < 1):
        raise ValueError("Use a positive learning rate and checkpoint interval")
    if len(set(variants)) != len(variants):
        raise ValueError("Each variant must be unique")
    validate_device(device)
    jobs = [
        (seed, attention, checkpoint_path(output, attention=attention, seed=seed))
        for seed in seeds
        for attention in variants
    ]
    if resume and not save_every:
        raise ValueError("Resuming requires periodic snapshots")
    if not resume:
        for _, _, path in jobs:
            if any(path.with_suffix(suffix).exists() for suffix in (".pt", ".resume.pt", ".csv")):
                raise FileExistsError(f"Training output for {path} already exists. Choose a new directory.")
    training = read_split(data, "train")
    validation = read_split(data, "val")
    recipe = training_recipe(
        data_sha256=data_fingerprint(data, training, validation),
        epochs=epochs,
        batch=batch,
        device=device,
        learning_rate=learning_rate,
    )
    if expected_recipe is not None and recipe != expected_recipe:
        raise ValueError("Data, code or training settings changed after preflight")
    # Fit normalization on training cases only to prevent leakage.
    stats = training_stats(training)
    if resume:
        # Check the whole cohort before writing. Reload each snapshot at fit time
        # so memory use stays independent of the number of seeds.
        for seed, attention, path in jobs:
            _load_recovery(path, seed, attention, recipe, stats)
    cpu_stats = tensors(stats)
    # Validation must remain unaugmented for checkpoint selection.
    train_set = Cases(training, cpu_stats, reflect=True)
    val_set = Cases(validation, cpu_stats)
    output.mkdir(exist_ok=True, parents=True)
    for seed, attention, path in jobs:
        fit(
            train_set,
            val_set,
            stats,
            attention=attention,
            seed=seed,
            recipe=recipe,
            output=path,
            save_every=save_every,
            resume=resume,
        )
