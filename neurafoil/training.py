"""Training objective, optimization loop and paired runs."""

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
from .data.normalization import Stats, training_stats
from .model import AirfoilCpNet, Predictions
from .paths import checkpoint_path
from .provenance import LOSS_WEIGHTS, Recipe, data_fingerprint, training_recipe, validate_seeds

History = list[tuple[int, float, float, float]]


def validate_device(device: str) -> None:
    """Reject unavailable accelerators before creating any experiment files."""
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unknown device {device!r}. Choose cpu, cuda or mps.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment. Use --device cpu.")


def _save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Keep the previous checkpoint intact if a long run stops during a write."""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _save_history(history: History, output: Path) -> None:
    """Publish a complete history even when another process monitors the file."""
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "learning_rate", "train_loss", "val_loss"])
        writer.writerows(history)
    temporary.replace(output.with_suffix(".csv"))


def objective(outputs: Predictions, targets: Sequence[Tensor]) -> Tensor:
    """Return weighted MAE on targets scaled by fixed training reference errors.

    Each surface head averages over cases, both surfaces and all stations.
    The coefficient head averages over cases and the two CFD coefficients.
    This gives Cp, Cf, Cl and Cd weights of 0.4, 0.4, 0.1 and 0.1.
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
    """Return sample-averaged loss. Only an optimizer enables training and gradient tracking."""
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
            total += loss.item() * len(geometry)
            count += len(geometry)
    if not count:
        raise ValueError("An epoch requires at least one sample")
    return total / count


def _load_recovery(
    output: Path, seed: int, attention: bool, recipe: Recipe, stats: Stats
) -> tuple[dict[str, Any] | None, bool]:
    """Return the snapshot and whether matching final weights are already published."""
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
            type(record.get("seed")) is int
            and record["seed"] == seed
            and isinstance(config, dict)
            and set(config) == {"attention"}
            and config["attention"] is attention
        )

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

    best = state["best_checkpoint"]
    best_epoch, _, _, loss = min(history, key=lambda row: row[3])
    if check_best(best, progress) != len(history) or (best["epoch"], best["val_loss"]) != (best_epoch, loss):
        raise ValueError(f"Best checkpoint disagrees with the history in {progress}")
    if output.exists():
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
    """Reset the RNG per variant. Long studies can continue from their latest snapshot."""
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
        # Validate the best weights before publishing them, then restore the live model.
        model.load_state_dict(best_checkpoint["model"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        elif device == "cuda":
            torch.cuda.set_rng_state(state["device_rng"])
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
        # A best epoch may be much earlier than the end of training. Persist the
        # actual budget separately so a partial fit cannot enter a comparison.
        best_checkpoint["completed_epochs"] = step
        if save_every:
            history.append((step, lr, train_loss, val_loss))
            # Publish recovery state before any standalone weights can exist.
            if step == 1 or step % save_every == 0 or step == epochs:
                # Shuffling and reflection consume CPU randomness. Dropout runs on the model device.
                device_rng = None
                if device == "mps":
                    device_rng = torch.mps.get_rng_state()
                elif device == "cuda":
                    device_rng = torch.cuda.get_rng_state()
                _save_checkpoint(
                    {
                        **metadata,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                        "best_checkpoint": best_checkpoint,
                        "cpu_rng": torch.get_rng_state(),
                        "device_rng": device_rng,
                    },
                    progress,
                )
                _save_history(history, output)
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
    """Fit the requested models using the same training split and normalization."""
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
    stats = training_stats(training)
    if resume:
        # Check the whole cohort before writing. Reload each snapshot at fit time
        # so memory use stays independent of the number of seeds.
        for seed, attention, path in jobs:
            _load_recovery(path, seed, attention, recipe, stats)
    cpu_stats = tensors(stats)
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
