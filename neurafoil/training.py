"""Training objective, optimization loop and paired runs.

How training works, in short. Show the model a batch of airfoils, measure how wrong it is (the
loss), compute how each weight should change to be less wrong (the gradients), and move every
weight a little in that direction. Do this for all batches, which is one epoch, and repeat for
many epochs.

After every epoch, also measure the loss on the validation cases. The model never learns from
those. We keep the weights from the epoch with the lowest validation loss.

Files written for each model, for example with seed 42:

- cnn_42.pt: the best weights so far. This is the file used for predictions.
- cnn_42.resume.pt: everything needed to continue after an interruption.
- cnn_42.csv: the loss of every epoch, for plotting or checking.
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
    """Reject unavailable accelerators before creating any experiment files.

    "cuda" is an NVIDIA GPU, "mps" is the GPU in an Apple computer, and "cpu" always works.

    Args:
        device: The name to check.

    Raises:
        ValueError: If the name is unknown or this computer has no such device.
    """
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unknown device {device!r}. Choose cpu, cuda or mps.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment. Use --device cpu.")


def _save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Keep the previous checkpoint intact if a long run stops during a write.

    Write to a temporary file first and then rename it. The rename happens in one step, so the
    real file is always either the complete old one or the complete new one, never half of it.

    Args:
        state: The content to save.
        path: Where to save it, ending in .pt.
    """
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _save_history(history: History, output: Path) -> None:
    """Publish a complete history even when another process monitors the file.

    This uses the same "write, then rename" trick as _save_checkpoint.

    Args:
        history: One entry per epoch.
        output: The path of the model file. The history gets the same name, ending in .csv.
    """
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "learning_rate", "train_loss", "val_loss"])
        writer.writerows(history)
    temporary.replace(output.with_suffix(".csv"))


def objective(outputs: Predictions, targets: Sequence[Tensor]) -> Tensor:
    """Compute the loss: weighted MAE on targets scaled by fixed training reference errors.

    The loss is one number that says how wrong the model is. Training tries to make it as small as
    possible.

    Each surface head averages over cases, both surfaces and all stations. The coefficient head
    averages over cases and the two CFD coefficients. This gives Cp, Cf, Cl and Cd weights of 0.4,
    0.4, 0.1 and 0.1.

    The quantities have very different sizes. For example, Cf is much smaller than Cp. They were
    already divided by a typical error (see normalization.py), so they can be added up fairly
    here.

    Args:
        outputs: The predicted Cp, Cf and coefficients.
        targets: The true values in the same order and with the same scaling.

    Returns:
        A tensor with a single number.
    """
    cp, cf, coeffs = outputs
    true_cp, true_cf, true_coeffs = targets
    # l1_loss is the mean of |prediction - truth|.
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
    """Go through all cases once, either to learn or only to measure.

    With an optimizer, the model learns from each batch. Without one, no gradients are tracked and
    the model does not change, which is what we want for validation.

    Args:
        model: The model to train or measure.
        loader: Hands out the cases in batches.
        device: Where to compute: cpu, cuda or mps.
        optimizer: Updates the weights. Leave it out for validation.

    Returns:
        The loss, averaged over all airfoils.

    Raises:
        ValueError: If there are no cases.
    """
    training = optimizer is not None
    # train(True) turns dropout on and lets BatchNorm learn. train(False) freezes both.
    model.train(training)
    total = 0.0
    count = 0
    # Gradients cost time and memory, so only track them when we need them to learn.
    with torch.set_grad_enabled(training):
        for batch in loader:
            # A batch has five parts. The first two are inputs. "*targets" collects the other
            # three (Cp, Cf and the coefficients) in a list.
            geometry, flow, *targets = [value.to(device) for value in batch]
            # PyTorch adds new gradients to the old ones, so clear the old ones first.
            if optimizer is not None:
                optimizer.zero_grad()
            # Predict, then measure how wrong the prediction is.
            loss = objective(model(geometry, flow), targets)
            if optimizer is not None:
                # backward() computes how each weight affects the loss. Clipping limits the total
                # size of the gradients, so one strange batch cannot push the weights too far.
                # step() then updates the weights.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # The last batch can be smaller than the others. Multiply by the batch size now and
            # divide by the total at the end, so that each airfoil counts equally.
            total += loss.item() * len(geometry)
            count += len(geometry)
    if not count:
        raise ValueError("An epoch requires at least one sample")
    return total / count


def _load_recovery(
    output: Path, seed: int, attention: bool, recipe: Recipe, stats: Stats
) -> tuple[dict[str, Any] | None, bool]:
    """Load and check the snapshot of an interrupted training.

    This runs when you use --resume. Before trusting the files, it checks that they belong to this
    exact job and agree with each other. Continuing from the wrong file would quietly spoil the
    experiment, so any doubt stops the run with an error.

    Args:
        output: The path of the model file. The snapshot has the same name, ending in .resume.pt.
        seed: The seed we want to continue.
        attention: The variant we want to continue.
        recipe: The current settings. The saved ones must be equal.
        stats: The current averages and scales. The saved ones must be equal.

    Returns:
        The snapshot, and whether this model is already fully trained. The snapshot is None if
        nothing was saved yet, so training starts from the beginning.

    Raises:
        FileNotFoundError: If there are results but no snapshot.
        ValueError: If a file is damaged, belongs to another job or disagrees with the others.
    """
    progress = output.with_suffix(".resume.pt")
    # No snapshot. That is fine for a new job, but not if other results exist, because then a file
    # has been lost.
    if not progress.exists():
        if output.exists() or output.with_suffix(".csv").exists():
            raise FileNotFoundError(f"Cannot resume {output} because {progress} is missing")
        return None, False

    # Does this saved record belong to the variant and seed we want to train?
    def matches_job(record: dict[str, Any]) -> bool:
        if not isinstance(record, dict):
            return False
        config = record.get("model_kwargs")
        return (
            # type(...) is int is stricter than isinstance: Python counts True as an integer too.
            type(record.get("seed")) is int
            and record["seed"] == seed
            and isinstance(config, dict)
            and set(config) == {"attention"}
            and config["attention"] is attention
        )

    check_archive(progress)
    # weights_only=True refuses to run code hidden in the file. Loading an untrusted file without
    # it is unsafe.
    state: dict[str, Any] = torch.load(progress, map_location="cpu", weights_only=True)
    if not matches_job(state):
        raise ValueError(f"{progress} does not match the requested encoder or seed")
    # The recipe has all settings plus fingerprints of the data and the code. If any of them
    # changed, the second half of the training would not match the first half.
    if state.get("recipe") != recipe:
        raise ValueError(f"{progress} has a different training recipe, data or source code")
    history = state["history"]
    epochs = recipe["epochs"]
    # The epochs in the history must be 1, 2, 3, ... without gaps, and not more than planned.
    if (
        not history
        or len(history) > epochs
        or [row[0] for row in history] != list(range(1, len(history) + 1))
    ):
        raise ValueError(f"Invalid training history in {progress}")

    # Check a "best weights" record and return how many epochs had been completed.
    def check_best(record: dict[str, Any], path: Path) -> int:
        if not matches_job(record) or record.get("recipe") != recipe or record.get("stats") != stats:
            raise ValueError(f"Best checkpoint in {path} does not match this training run")
        epoch, done = record.get("epoch"), record.get("completed_epochs")
        if type(epoch) is not int or type(done) is not int or not 1 <= epoch <= done <= epochs:
            raise ValueError(f"Invalid training progress in {path}")
        if not isinstance(record.get("model"), dict) or not record["model"]:
            raise ValueError(f"Missing best weights in {path}")
        return done

    # Find the epoch with the lowest validation loss (row[3]) in the history. The saved best
    # weights must come from that same epoch.
    best = state["best_checkpoint"]
    best_epoch, _, _, loss = min(history, key=lambda row: row[3])
    if check_best(best, progress) != len(history) or (best["epoch"], best["val_loss"]) != (best_epoch, loss):
        raise ValueError(f"Best checkpoint disagrees with the history in {progress}")
    # The best weights are also stored in their own file. Check that one as well.
    if output.exists():
        check_archive(output)
        published = torch.load(output, map_location="cpu", weights_only=True)
        # The file says that training is finished. Then the snapshot must be finished too, and
        # both must hold exactly the same weights.
        #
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
    """Save everything needed to continue training later, as if it had never stopped.

    Args:
        path: Where to save the snapshot.
        metadata: The variant, seed and settings of this job.
        model: The model as it is now, not the best one.
        optimizer: Holds the recent gradients it needs for the next step.
        scheduler: Knows the current learning rate.
        history: The losses of all epochs so far.
        best_checkpoint: The best weights so far.
        device: Where the model runs: cpu, cuda or mps.
    """
    _save_checkpoint(
        {
            **metadata,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_checkpoint": best_checkpoint,
            # Shuffling and reflection consume CPU randomness. Dropout runs on the model device.
            # getattr(torch, "mps") is the same as torch.mps, so this line covers both GPU types.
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
    """Put the model, optimizer, schedule and random generators back as they were.

    This is the opposite of _save_snapshot. On the same CPU setup, the result then matches a run
    without interruption.

    Args:
        state: The content of the snapshot file.
        model: The model to fill with the saved weights.
        optimizer: The optimizer to restore.
        scheduler: The scheduler to restore.
        device: Where the model runs: cpu, cuda or mps.
    """
    # The first load only proves that the best weights fit this model. The second one loads the
    # weights of the latest epoch, from which training continues.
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
    """Train one model from start to end, for one variant and one seed.

    Reset the RNG per variant. Long studies can continue from their latest snapshot.

    RNG means random number generator. Starting it from the same seed gives both variants the same
    batches, the same mirrored airfoils and the same starting weights. Any difference in the
    result then comes from the attention block and not from luck.

    Args:
        train: The cases to learn from.
        val: The cases used to find the best epoch.
        stats: The averages and scales, saved together with the weights.
        attention: True for self-attention, False for the plain CNN.
        seed: The starting number for the random generator.
        recipe: All training settings.
        output: Where to save the best weights.
        save_every: Write a full snapshot every this many epochs. None saves only the best
            weights.
        resume: Continue from the last snapshot, if there is one.

    Raises:
        RuntimeError: If the loss becomes infinite or NaN.
    """
    epochs, batch, device = recipe["epochs"], recipe["batch"], recipe["device"]
    torch.manual_seed(seed)
    # A DataLoader hands out the cases in batches. Shuffle the training cases so that the batches
    # differ in each epoch. Validation needs no shuffling.
    train_loader = DataLoader(train, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch)
    # A description of this job, stored in every file so we can recognize it later.
    metadata = {"model_kwargs": {"attention": attention}, "seed": seed, "recipe": recipe}
    model = AirfoilCpNet(attention=attention).to(device)
    # AdamW decides how far to move each weight. Weight decay pulls weights gently towards zero,
    # which helps against overfitting.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"]
    )
    # The learning rate is the step size. It starts high and drops smoothly to a tiny value along
    # a cosine curve: big steps first, fine adjustments at the end.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=recipe["minimum_learning_rate"]
    )
    # Start at infinity, so the first epoch always counts as an improvement.
    best = math.inf
    best_checkpoint: dict[str, Any] = {}
    history: History = []
    progress = output.with_suffix(".resume.pt")
    state, published = _load_recovery(output, seed, attention, recipe, stats) if resume else (None, False)
    # Continue an earlier run from its snapshot.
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

    # The main loop. After a resume, it starts at the first epoch that is still missing. If all
    # epochs are done, the loop does not run at all.
    for step in range(len(history) + 1, epochs + 1):
        lr = float(scheduler.get_last_lr()[0])
        # With an optimizer: learn. Without: only measure.
        train_loss = epoch(model, train_loader, device, optimizer)
        val_loss = epoch(model, val_loader, device)
        # Lower the learning rate for the next epoch.
        scheduler.step()
        # If the loss becomes infinite or "not a number", the training has broken down and more
        # epochs cannot repair it.
        if not math.isfinite(train_loss + val_loss):
            raise RuntimeError(f"Non-finite loss at epoch {step}")
        # Did this epoch beat all earlier ones on the validation cases?
        improved = val_loss < best
        if improved:
            best = val_loss
            best_checkpoint = {
                **metadata,
                # Copy the weights, because the model keeps changing after this epoch. Without the
                # copy, our "best" weights would change along with it.
                #
                # CPU tensors must not alias live weights or BatchNorm buffers.
                "model": {key: value.to("cpu", copy=True) for key, value in model.state_dict().items()},
                "stats": stats,
                "epoch": step,
                "val_loss": best,
            }
        # A best epoch may be much earlier than the end of training. Persist the
        # actual budget separately so a partial fit cannot enter a comparison.
        best_checkpoint["completed_epochs"] = step
        # Keep the history and write the recovery snapshot at the chosen epochs.
        if save_every:
            history.append((step, lr, train_loss, val_loss))
            # Publish recovery state before any standalone weights can exist.
            if step == 1 or step % save_every == 0 or step == epochs:
                _save_snapshot(
                    progress, metadata, model, optimizer, scheduler, history, best_checkpoint, device
                )
                _save_history(history, output)
        # Write the best weights when they improved. Also write them after the last epoch, so that
        # the file records that training is complete.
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
    """Fit the requested models using the same training split and normalization.

    This is the entry point used by train.py and study.py. It checks all settings first, loads the
    data once, and then calls fit() for every seed and variant.

    Args:
        data: The folder with the prepared cases.
        output: The folder for the trained models.
        seeds: Train every variant once per seed.
        variants: True (with attention), False (plain CNN) or both.
        epochs: How often to go through all training cases.
        batch: How many airfoils to process before each update of the weights.
        device: Where to compute: cpu, cuda or mps.
        learning_rate: The size of the first steps. It gets smaller during training.
        save_every: Write a recovery snapshot every this many epochs, or never if None.
        resume: Continue an interrupted run. This needs save_every.
        expected_recipe: The settings the study announced before training. Stop if they differ.

    Raises:
        FileExistsError: If the output folder already has results for one of these models.
        ValueError: If a setting is invalid, or the data or code changed since the first check.
    """
    validate_seeds(seeds)
    if not variants or min(batch, epochs) < 1:
        raise ValueError("Provide variants and positive batch size and epochs")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or (save_every is not None and save_every < 1):
        raise ValueError("Use a positive learning rate and checkpoint interval")
    if len(set(variants)) != len(variants):
        raise ValueError("Each variant must be unique")
    validate_device(device)
    # List every model to train. For seeds 42 and 43 with both variants, that is four jobs.
    jobs = [
        (seed, attention, checkpoint_path(output, attention=attention, seed=seed))
        for seed in seeds
        for attention in variants
    ]
    if resume and not save_every:
        raise ValueError("Resuming requires periodic snapshots")
    # Never overwrite earlier results. Look for all possible files before starting.
    if not resume:
        for _, _, path in jobs:
            if any(path.with_suffix(suffix).exists() for suffix in (".pt", ".resume.pt", ".csv")):
                raise FileExistsError(f"Training output for {path} already exists. Choose a new directory.")
    # Only training and validation data are loaded. The test cases stay closed until the end.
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
    # Averages and scales come from the training cases only. Using validation or test cases would
    # leak information about them into the model.
    stats = training_stats(training)
    if resume:
        # Check the whole cohort before writing. Reload each snapshot at fit time
        # so memory use stays independent of the number of seeds.
        for seed, attention, path in jobs:
            _load_recovery(path, seed, attention, recipe, stats)
    cpu_stats = tensors(stats)
    # Only the training cases are mirrored at random. Validation always uses the real airfoils.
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
