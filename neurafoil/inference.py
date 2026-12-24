"""Load matched checkpoints and predict in physical units.

"Inference" is using a trained model to make predictions. This file loads the saved weights,
checks that they are what we asked for, scales the inputs, runs the model and scales the answers
back to real values.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch
from numpy.typing import ArrayLike

from .data.dataset import TensorMap, features, tensors
from .data.grid import N_STATIONS
from .data.io import check_archive
from .data.normalization import same_stats, validate_stats
from .model import AirfoilCpNet
from .paths import DEFAULT_WEIGHTS, checkpoint_path, variant_name
from .provenance import LOSS_NAME, LOSS_WEIGHTS, Recipe


@dataclass(frozen=True)
class Checkpoint:
    """Best validation weights and the progress of the fit that selected them.

    Attributes:
        model: The model with its best weights, ready for predictions.
        stats: The averages and scales from training. Inputs and outputs need the same scaling
            again.
        recipe: The training settings, plus fingerprints of the data and the code.
        best_epoch: The epoch with the lowest validation loss.
        val_loss: The validation loss of that epoch.
        completed_epochs: How many epochs were trained in total. This can be more than best_epoch.
    """

    model: AirfoilCpNet
    stats: TensorMap
    recipe: Recipe
    best_epoch: int
    val_loss: float
    completed_epochs: int


def _load_checkpoint(folder: Path, *, attention: bool, seed: int) -> Checkpoint:
    """Verify checkpoint identity and input metadata before restoring the model.

    Most of this function is checking. A wrong file could still give predictions that look normal,
    so it is better to stop with a clear error.

    Args:
        folder: The folder with the trained models.
        attention: Which variant to load.
        seed: Which seed to load.

    Returns:
        The model and everything we know about its training.

    Raises:
        ValueError: If the content is incomplete, invalid or belongs to another model.
    """
    path = checkpoint_path(folder, attention=attention, seed=seed)
    check_archive(path)
    # weights_only=True refuses to run code hidden in the file. map_location="cpu" makes a model
    # that was trained on a GPU load on any computer.
    try:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    except (RuntimeError, UnpicklingError) as exc:
        raise ValueError(f"{path} does not hold plain PyTorch weights") from exc
    config = checkpoint.get("model_kwargs") if isinstance(checkpoint, dict) else None
    if not isinstance(config, dict) or "attention" not in config:
        raise ValueError(f"{path} lacks the model configuration")
    # Does the content match the file name we asked for?
    # Identity rejects integer flags and older checkpoints that described pooling.
    if (
        config.get("attention") is not attention
        or type(checkpoint.get("seed")) is not int
        or checkpoint["seed"] != seed
    ):
        raise ValueError(f"{path} does not match the requested variant or seed")
    # Training varies only the attention flag. A different width or output
    # count would silently change the experiment even with the same recipe.
    if config.keys() != {"attention"}:
        raise ValueError(f"{path} has an unsupported study architecture. Only attention may vary.")
    # Is all the extra information there, and was the model trained with the current loss?
    stats = checkpoint.get("stats")
    if not isinstance(stats, dict) or not stats:
        raise ValueError(f"{path} is missing normalization statistics")
    recipe: Recipe | None = checkpoint.get("recipe")
    if not isinstance(recipe, dict) or not Recipe.__required_keys__.issubset(recipe):
        raise ValueError(f"{path} is missing a complete training recipe")
    if recipe["loss"] != LOSS_NAME or recipe["loss_weights"] != LOSS_WEIGHTS:
        raise ValueError(f"{path} uses an incompatible loss recipe. Train a new checkpoint.")
    try:
        validate_stats(stats)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} has invalid normalization statistics. {exc}") from exc
    # Are the best epoch and its loss sensible numbers?
    best, loss = checkpoint.get("epoch", 0), checkpoint.get("val_loss", math.nan)
    if (
        type(best) is not int
        or best < 1
        or type(loss) not in (float, int)
        or not math.isfinite(loss)
        or loss < 0
    ):
        raise ValueError(f"{path} has invalid best-epoch metadata")
    # Older standalone weights have no completion record. Allow single-model
    # inference but never use such weights for a paired comparison.
    completed = checkpoint.get("completed_epochs", 0)
    if type(recipe["epochs"]) is not int or best > recipe["epochs"]:
        raise ValueError(f"{path} has an invalid training budget")
    if "completed_epochs" in checkpoint and (
        type(completed) is not int or not best <= completed <= recipe["epochs"]
    ):
        raise ValueError(f"{path} has invalid training progress")
    # All checks passed. Build an empty model, fill in the saved weights and switch it to
    # prediction mode with eval(), which turns dropout off and freezes BatchNorm.
    model = AirfoilCpNet(attention=attention)
    try:
        model.load_state_dict(checkpoint["model"])
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(
            f"{path} does not fit the layers in model.py. Restore the code that trained it."
        ) from exc
    return Checkpoint(model.eval(), tensors(stats), recipe, best, loss, completed)


def load_model(
    folder: Path = DEFAULT_WEIGHTS, *, attention: bool = False, seed: int = 42
) -> tuple[AirfoilCpNet, TensorMap]:
    """Load a single checkpoint on the CPU in evaluation mode, with a warning if it is unfinished.

    Args:
        folder: The folder with the trained models.
        attention: True for self-attention, False for the plain CNN.
        seed: Which seed to load.

    Returns:
        The model, and the averages and scales it needs.
    """
    checkpoint = _load_checkpoint(folder, attention=attention, seed=seed)
    # Training saves the best weights as it goes, so the file exists long before training is over.
    epochs = checkpoint.recipe["epochs"]
    if checkpoint.completed_epochs != epochs:
        print(
            f"Warning: the training of {checkpoint_path(folder, attention=attention, seed=seed)} is not "
            f"marked as finished (weights from epoch {checkpoint.best_epoch} of {epochs}). The results can "
            "be far off.",
            file=sys.stderr,
        )
    return checkpoint.model, checkpoint.stats


def load_checkpoints(folder: Path, *, seed: int) -> dict[str, Checkpoint]:
    """Load both models of one seed and check that they can be compared.

    The comparison is only fair if both used the same scaling and the same settings, and if both
    finished training.

    Args:
        folder: The folder with the trained models.
        seed: Which seed to load.

    Returns:
        The two checkpoints, under the names "cnn" and "self_attention".

    Raises:
        ValueError: If the two do not match or one of them is not finished.
    """
    cnn = _load_checkpoint(folder, attention=False, seed=seed)
    attention = _load_checkpoint(folder, attention=True, seed=seed)
    if not same_stats(cnn.stats, attention.stats):
        raise ValueError(f"Seed {seed} has different normalization for CNN and self-attention")
    if cnn.recipe != attention.recipe:
        raise ValueError(f"Seed {seed} has different training recipes for CNN and self-attention")
    pair = {variant_name(False): cnn, variant_name(True): attention}
    for name, fit in pair.items():
        if fit.completed_epochs != fit.recipe["epochs"]:
            raise ValueError(f"Seed {seed} {name} has not completed its training recipe")
    return pair


def load_pair(folder: Path = DEFAULT_WEIGHTS, *, seed: int = 42) -> tuple[dict[str, AirfoilCpNet], TensorMap]:
    """Load both variants only when their normalization and training recipes match.

    Args:
        folder: The folder with the trained models.
        seed: Which seed to load.

    Returns:
        The two models by name, and the averages and scales they share.
    """
    pair = load_checkpoints(folder, seed=seed)
    return {name: fit.model for name, fit in pair.items()}, pair["cnn"].stats


@torch.inference_mode()
def predict(
    model: AirfoilCpNet,
    stats: TensorMap,
    airfoil_y: ArrayLike,
    flow_params: ArrayLike,
    *,
    x_le: ArrayLike,
    return_weights: bool = False,
) -> TensorMap:
    """Predict physical fields and coefficients with one leading-edge x/c per profile.

    Ordinary evaluation only needs the fields and coefficients and can skip materializing the
    large attention maps.

    Args:
        model: A trained model in eval mode.
        stats: The averages and scales the model was trained with.
        airfoil_y: Surface heights, [B, 2, 200], upper surface first.
        flow_params: Sine and cosine of the angle and the scaled Reynolds number, [B, 3].
        x_le: The nose position of each airfoil, [B].
        return_weights: Also return the attention maps. The CNN has none.

    Returns:
        "cp" [B, 2, 200], "cf" [B, 2, 200] and "coeffs" [B, 2] in real units. On request, also
        "weights" as [batch, head, target, source].

    Raises:
        ValueError: If the model is in training mode, an input is invalid, or a prediction is not
            finite.
    """
    if model.training:
        raise ValueError("Call model.eval() before prediction to disable dropout and freeze batch statistics")
    # Convert the inputs to tensors and check their shapes and values.
    y = torch.as_tensor(airfoil_y, dtype=torch.float32)
    flow = torch.as_tensor(flow_params, dtype=torch.float32)
    if y.ndim != 3 or y.shape[1:] != (2, N_STATIONS) or flow.shape != (len(y), 3):
        raise ValueError(f"Expected airfoil_y [B,2,{N_STATIONS}] and flow_params [B,3]")
    if not torch.isfinite(y).all() or not torch.isfinite(flow).all():
        raise ValueError("Geometry and flow must be finite")
    nose = torch.as_tensor(x_le, dtype=torch.float32)
    if nose.shape != (len(y),) or not torch.isfinite(nose).all() or (nose >= 1).any():
        raise ValueError("Supply one finite x_le below 1 per airfoil")
    # Build and scale the five input curves, exactly as in training.
    inputs = features(y, flow, stats, x_le=nose)
    # Channel 4 is the x position. It must increase from the nose to the tail.
    if not (inputs[0][:, 4].diff(dim=-1) > 0).all():
        raise ValueError("Physical chord stations must be strictly increasing")
    # Run the network. The "*" passes geometry and flow as two separate arguments.
    if return_weights:
        cp, cf, coeff, weights = model(*inputs, return_weights=True)
    else:
        cp, cf, coeff = model(*inputs)
        weights = None
    # Undo the scaling: multiply by the scale and add the median. This is the exact opposite of
    # what dataset.py does with the targets.
    outputs = {
        "cp": cp * stats["cp_scale"] + stats["cp_median"],
        "cf": cf * stats["cf_scale"] + stats["cf_median"],
        "coeffs": coeff * stats["coeff_scale"] + stats["coeff_median"],
    }
    if return_weights and model.station_attention is not None:
        heads = model.station_attention.mha.num_heads
        if weights is None or weights.shape != (len(y), heads, N_STATIONS, N_STATIONS):
            raise ValueError("Expected attention weights [batch, head, target, source]")
        outputs["weights"] = weights
    # Never return "not a number" or infinity as if it were a real prediction.
    for name, value in outputs.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite {name} prediction. Check the inputs and checkpoint.")
    return outputs


def predict_cases(model: AirfoilCpNet, stats: TensorMap, cases: TensorMap) -> TensorMap:
    """Predict all cases of a split and keep their order.

    Work on 32 airfoils at a time to limit memory use, then join the results.

    Args:
        model: A trained model in eval mode.
        stats: The averages and scales the model was trained with.
        cases: The cases as loaded by read_split.

    Returns:
        The same as predict, with all cases joined.
    """
    results = []
    for start in range(0, len(cases["airfoil_y"]), 32):
        batch = slice(start, start + 32)
        y, flow, nose = (cases[key][batch] for key in ("airfoil_y", "flow_params", "x_le"))
        results.append(predict(model, stats, y, flow, x_le=nose))
    return {key: torch.cat([result[key] for result in results]) for key in results[0]}
