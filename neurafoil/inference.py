"""Load matched checkpoints and predict in physical units."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from numpy.typing import ArrayLike

from .data.dataset import TensorMap, features, tensors
from .data.grid import N_STATIONS
from .data.normalization import same_stats, validate_stats
from .model import AirfoilCpNet
from .paths import DEFAULT_WEIGHTS, checkpoint_path, variant_name
from .provenance import LOSS_NAME, LOSS_WEIGHTS, Recipe


@dataclass(frozen=True)
class Checkpoint:
    """Best validation weights and the progress of the fit that selected them."""

    model: AirfoilCpNet
    stats: TensorMap
    recipe: Recipe
    best_epoch: int
    val_loss: float
    completed_epochs: int


def _load_checkpoint(folder: Path, *, attention: bool, seed: int) -> Checkpoint:
    """Verify checkpoint identity and input metadata before restoring the model."""
    path = checkpoint_path(folder, attention=attention, seed=seed)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_kwargs"), dict):
        raise TypeError(f"{path} lacks the model configuration")
    config = checkpoint["model_kwargs"]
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
    stats = checkpoint.get("stats")
    if not isinstance(stats, dict):
        raise TypeError(f"{path} is missing normalization statistics")
    recipe: Recipe | None = checkpoint.get("recipe")
    if not isinstance(recipe, dict) or not Recipe.__required_keys__.issubset(recipe):
        raise ValueError(f"{path} is missing a complete training recipe")
    if recipe["loss"] != LOSS_NAME or recipe["loss_weights"] != LOSS_WEIGHTS:
        raise ValueError(f"{path} uses an incompatible loss recipe. Train a new checkpoint.")
    validate_stats(stats)
    best, loss = checkpoint["epoch"], checkpoint["val_loss"]
    if type(best) is not int or best < 1 or type(loss) not in (float, int) or not math.isfinite(loss):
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
    model = AirfoilCpNet(attention=attention)
    model.load_state_dict(checkpoint["model"])
    return Checkpoint(model.eval(), tensors(stats), recipe, best, loss, completed)


def load_model(
    folder: Path = DEFAULT_WEIGHTS, *, attention: bool = False, seed: int = 42
) -> tuple[AirfoilCpNet, TensorMap]:
    """Load a single checkpoint on the CPU in evaluation mode."""
    checkpoint = _load_checkpoint(folder, attention=attention, seed=seed)
    return checkpoint.model, checkpoint.stats


def load_checkpoints(folder: Path, *, seed: int) -> dict[str, Checkpoint]:
    """Only allow matched, completed fits to participate in a comparison."""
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


def load_pair_with_recipe(folder: Path, *, seed: int) -> tuple[dict[str, AirfoilCpNet], TensorMap, Recipe]:
    """Return a completed pair, shared normalization and the training settings."""
    pair = load_checkpoints(folder, seed=seed)
    return {name: fit.model for name, fit in pair.items()}, pair["cnn"].stats, pair["cnn"].recipe


def load_pair(folder: Path = DEFAULT_WEIGHTS, *, seed: int = 42) -> tuple[dict[str, AirfoilCpNet], TensorMap]:
    """Load both variants only when their normalization and training recipes match."""
    models, stats, _ = load_pair_with_recipe(folder, seed=seed)
    return models, stats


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

    Request weights to include the self-attention maps as [batch, head, target,
    source]. The CNN has no attention maps. Ordinary evaluation only needs the
    fields and coefficients and can skip materializing these square arrays.
    """
    if model.training:
        raise ValueError("Call model.eval() before prediction to disable dropout and freeze batch statistics")
    y = torch.as_tensor(airfoil_y, dtype=torch.float32)
    flow = torch.as_tensor(flow_params, dtype=torch.float32)
    if y.ndim != 3 or y.shape[1:] != (2, N_STATIONS) or flow.shape != (len(y), 3):
        raise ValueError(f"Expected airfoil_y [B,2,{N_STATIONS}] and flow_params [B,3]")
    if not torch.isfinite(y).all() or not torch.isfinite(flow).all():
        raise ValueError("Geometry and flow must be finite")
    nose = torch.as_tensor(x_le, dtype=torch.float32)
    if nose.shape != (len(y),) or not torch.isfinite(nose).all() or (nose >= 1).any():
        raise ValueError("Supply one finite x_le below 1 per airfoil")
    inputs = features(y, flow, stats, x_le=nose)
    if not (inputs[0][:, 4].diff(dim=-1) > 0).all():
        raise ValueError("Physical chord stations must be strictly increasing")
    if return_weights:
        cp, cf, coeff, weights = model(*inputs, return_weights=True)
    else:
        cp, cf, coeff = model(*inputs)
        weights = None
    # Check before rescaling. A single coefficient would broadcast to both Cl and Cd.
    if cp.shape != y.shape or cf.shape != y.shape or coeff.shape != (len(y), 2):
        raise ValueError(f"Expected Cp and Cf [B,2,{N_STATIONS}] and coefficients [B,2]")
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
    for name, value in outputs.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite {name} prediction. Check the inputs and checkpoint.")
    return outputs
