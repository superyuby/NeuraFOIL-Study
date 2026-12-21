"""Check long-range sensitivity and single-airfoil CPU inference cost."""

from collections.abc import Mapping
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from .data.dataset import TensorMap
from .inference import predict
from .model import AirfoilCpNet


@torch.inference_mode()
def distant_response(model: AirfoilCpNet, stats: TensorMap, cases: TensorMap) -> dict[str, float]:
    """Measure aft Cp and Cf changes after a smooth upper-surface nose perturbation.

    The bump is zero outside the first 10% of the nose-to-tail interval. Its
    continuous maximum is 0.001 chord at xi=0.05. Keep x/c and flow fixed to
    prevent a change elsewhere in the input. This measures sensitivity only.
    """
    if model.training:
        raise ValueError("Distant response requires eval mode to freeze BatchNorm and dropout")
    xi = cases["cp_x"]
    u = (xi / 0.1).clamp(0, 1)
    bump = 0.001 * (4 * u * (1 - u)).square()
    aft = xi >= 0.7
    changes: dict[str, list[float]] = {"far_cp": [], "far_cf": []}
    for start in range(0, len(cases["airfoil_y"]), 32):
        batch = slice(start, start + 32)
        y = cases["airfoil_y"][batch]
        flow = cases["flow_params"][batch]
        nose = cases["x_le"][batch]
        modified = y.clone()
        modified[:, 0] += bump
        original = predict(model, stats, y, flow, x_le=nose)
        perturbed = predict(model, stats, modified, flow, x_le=nose)
        for key in ("cp", "cf"):
            delta = (perturbed[key] - original[key])[..., aft]
            changes[f"far_{key}"].extend(delta.abs().mean(dim=(1, 2)).tolist())
    return {key: sum(values) / len(values) for key, values in changes.items()}


def cpu_latency_ms(
    models: Mapping[str, AirfoilCpNet], stats: TensorMap, sample: Mapping[str, np.ndarray]
) -> dict[str, float]:
    """Measure median CPU latency for a single prepared case with diagnostics disabled.

    Include input normalization, the forward pass and conversion to physical
    units. Omit file I/O, NACA generation, map extraction and plotting.
    """
    y = sample["airfoil_y"][None]
    flow = sample["flow_params"][None]
    nose = sample["x_le"][None]
    elapsed: dict[str, list[int]] = {name: [] for name in models}
    order = tuple(models.items())
    if any(next(model.parameters()).device.type != "cpu" for _, model in order):
        raise ValueError("CPU timing requires models loaded on the CPU")
    # Alternate which model runs first to limit order effects.
    for iteration in range(35):
        for name, model in order if iteration % 2 == 0 else reversed(order):
            start = perf_counter_ns()
            predict(model, stats, y, flow, x_le=nose)
            duration = perf_counter_ns() - start
            if iteration >= 5:
                elapsed[name].append(duration)
    return {name: median(values) / 1e6 for name, values in elapsed.items()}
