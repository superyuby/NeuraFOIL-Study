"""Check long-range sensitivity and single-airfoil CPU inference cost.

Two extra checks that are not about accuracy:

- distant_response: if we change the nose a little, does the prediction at the tail move?
- cpu_latency_ms: how long does one prediction take?
"""

from collections.abc import Mapping
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from .data.dataset import TensorMap
from .inference import predict, predict_cases
from .model import AirfoilCpNet


@torch.inference_mode()
def distant_response(model: AirfoilCpNet, stats: TensorMap, cases: TensorMap) -> dict[str, float]:
    """Measure aft Cp and Cf changes after a smooth upper-surface nose perturbation.

    "Aft" means towards the tail. We predict each airfoil twice, once as it is and once with a
    tiny bump near the nose. Then we measure how much the prediction changed near the tail.

    The CNN only looks at nearby stations, so its answer near the tail should not change.
    Self-attention sees all stations, so its answer can change.

    The bump is zero outside the first 10% of the nose-to-tail interval. Its continuous maximum is
    0.001 chord at xi=0.05. Keep x/c and flow fixed to prevent a change elsewhere in the input.
    This measures sensitivity only. It does not tell us whether the changed answer is correct.

    Args:
        model: A trained model in eval mode.
        stats: The averages and scales the model was trained with.
        cases: The airfoils to test.

    Returns:
        "far_cp" and "far_cf", the average absolute changes near the tail.
    """
    # xi is the station position from 0 (nose) to 1 (tail).
    xi = cases["station_grid"]
    # u goes from 0 to 1 over the first 10% of the chord and then stays at 1.
    u = (xi / 0.1).clamp(0, 1)
    # 4u(1-u) is a hill: 0 at both ends and 1 in the middle. Squaring it makes the ends flat, so
    # the bump joins the original surface without a kink. The 0.001 sets its height.
    bump = 0.001 * (4 * u * (1 - u)).square()
    # Mask that selects the last 30% of the chord.
    aft = xi >= 0.7
    # Copy first. Without clone(), the next line would also change the original data.
    modified = cases["airfoil_y"].clone()
    # Index 0 is the upper surface. The lower surface stays as it was.
    modified[:, 0] += bump
    original = predict_cases(model, stats, cases)
    perturbed = predict_cases(model, stats, {**cases, "airfoil_y": modified})
    response = {}
    for key in ("cp", "cf"):
        # "..." means "all earlier dimensions", so this keeps every case and both surfaces but
        # only the stations near the tail.
        change = (perturbed[key] - original[key])[..., aft].abs()
        # Average over surfaces and stations first, then over the airfoils.
        per_case = change.mean(dim=(1, 2)).tolist()
        response[f"far_{key}"] = sum(per_case) / len(per_case)
    return response


def cpu_latency_ms(
    models: Mapping[str, AirfoilCpNet], stats: TensorMap, sample: Mapping[str, np.ndarray]
) -> dict[str, float]:
    """Measure median CPU latency for a single prepared case with diagnostics disabled.

    Latency is the time from asking for a prediction to having it, here in milliseconds.

    Include input normalization, the forward pass and conversion to physical units. Omit file I/O,
    NACA generation, map extraction and plotting.

    Args:
        models: The models to time, by name.
        stats: The averages and scales the models were trained with.
        sample: One prepared airfoil, without a batch dimension.

    Returns:
        The median time in milliseconds for each model name.

    Raises:
        ValueError: If a model is not on the CPU.
    """
    # The model expects a batch. [None] adds a batch dimension of size 1 at the front, so one
    # airfoil becomes "a batch of one airfoil".
    y = sample["airfoil_y"][None]
    flow = sample["flow_params"][None]
    nose = sample["x_le"][None]
    elapsed: dict[str, list[int]] = {name: [] for name in models}
    order = tuple(models.items())
    # Work on a GPU runs in the background, so a simple stopwatch would stop too early.
    if any(next(model.parameters()).device.type != "cpu" for _, model in order):
        raise ValueError("CPU timing requires models loaded on the CPU")
    # Alternate which model runs first to limit order effects.
    for iteration in range(35):
        for name, model in order if iteration % 2 == 0 else reversed(order):
            start = perf_counter_ns()
            predict(model, stats, y, flow, x_le=nose)
            duration = perf_counter_ns() - start
            # The first 5 rounds only warm up caches and memory. Do not count them.
            if iteration >= 5:
                elapsed[name].append(duration)
    # The median ignores the odd slow run, for example when the computer was busy. Dividing by one
    # million turns nanoseconds into milliseconds.
    return {name: median(values) / 1e6 for name, values in elapsed.items()}
