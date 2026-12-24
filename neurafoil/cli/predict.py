"""Predict lift, drag, pressure and wall friction from a NACA profile or a prepared case."""

import argparse
import sys
from pathlib import Path
from re import fullmatch
from typing import Any

import numpy as np

from neurafoil.cli import INPUT_ERRORS, check_output, print_message
from neurafoil.cli.plot import check_plot_output
from neurafoil.cli.variants import add_variant_arguments, selected_variants
from neurafoil.data.grid import CHEBYSHEV, FloatArray, physical_stations
from neurafoil.data.io import read_case
from neurafoil.data.naca import generate_naca_sample, model_ordinates
from neurafoil.paths import DEFAULT_WEIGHTS, checkpoint_path, variant_name
from neurafoil.provenance import validate_seeds

# Conservative shape screen for discrete NACA codes. The training parameters are continuous.
_TYPICAL_CODES = r"(000?|[1-7][2-7]|[1-4][3-5]0)\d\d"


def _tail_offset(heights: np.ndarray) -> float:
    """Estimate the vertical shift of the tip before the last wall heights were repeated."""
    # The final three stations can be flat. Extend the midline from the preceding two to x/c = 1.
    x0, x1 = CHEBYSHEV[-5:-3]
    y0, y1 = heights[:, -5:-3].mean(axis=0)
    return float(y1 + (1 - x1) * (y1 - y0) / (x1 - x0))


def main(argv: list[str] | None = None) -> None:
    """Predict one airfoil using the requested models."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_variant_arguments(parser)
    # The airfoil comes from a NACA code or from a file, never from both.
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--naca", default="2412")
    source.add_argument("--input", type=Path, help="Prepared Chebyshev NPZ including the leading edge x_le")
    parser.add_argument("--aoa", type=float, help="NACA angle in degrees, default 5")
    parser.add_argument("--re", type=float, help="NACA Reynolds number, default 3000000")
    parser.add_argument(
        "--weights", type=Path, default=DEFAULT_WEIGHTS, help="Directory of trained checkpoints"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, help="Write predictions and any per-head attention maps to NPZ")
    parser.add_argument("--plot", type=Path, help="Write a figure using optional Matplotlib")
    args = parser.parse_args(argv)
    try:
        validate_seeds([args.seed])
        _run(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


def _input_case(args: argparse.Namespace) -> tuple[dict[str, FloatArray], str]:
    """Prepare a file or a NACA profile and its title before loading PyTorch."""
    if args.input:
        if args.aoa is not None or args.re is not None:
            raise ValueError("--input already contains the flow conditions")
        sample = read_case(args.input, fields=("airfoil_y", "flow_params"))
        stations = physical_stations(sample["station_grid"], sample["x_le"])
        sample["airfoil_y"] = model_ordinates(stations, sample["airfoil_y"])
        return sample, args.input.stem

    # Apply defaults here so we can detect explicit flow options alongside --input.
    angle = 5.0 if args.aoa is None else args.aoa
    re = 3e6 if args.re is None else args.re
    if not np.isfinite([angle, re]).all() or re <= 0:
        raise ValueError("Use a finite angle and positive Reynolds number")
    sample = generate_naca_sample(args.naca, CHEBYSHEV, angle, re)
    return sample, f"NACA {args.naca}  |  AoA = {angle:g} deg  |  Re = {re:g}"


def _run(args: argparse.Namespace) -> None:
    """Check destinations and inputs, load the models, then predict, save and plot."""
    # The two outputs must be different files, and one must not be inside the other.
    if args.save and args.plot:
        archive, figure = args.save.resolve(), args.plot.resolve()
        if archive == figure or archive in figure.parents or figure in archive.parents:
            raise ValueError("--save and --plot must point to separate files")
    if args.save:
        check_output(args.save, ".npz")
    if args.plot:
        check_plot_output(args.plot)
        from neurafoil.plotting import plot_prediction

    sample, title = _input_case(args)
    # Make sure all model files exist before loading PyTorch, which is slow.
    variants = selected_variants(args)
    for attention in variants:
        path = checkpoint_path(args.weights, attention=attention, seed=args.seed)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run study.py first or point --weights to trained checkpoints."
            )

    from neurafoil.inference import load_model, load_pair, predict

    if len(variants) == 2:
        models, stats = load_pair(args.weights, seed=args.seed)
    else:
        model, stats = load_model(args.weights, attention=variants[0], seed=args.seed)
        models = {variant_name(variants[0]): model}
    if not np.array_equal(sample["station_grid"], stats["station_grid"].numpy()):
        raise ValueError("Input and checkpoint have different chord grids")
    print_message(title)
    # Allow for rounding when recovering the angle from its sine and cosine.
    sine, cosine, re_scaled = map(float, sample["flow_params"])
    angle = float(np.degrees(np.arctan2(sine, cosine)))
    if not (-5.001 <= angle <= 15.001 and 0 <= re_scaled <= 1):
        print(
            "Warning: this case is outside the training range (angles from -5 to 15 degrees, "
            "Reynolds numbers from 2 to 6 million). The results can be far off.",
            file=sys.stderr,
        )
    # A small vertical shift can change pressure predictions even when all heights look plausible.
    heights = sample["airfoil_y"]
    upper, lower = heights
    scaled = (heights - stats["airfoil_y_mean"].numpy()) / stats["airfoil_y_std"].numpy()
    if not (
        0.049 <= (upper - lower).max() <= 0.205
        and upper[-1] - lower[-1] >= 2e-5
        and abs(_tail_offset(heights)) <= 5e-5
        and np.abs(scaled).max() <= 6
        and abs(sample["x_le"]) <= 0.01
        and (args.input or fullmatch(_TYPICAL_CODES, args.naca.strip()))
    ):
        print(
            "Warning: unusual airfoil shape or alignment. Check the chord units and center the "
            "trailing edge at (1, 0). The shape check expects roughly 5 to 20% thickness "
            "and flags reflex NACA codes. "
            "Predictions may be unreliable.",
            file=sys.stderr,
        )
    # Predict with each model. [None] adds a batch dimension, because the model expects a batch,
    # even if it contains only one airfoil. value[0] removes it again.
    results = {}
    for name, model in models.items():
        out = predict(
            model,
            stats,
            sample["airfoil_y"][None],
            sample["flow_params"][None],
            x_le=sample["x_le"][None],
            # The attention maps are large, so only ask for them when they will be used.
            return_weights=bool(args.save or args.plot),
        )
        results[name] = {key: value[0].numpy() for key, value in out.items()}
        cl, cd = results[name]["coeffs"]
        print(f"{name:14} Cl={cl:.6f}  Cd={cd:.7f}")
    # Include the exact model inputs so that --input can replay the prediction.
    if args.save:
        arrays: dict[str, Any] = dict(sample)
        for name, result in results.items():
            arrays.update({f"{name}_{key}": value for key, value in result.items()})
        args.save.parent.mkdir(exist_ok=True, parents=True)
        with args.save.open("xb") as file:
            np.savez_compressed(file, **arrays)
    if args.plot:
        plot_prediction(title, sample, results, args.plot)


if __name__ == "__main__":
    main()
