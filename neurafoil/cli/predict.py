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
from neurafoil.data.grid import CHEBYSHEV, physical_stations
from neurafoil.data.io import read_case
from neurafoil.data.naca import generate_naca_sample, model_ordinates
from neurafoil.paths import DEFAULT_WEIGHTS, checkpoint_path, variant_name
from neurafoil.provenance import validate_seeds

# NACA codes like the airfoils in AirfRANS: symmetric, four digits with up to 7% camber at 20 to
# 70% of the chord, or five digits with a first digit up to 4, camber at 15% or later and no reflex.
_TRAINED_CODES = r"(000?|[1-7][2-7]|[1-4][3-5]0)\d\d"


def main(argv: list[str] | None = None) -> None:
    """Run a single prediction or a paired prediction with optional diagnostics.

    You can describe an airfoil with a NACA code, an angle and a Reynolds number, or use a
    prepared .npz case. This function only reads the options. The work happens in _run.

    Args:
        argv: The words typed after the command. None reads them from the terminal.
    """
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
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure median single-case CPU latency without attention maps",
    )
    args = parser.parse_args(argv)
    try:
        validate_seeds([args.seed])
        _run(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> None:
    """Check all requested destinations and inputs before loading checkpoints.

    The order is: check where to save, build the input, load the models, predict, and then do the
    optional extras (timing, saving, plotting).

    Args:
        args: The options after parsing.

    Raises:
        FileNotFoundError: If a trained model is missing.
        ValueError: If the options contradict each other or an input is invalid.
    """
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

    # Get the airfoil and the flow conditions, from a file or from a formula.
    if args.input:
        if args.aoa is not None or args.re is not None:
            raise ValueError("--input already contains the flow conditions")
        sample = read_case(args.input, fields=("airfoil_y", "flow_params"))
        # Both surfaces of a prepared airfoil end flat, with a tiny gap between them. Convert any other
        # outline as for a NACA code: with a closed tail, the pressure error is up to 13 times larger.
        heights = sample["airfoil_y"]
        if not np.array_equal(heights[:, -1], heights[:, -2]):
            stations = physical_stations(sample["station_grid"], sample["x_le"])
            sample["airfoil_y"] = model_ordinates(stations, heights)
        title = args.input.stem
    else:
        # The defaults are filled in here and not in the option itself. This way, we can tell
        # whether the user typed a value, which is not allowed together with --input.
        angle = 5.0 if args.aoa is None else args.aoa
        re = 3e6 if args.re is None else args.re
        if not np.isfinite([angle, re]).all() or re <= 0:
            raise ValueError("Use a finite angle and positive Reynolds number")
        sample = generate_naca_sample(args.naca, CHEBYSHEV, angle, re)
        title = f"NACA {args.naca}  |  AoA = {angle:g} deg  |  Re = {re:g}"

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
    # The model only understands the stations it was trained on.
    if not np.array_equal(sample["station_grid"], stats["station_grid"].numpy()):
        raise ValueError("Input and checkpoint have different chord grids")
    print_message(title)
    # Outside the conditions seen in training, a result can look normal and still be wrong. The
    # angle is stored as sine and cosine, so allow for a little rounding when turning it back.
    sine, cosine, re_scaled = map(float, sample["flow_params"])
    angle = float(np.degrees(np.arctan2(sine, cosine)))
    if not (-5.001 <= angle <= 15.001 and 0 <= re_scaled <= 1):
        print(
            "Warning: this case is outside the training range (angles from -5 to 15 degrees, "
            "Reynolds numbers from 2 to 6 million). The results can be far off.",
            file=sys.stderr,
        )
    # The same is true for shapes unlike the training airfoils. Those have a gap of at least 0.00003 at
    # the tail and scaled heights below 5.2. A wrong unit, an open tail or a small shift up or down
    # gives far larger heights.
    upper, lower = sample["airfoil_y"]
    scaled = (sample["airfoil_y"] - stats["airfoil_y_mean"].numpy()) / stats["airfoil_y_std"].numpy()
    if not (
        0.049 <= (upper - lower).max() <= 0.205
        and upper[-1] - lower[-1] >= 2e-5
        and np.abs(scaled).max() <= 6
        and abs(sample["x_le"]) <= 0.01
        and (args.input or fullmatch(_TRAINED_CODES, args.naca.strip()))
    ):
        print(
            "Warning: the training data has no shapes like this one. Its airfoils are 5 to 20% thick, "
            "with up to 7% camber at 15 to 70% of the chord, no reflex and an almost closed tail. "
            "The results can be far off.",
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
    # Optional: measure the speed and count the weights of each model.
    if args.benchmark:
        import torch

        from neurafoil.diagnostics import cpu_latency_ms

        print(f"PyTorch {torch.__version__} | CPU intra-op threads: {torch.get_num_threads()}")
        print("CPU latency per case (median of 30 predictions after 5 warm-ups, maps disabled)")
        for name, milliseconds in cpu_latency_ms(models, stats, sample).items():
            count = sum(p.numel() for p in models[name].parameters())
            print(f"{name:14} {count:,} parameters  {milliseconds:.3f} ms")
    # Optional: save the inputs and all predictions in one file. Each prediction gets the model
    # name in front, for example cnn_cp. The inputs are included so that --input can read the file
    # again later.
    if args.save:
        arrays: dict[str, Any] = dict(sample)
        for name, result in results.items():
            arrays.update({f"{name}_{key}": value for key, value in result.items()})
        args.save.parent.mkdir(exist_ok=True, parents=True)
        with args.save.open("xb") as file:
            np.savez_compressed(file, **arrays)
    # Optional: draw the figure.
    if args.plot:
        plot_prediction(title, sample, results, args.plot)


if __name__ == "__main__":
    main()
