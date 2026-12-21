"""Predict lift, drag, pressure and wall friction from a NACA profile or a prepared case."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from neurafoil.cli import MODEL_ERRORS, check_output, print_message
from neurafoil.cli.plot import check_plot_output
from neurafoil.cli.variants import add_variant_arguments, selected_variants
from neurafoil.data.grid import CHEBYSHEV
from neurafoil.data.io import read_case
from neurafoil.data.naca import generate_naca_sample
from neurafoil.paths import DEFAULT_WEIGHTS, checkpoint_path, variant_name
from neurafoil.provenance import validate_seeds


def main(argv: list[str] | None = None) -> None:
    """Run a single prediction or a paired prediction with optional diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_variant_arguments(parser)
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
    except MODEL_ERRORS as exc:
        parser.error(str(exc) or "Empty or truncated input file")


def _run(args: argparse.Namespace) -> None:
    """Check all requested destinations and inputs before loading checkpoints."""
    if args.save and args.plot:
        archive, figure = args.save.resolve(), args.plot.resolve()
        if archive == figure or archive in figure.parents or figure in archive.parents:
            raise ValueError("--save and --plot must point to separate files")
    if args.save:
        check_output(args.save, ".npz")
    if args.plot:
        check_plot_output(args.plot)
        from neurafoil.plotting import plot_prediction

    if args.input:
        if args.aoa is not None or args.re is not None:
            raise ValueError("--input already contains the flow conditions")
        sample = read_case(args.input, fields=("airfoil_y", "flow_params"))
        title = args.input.stem
    else:
        angle = 5.0 if args.aoa is None else args.aoa
        re = 3e6 if args.re is None else args.re
        if not np.isfinite([angle, re]).all() or re <= 0:
            raise ValueError("Use a finite angle and positive Reynolds number")
        sample = generate_naca_sample(args.naca, CHEBYSHEV, angle, re)
        title = f"NACA {args.naca}  |  AoA = {angle:g} deg  |  Re = {re:g}"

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
    if not np.array_equal(sample["cp_x"], stats["cp_x"].numpy()):
        raise ValueError("Input and checkpoint have different chord grids")
    print_message(title)
    results = {}
    for name, model in models.items():
        out = predict(
            model,
            stats,
            sample["airfoil_y"][None],
            sample["flow_params"][None],
            x_le=sample["x_le"][None],
            return_weights=bool(args.save or args.plot),
        )
        results[name] = {key: value[0].numpy() for key, value in out.items()}
        cl, cd = results[name]["coeffs"]
        print(f"{name:14} Cl={cl:.6f}  Cd={cd:.7f}")
    if args.benchmark:
        import torch

        from neurafoil.diagnostics import cpu_latency_ms

        print(f"PyTorch {torch.__version__} | CPU intra-op threads: {torch.get_num_threads()}")
        print("CPU latency per case (median of 30 predictions after 5 warm-ups, maps disabled)")
        for name, milliseconds in cpu_latency_ms(models, stats, sample).items():
            count = sum(p.numel() for p in models[name].parameters())
            print(f"{name:14} {count:,} parameters  {milliseconds:.3f} ms")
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
