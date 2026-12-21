"""Fit the CNN with or without global self-attention. The default is the CNN alone."""

import argparse
from pathlib import Path

from neurafoil.cli import MODEL_ERRORS
from neurafoil.cli.variants import add_variant_arguments, selected_variants
from neurafoil.paths import DEFAULT_DATA
from neurafoil.provenance import validate_seeds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_variant_arguments(parser)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs") / "quick")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch) < 1:
        parser.error("Use positive epochs and batch size")

    try:
        validate_seeds(args.seeds)
        from neurafoil.training import train

        train(
            data=args.data,
            output=args.out,
            seeds=args.seeds,
            variants=selected_variants(args),
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
        )
    except MODEL_ERRORS as exc:
        parser.error(str(exc) or "Empty or truncated input file")


if __name__ == "__main__":
    main()
