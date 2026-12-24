"""Prepare the AirfRANS OpenFOAM dataset on 200 Chebyshev-Lobatto stations."""

import argparse
import logging
from pathlib import Path

from neurafoil.cli import DATA_ERRORS, print_message
from neurafoil.data.preprocessing import preprocess
from neurafoil.paths import DEFAULT_DATA


def main(argv: list[str] | None = None) -> None:
    """Read the options and convert the simulations into prepared cases.

    You only need to run this once. Training and evaluation read the result.

    Args:
        argv: The words typed after the command. None reads them from the terminal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="AirfRANS OF_dataset directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA, help="New directory for prepared cases")
    parser.add_argument(
        "--surface-cache", type=Path, help="Optional directory of extracted wall-face NPZ files"
    )
    parser.add_argument("--seed", type=int, default=42, help="Validation split seed")
    args = parser.parse_args(argv)
    # Show the progress messages from preprocessing.py in the terminal.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        counts = preprocess(args.source, args.out, surface_cache=args.surface_cache, seed=args.seed)
    except DATA_ERRORS as exc:
        parser.error(str(exc) or "Empty or truncated input file")
    print_message(
        f"Prepared {args.out} ({counts['full_train']} train, {counts['full_val']} validation, "
        f"{counts['full_test']} test)"
    )


if __name__ == "__main__":
    main()
