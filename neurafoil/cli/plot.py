"""Plot the chord grid or the flow conditions in a prepared dataset."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from neurafoil.cli import DATA_ERRORS, check_output, print_message
from neurafoil.paths import DEFAULT_DATA


def check_plot_output(path: Path) -> None:
    """Validate the destination and optional plotting dependency before computation.

    Matplotlib is only needed for figures, so it is not installed by default. find_spec checks if
    it is there without loading it.

    Args:
        path: The image file we want to create.

    Raises:
        ValueError: If the ending is not allowed or Matplotlib is not installed.
    """
    check_output(path, ".png", ".svg", ".pdf")
    if find_spec("matplotlib") is None:
        raise ValueError("Matplotlib is required. Install the optional 'plot' extra.")


def main(argv: list[str] | None = None) -> None:
    """Render a figure to disk without loading a model or opening a GUI.

    Args:
        argv: The words typed after the command. None reads them from the terminal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    # Two subcommands, each with its own options: "plot.py sampling" and "plot.py dataset".
    commands = parser.add_subparsers(dest="figure", required=True)
    sampling = commands.add_parser("sampling", help="Compare Chebyshev and uniform chord spacing")
    sampling.add_argument("--naca", default="2412", help="Four- or five-digit NACA code (default 2412)")
    dataset = commands.add_parser("dataset", help="Show the flow conditions for each split")
    dataset.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Prepared dataset directory")
    for command in (sampling, dataset):
        command.add_argument("--out", type=Path, help="PNG, SVG or PDF path (default runs/<figure>.png)")
    args = parser.parse_args(argv)
    # Use the given path, or a default such as runs/sampling.png.
    output = args.out or Path("runs") / f"{args.figure}.png"
    try:
        check_plot_output(output)
        from neurafoil.plotting import plot_dataset, plot_sampling

        if args.figure == "sampling":
            plot_sampling(output, naca=args.naca)
        else:
            plot_dataset(args.data, output)
    except DATA_ERRORS as exc:
        parser.error(str(exc) or "Empty or truncated input file")
    print_message(f"Saved {output}")


if __name__ == "__main__":
    main()
