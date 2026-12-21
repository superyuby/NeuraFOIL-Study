"""Plot training and validation losses for a completed three-seed study."""

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from neurafoil.cli import DATA_ERRORS, print_message
from neurafoil.cli.plot import check_plot_output

if TYPE_CHECKING:
    from matplotlib.axes import Axes

BLOCK = 50
MODELS = (("cnn", "CNN", "#2358b8"), ("self_attention", "CNN + self-attention", "#008474"))


def read_losses(path: Path, epochs: int) -> NDArray[np.float64]:
    """Return validation and training losses in epoch order for a logarithmic plot."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [(r["epoch"], r["val_loss"], r["train_loss"]) for r in csv.DictReader(stream)]
    data = np.asarray(rows, dtype=np.float64)
    if len(data) != epochs or not np.array_equal(data[:, 0], np.arange(1, epochs + 1)):
        raise ValueError(f"{path} must cover epochs 1 through {epochs} in order")
    if not np.isfinite(data).all() or np.any(data[:, 1:] <= 0):
        raise ValueError(f"{path} must contain finite, positive losses")
    losses: NDArray[np.float64] = data[:, 1:].T
    return losses


def plot_curve(ax: "Axes", series: NDArray[np.float64], label: str, color: str, marker: str) -> None:
    """Place each block at its midpoint and mark the last block of each curve."""
    centers = np.arange(1, len(series) + 1).reshape(-1, BLOCK).mean(axis=1)
    low, median, high = np.percentile(series.reshape(-1, BLOCK), [10, 50, 90], axis=1)
    ax.fill_between(centers, low, high, color=color, alpha=0.17, lw=0)
    ax.plot(
        centers, median, color=color, lw=2, label=label, marker=marker, markevery=[-1], ms=5, clip_on=False
    )


def plot_training(results: Path, output: Path) -> None:
    """Compare within-block variation across epochs and report unsmoothed validation minima."""
    check_plot_output(output)
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullLocator

    from neurafoil.plotting import NAVY, _save

    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    seeds, epochs = run["seeds"], run["epochs"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) is not int for s in seeds):
        raise ValueError("Expected three distinct integer seeds")
    if type(epochs) is not int or epochs < BLOCK or epochs % BLOCK:
        raise ValueError(f"Expected a positive multiple of {BLOCK} epochs")

    fig = Figure(figsize=(14, 8))
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.18, hspace=0.11, wspace=0.10)
    fig.text(0.035, 0.921, "Training and validation loss by seed", size=21, weight="bold", color=NAVY)
    fig.text(
        0.035,
        0.869,
        f"Weighted, scaled MAE on a log scale. Each point shows the median of {BLOCK} epochs. "
        "Bands span the 10th to 90th percentiles within each block.",
        size=11,
        color=NAVY,
    )
    for col, seed in enumerate(seeds):
        top, bottom = axes[:, col]
        top.set_title(f"Seed {seed}", size=14, weight="bold", color=NAVY, pad=10)
        for ax, label in zip((top, bottom), ("Validation", "Training"), strict=True):
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(0, epochs)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce5eb")
            ax.tick_params(length=0, pad=5, colors=NAVY)
            ax.spines[:].set_visible(False)
            if col == 0:
                ax.set_ylabel(label, weight="bold", fontsize=12, color=NAVY, labelpad=10)
        bottom.text(
            0.5,
            -0.36,
            "Best validation loss",
            transform=bottom.transAxes,
            ha="center",
            weight="bold",
            color=NAVY,
            size=11,
        )
        for i, (variant, label, color) in enumerate(MODELS):
            losses = read_losses(results / f"{variant}_{seed}.csv", epochs)
            for ax, series in zip((top, bottom), losses, strict=True):
                plot_curve(ax, series, label, color, ("o", "s")[i])
            bottom.text(
                0.05 + 0.90 * i,
                -0.48,
                f"{'CNN' if i == 0 else 'Attention'}    {losses[0].min():.5f}",
                ha="left" if i == 0 else "right",
                transform=bottom.transAxes,
                weight="bold",
                size=11,
                color=color,
            )
    axes[1, 1].set_xlabel(f"Epoch   /   {epochs:,}", color=NAVY, size=11)
    axes[0, 0].legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.935),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        labelcolor=NAVY,
        fontsize=12,
    )
    _save(fig, output)


def main() -> None:
    """Write a new figure without accessing weights or CFD data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"), help="Folder with run.json and CSVs")
    parser.add_argument("--out", type=Path, required=True, help="New PNG, SVG or PDF path")
    args = parser.parse_args()
    try:
        plot_training(args.results, args.out)
    except DATA_ERRORS as exc:
        parser.error(str(exc))
    print_message(f"Saved {args.out}")


if __name__ == "__main__":
    main()
