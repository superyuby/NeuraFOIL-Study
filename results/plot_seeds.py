"""Rebuild the README's per-seed comparison from the archived test scores."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
METRICS = {"cp": "Pressure (Cp)", "cf": "Wall shear (Cf)", "cl": "Lift (Cl)", "cd": "Drag (Cd)"}
NAVY, TEAL, RUST = "#162c43", "#006f79", "#ad4b21"


def main() -> None:
    """Compare each attention model with the CNN trained using the same seed."""
    with (HERE / "test.csv").open(encoding="utf-8", newline="") as stream:
        scores = {(row["seed"], row["variant"]): row for row in csv.DictReader(stream)}
    seeds = sorted({seed for seed, _ in scores})
    fig = Figure(figsize=(10, 5.3), facecolor="white")
    ax = fig.add_axes((0.26, 0.1, 0.72, 0.76))
    ax.set(xlim=(-68, 32), ylim=(14.5, -0.5), yticks=[], xticks=range(-60, 31, 15))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0, pad=7, colors=NAVY)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e7eb", lw=0.8)
    ax.axvline(0, color=NAVY, lw=1.1)
    fig.text(0.02, 0.93, "Change in mean absolute error by training seed", color=NAVY, size=16, weight="bold")
    for x, label, color in [
        (0.02, "Quantity", NAVY),
        (0.20, "Seed", NAVY),
        (0.26, "Lower error with attention", TEAL),
        (0.76, "Higher error with attention", RUST),
    ]:
        fig.text(x, 0.88, label, color=color, size=10, weight="bold")

    for group, (key, label) in enumerate(METRICS.items()):
        top = group * (len(seeds) + 1)
        if top:
            ax.axhline(top - 1, xmin=-1 / 3, color="#e0e7eb", lw=0.8, clip_on=False)
        ax.text(
            -0.333,
            top + 1,
            label,
            color=NAVY,
            weight="bold",
            size=12,
            va="center",
            transform=ax.get_yaxis_transform(),
        )
        for offset, seed in enumerate(seeds):
            y = top + offset
            ax.text(-0.06, y, seed, color=NAVY, va="center", ha="center", transform=ax.get_yaxis_transform())
            cnn = float(scores[seed, "cnn"][key])
            change = 100 * (float(scores[seed, "self_attention"][key]) / cnn - 1)
            lower = change < 0
            color = TEAL if lower else RUST
            ax.barh(y, change, color=color, height=0.62)
            ax.text(
                change + (-1 if lower else 1),
                y,
                f"{change:+.1f}%".replace("-", "−"),
                color=color,
                weight="bold",
                va="center",
                ha="right" if lower else "left",
            )
    fig.savefig(HERE / "seeds.png", dpi=180)


if __name__ == "__main__":
    main()
