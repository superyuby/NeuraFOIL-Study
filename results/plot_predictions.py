"""Rebuild the upper-surface pressure figure using the six archived fits."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from neurafoil.data.dataset import read_split
from neurafoil.data.grid import physical_stations
from neurafoil.data.io import read_manifest
from neurafoil.data.naca import RE_MAX, RE_MIN
from neurafoil.evaluation import _weights_fingerprint
from neurafoil.inference import load_pair, predict_cases
from neurafoil.metrics import error_metrics
from neurafoil.paths import DEFAULT_DATA, DEFAULT_WEIGHTS
from neurafoil.provenance import split_fingerprint

RESULTS = Path(__file__).parent
STYLES = {
    "cnn": ("CNN", "#b44716", "--"),
    "self_attention": ("CNN + self-attention", "#00776e", "-"),
}


def select_cases(cnn_mae: np.ndarray) -> np.ndarray:
    """Nearest ranks of the seed-mean baseline error, breaking ties in manifest order."""
    scores = cnn_mae.mean(axis=0)
    ranks = np.ceil(np.array([0.50, 0.95]) * len(scores)).astype(int)
    return np.argsort(scores, kind="stable")[ranks - 1]


def plot(data: Path, weights: Path, out: Path) -> None:
    cases = read_split(data, "test")
    targets = {key: value.numpy() for key, value in cases.items()}
    names = read_manifest(data / "manifest.json", prepared=True)["full_test"]
    split_hash = split_fingerprint(names, cases)
    with (RESULTS / "test.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seeds = sorted({int(row["seed"]) for row in rows})
    recorded = {(int(row["seed"]), row["variant"]): row for row in rows}
    pressure: dict[str, list[np.ndarray]] = {name: [] for name in STYLES}
    errors: dict[str, list[np.ndarray]] = {name: [] for name in STYLES}
    for seed in seeds:
        models, stats = load_pair(weights, seed=seed)
        for name, model in models.items():
            row = recorded[seed, name]
            if row["split_sha256"] != split_hash or row["weights_sha256"] != _weights_fingerprint(model):
                raise ValueError(f"Different test data or weights for {name}, seed {seed}")
            prediction = {k: v.numpy() for k, v in predict_cases(model, stats, cases).items()}
            _, per_case = error_metrics(prediction, targets)
            for key in ("cp", "cf"):
                if not np.isclose(per_case[key].mean(), float(row[key]), rtol=1e-4, atol=1e-10):
                    raise ValueError(f"{key} MAE differs from the archive for {name}, seed {seed}")
            pressure[name].append(prediction["cp"][:, 0])
            errors[name].append(np.stack([per_case["cp"], per_case["cf"]]))

    delta = np.mean(errors["self_attention"], axis=0) - np.mean(errors["cnn"], axis=0)
    for key, values in zip(("Cp", "Cf"), delta, strict=True):
        print(f"{key} MAE fell on {np.count_nonzero(values < 0)} of {len(names)} cases.")

    indices = select_cases(np.stack(errors["cnn"])[:, 0])
    x = physical_stations(targets["station_grid"], targets["x_le"])
    fig = Figure(figsize=(10.4, 6.9), facecolor="white")
    axes = fig.subplots(2, 2, height_ratios=(1.45, 1))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.79, bottom=0.11, hspace=0.38, wspace=0.21)
    ink = "#162e45"
    fig.suptitle("Upper-surface pressure and signed error", color=ink, fontsize=16, weight="bold", y=0.98)
    for col, index in enumerate(indices):
        print(names[index])
        top, bottom = axes[:, col]
        sin_a, cos_a, re_norm = targets["flow_params"][index]
        angle = np.degrees(np.arctan2(sin_a, cos_a))
        re = (RE_MIN + re_norm * (RE_MAX - RE_MIN)) / 1e6
        rank = ("50th", "95th")[col]
        top.set_title(f"{rank} percentile   ·   α = {angle:.1f}°   ·   Re = {re:.2f}M", color=ink, pad=10)
        xi = x[index]
        truth = targets["cp"][index, 0]
        top.plot(xi, truth, color=ink, lw=3, label="CFD")
        top.invert_yaxis()
        bottom.axhline(0, color=ink, lw=0.85)
        for name, (label, color, style) in STYLES.items():
            curve = np.mean(pressure[name], axis=0)[index]
            top.plot(xi, curve, style, color=color, lw=1.6, label=label)
            bottom.plot(xi, curve - truth, style, color=color, lw=1.7)
        for ax in (top, bottom):
            ax.grid(color="#e1e8ec", lw=0.65)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#96aebe")
            ax.tick_params(colors=ink, length=3)
            ax.set_xlim(min(0, xi[0]), 1)
        top.set_xlabel("Chord position  x/c", color=ink)
        bottom.set_xlim(min(0, xi[0]), 0.05)
        bottom.set_xlabel("Leading edge  ·  first 5% of the chord  (x/c)", color=ink)
    axes[0, 0].set_ylabel("Pressure coefficient  Cp", color=ink)
    axes[1, 0].set_ylabel("Predicted Cp − CFD", color=ink)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.932),
        ncol=3,
        frameon=False,
    )
    fig.savefig(out, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=RESULTS / "predictions.png")
    args = parser.parse_args()
    plot(args.data, args.weights, args.out)
