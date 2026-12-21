"""Check the published tables and learning curves without weights, CFD files or PyTorch."""

import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from neurafoil.data.io import read_manifest
from neurafoil.metrics import PAIRED_METRICS, ErrorArrays, Row
from neurafoil.provenance import source_fingerprint
from neurafoil.report import mean_scores, write_comparison

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_csv(name: str) -> list[dict[str, str]]:
    """Read one table from the archived run."""
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_history(name: str, epochs: int, row: dict[str, str]) -> None:
    """Recover the selected epoch and independently score its physical-unit MAEs."""
    history = read_csv(name)
    if len(history) != epochs:
        raise ValueError(f"{name} must contain {epochs} epochs")
    for epoch, step in enumerate(history, 1):
        values = [float(step[key]) for key in ("learning_rate", "train_loss", "val_loss")]
        if int(step["epoch"]) != epoch or not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError(f"Invalid record in {name} at epoch {epoch}")
    best = min(history, key=lambda step: float(step["val_loss"]))
    if best["epoch"] != row["best_epoch"] or best["val_loss"] != row["best_val_loss"]:
        raise ValueError(f"Selected checkpoint disagrees with {name}")

    weights = {"cp": 0.4, "cf": 0.4, "cl": 0.1, "cd": 0.1}
    score = sum(weight * float(row[k]) / float(row[f"{k}_scale"]) for k, weight in weights.items())
    # Training reduces normalized errors in float32. The report scores denormalized outputs on CPU.
    if not math.isclose(score, float(row["best_val_loss"]), abs_tol=1e-7):
        raise ValueError(f"Validation MAEs do not reproduce the loss in {name}")


def check_report(split: str, scores: list[dict[str, str]], seeds: list[int], names: list[str]) -> None:
    """Rebuild the report, including paired case intervals, in a temporary directory."""
    differences: ErrorArrays = {}
    count = len(names)
    for metric in PAIRED_METRICS:
        filename = f"{split}_{metric}.csv"
        cases = read_csv(filename)
        ids = [row["case"] for row in cases]
        if ids != names:
            raise ValueError(f"Unexpected case count or ordering in {filename}")
        values = np.array([[float(row[f"seed_{s}"]) for row in cases] for s in seeds])
        means = [float(row[f"mean_delta_{metric}"]) for row in cases]
        if not np.allclose(values.mean(axis=0), means, rtol=0, atol=1e-12):
            raise ValueError(f"Incorrect per-case means in {filename}")
        differences[metric] = values

    rows: list[Row] = [dict(score) for score in scores]
    for row in rows:
        row["seed"] = int(row["seed"])
        if split == "val":
            for key in ("far_cp", "far_cf"):
                row[key] = float(row[key])
    with tempfile.TemporaryDirectory() as temp:
        # The report writer checks each seed's mean paired delta against both model scores.
        write_comparison(Path(temp), split, rows, differences, names)
        report = f"{split}.md"
        rebuilt = (Path(temp) / report).read_text(encoding="utf-8")
        if rebuilt != (RESULTS / report).read_text(encoding="utf-8"):
            raise ValueError(f"{report} differs from the report generated from the CSVs")
    print(f"{split} ({count} cases). Negative changes favor self-attention.")
    print("  Metric          CNN         Attention   Change    Cases with lower seed-mean error")
    for key, cnn, attention, change in mean_scores(rows):
        wins = ""
        if key in differences:
            wins = f"{np.count_nonzero(differences[key].mean(axis=0) < 0)} / {count}"
        print(f"  {key:<14}  {cnn:.8f}  {attention:.8f}  {change:>7}   {wins}".rstrip())


def main() -> None:
    """Verify that both splits used the same six validation-selected checkpoints."""
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    if run["seeds"] != [42, 43, 44] or run["variants"] != ["cnn", "self_attention"] or run["epochs"] != 5500:
        raise ValueError("Unexpected seeds, variants or epoch budget for this study")
    if run["counts"] != {"full_train": 720, "full_val": 80, "full_test": 200}:
        raise ValueError("Unexpected study split sizes")
    if run["loss_weights"] != {"cp": 0.4, "cf": 0.4, "coeffs": 0.2}:
        raise ValueError("Unexpected loss weights")
    scales = run["target_scales"]
    if set(scales) != {"cp", "cf", "cl", "cd"} or not all(
        math.isfinite(x) and x > 0 for x in scales.values()
    ):
        raise ValueError("Expected four positive, finite target scales")
    expected = {
        "grid": run["grid"],
        "geometry_stats": run["geometry_stats"],
        "loss": run["loss"],
        "completed_epochs": str(run["epochs"]),
        "training_source_sha256": run["source_sha256"],
        "evaluation_source_sha256": run["source_sha256"],
        "training_data_sha256": run["data_sha256"],
        **{f"{k}_scale": str(v) for k, v in scales.items()},
    }
    val, test = read_csv("val.csv"), read_csv("test.csv")
    fits = [(str(seed), variant) for seed in run["seeds"] for variant in run["variants"]]
    for (seed, variant), val_row, test_row in zip(fits, val, test, strict=True):
        name = f"{variant}_{seed}.csv"
        if any(val_row[k] != test_row[k] for k in ("weights_sha256", "best_epoch", "best_val_loss")):
            raise ValueError(f"Validation and test used different checkpoints for {name}")
        for row in (val_row, test_row):
            if (row["seed"], row["variant"]) != (seed, variant) or any(
                row[k] != v for k, v in expected.items()
            ):
                raise ValueError(f"Model metadata disagrees with run.json for {name}")
        check_history(name, run["epochs"], val_row)
    if (
        len({r["weights_sha256"] for r in val}) != len(fits)
        or val[0]["split_sha256"] == test[0]["split_sha256"]
    ):
        raise ValueError("Repeated model or split fingerprint")
    splits = read_manifest(RESULTS / "splits.json", prepared=True)
    if {k: len(v) for k, v in splits.items()} != run["counts"]:
        raise ValueError("Case counts disagree with run.json")
    if hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest() != run["split_ids_sha256"]:
        raise ValueError("Case IDs or ordering disagree with run.json")
    check_report("val", val, run["seeds"], splits["full_val"])
    check_report("test", test, run["seeds"], splits["full_test"])
    print("Six histories and both reports agree.")
    if source_fingerprint() != run["source_sha256"]:
        print("The current package differs from the archived training source.")


if __name__ == "__main__":
    main()
