"""Build the reference checkpoint archive from the completed fits in results/test.csv."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import torch

from neurafoil.data.normalization import target_scales
from neurafoil.evaluation import _validated_pairs, _weights_fingerprint
from neurafoil.paths import DEFAULT_WEIGHTS
from neurafoil.provenance import Recipe

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NOTICE = ROOT / "docs" / "AirfRANS-NOTICE.txt"
# Limit the release to the normalization fields used by these six fits.
REFERENCE_STATS = {
    "station_grid",
    "x_le_range",
    "airfoil_y_mean",
    "airfoil_y_std",
    "flow_mean",
    "flow_std",
    "cp_median",
    "cp_scale",
    "cf_median",
    "cf_scale",
    "coeff_median",
    "coeff_scale",
}


def reference_archive(weights: Path) -> bytes:
    """Verify the recorded pairs and serialize only the fields needed for inference."""
    run = (RESULTS / "run.json").read_bytes()
    scores = (RESULTS / "test.csv").read_bytes()
    plan = json.loads(run)
    recipe = {key: plan[key] for key in sorted(Recipe.__required_keys__)}
    pairs = _validated_pairs(weights, plan["seeds"], "test")
    fits = ((seed, name, fit) for seed, pair in pairs.items() for name, fit in pair.items())
    rows = csv.DictReader(io.StringIO(scores.decode("utf-8")))
    bundle = io.BytesIO()
    with ZipFile(bundle, "w") as archive:
        archive.writestr(ZipInfo(NOTICE.name), NOTICE.read_bytes())
        archive.writestr(ZipInfo("run.json"), run)
        archive.writestr(ZipInfo("test.csv"), scores)
        for (seed, name, fit), row in zip(fits, rows, strict=True):
            filename = f"{name}_{seed}.pt"
            if (
                (row["split"], row["seed"], row["variant"]) != ("test", str(seed), name)
                or fit.recipe != recipe
                or row["training_source_sha256"] != recipe["source_sha256"]
                or row["training_data_sha256"] != recipe["data_sha256"]
                or fit.stats.keys() != REFERENCE_STATS
                or target_scales(fit.stats) != plan["target_scales"]
                or fit.best_epoch != int(row["best_epoch"])
                or fit.completed_epochs != int(row["completed_epochs"])
                or fit.val_loss != float(row["best_val_loss"])
                or _weights_fingerprint(fit.model) != row["weights_sha256"]
            ):
                raise ValueError(f"{filename} does not match the recorded study")
            checkpoint = {
                "seed": seed,
                "model_kwargs": {"attention": name == "self_attention"},
                "model": fit.model.state_dict(),
                "stats": {key: value.tolist() for key, value in fit.stats.items()},
                "recipe": recipe,
                "epoch": fit.best_epoch,
                "completed_epochs": fit.completed_epochs,
                "val_loss": fit.val_loss,
            }
            data = io.BytesIO()
            torch.save(checkpoint, data)
            archive.writestr(ZipInfo(filename), data.getvalue())
    return bundle.getvalue()


def package_weights(weights: Path, output: Path) -> None:
    """Write a new ZIP and a portable SHA-256 checksum file."""
    checksum = output.with_suffix(output.suffix + ".sha256")
    if checksum.exists() or checksum.is_symlink():
        raise FileExistsError(checksum)
    data = reference_archive(weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(data)
    with checksum.open("x", encoding="utf-8", newline="\n") as note:
        note.write(f"{hashlib.sha256(data).hexdigest()}  {output.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("dist/NeuraFOIL-Weights-v0.5.0.zip"))
    args = parser.parse_args()
    package_weights(args.weights, args.out)
