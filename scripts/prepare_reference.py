"""Reconstruct the archived case order from a separately prepared AirfRANS dataset."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

from neurafoil.cli import DATA_ERRORS, print_message
from neurafoil.data.io import (
    case_checksum,
    read_case,
    read_cases,
    read_manifest,
    read_manifest_with_checksums,
)
from neurafoil.paths import DEFAULT_DATA
from neurafoil.provenance import data_fingerprint, split_fingerprint

RESULTS = Path(__file__).resolve().parents[1] / "results"


def prepare_reference(data: Path, output: Path, results: Path = RESULTS) -> None:
    """Publish a new copy only if all three splits match the completed study."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} already exists. Choose a new directory.")
    original = data / "manifest.json"
    groups, hashes = read_manifest_with_checksums(original, prepared=True)
    reference = read_manifest(results / "splits.json", prepared=True)
    if set().union(*groups.values()) != set().union(*reference.values()):
        raise ValueError("The prepared case IDs differ from the reference study")

    plan = json.loads((results / "run.json").read_bytes())
    # Preserve the input's source description. Only the partition changes.
    metadata = json.loads(original.read_bytes()).get("preprocessing", {})
    if not isinstance(metadata, dict):
        raise TypeError("Invalid preprocessing metadata")
    metadata["validation_seed"] = plan["preprocessing"]["validation_seed"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "reference"
        staging.mkdir()
        for names in reference.values():
            for name in names:
                path = staging / f"{name}.npz"
                shutil.copyfile(data / path.name, path)
                if hashes and case_checksum(read_case(path)) != hashes[name]:
                    raise ValueError(f"Prepared case checksum mismatch for {name}")

        # The original run predates per-case hashes in the manifest. Check that
        # exact format against the recorded array digests before publishing.
        (staging / "manifest.json").write_text(
            json.dumps({**reference, "preprocessing": metadata}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        train, val = read_cases(staging, "train"), read_cases(staging, "val")
        if data_fingerprint(staging, train, val) != plan["data_sha256"]:
            raise ValueError("Training or validation arrays differ from the reference study")
        with (results / "test.csv").open(encoding="utf-8", newline="") as stream:
            expected = {row["split_sha256"] for row in csv.DictReader(stream)}
        if {split_fingerprint(reference["full_test"], read_cases(staging, "test"))} != expected:
            raise ValueError("Test arrays differ from the reference study")
        staging.rename(output)


def main() -> None:
    """Rebuild the data for scoring archived weights, separate from a new study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Prepared dataset")
    parser.add_argument("--out", type=Path, default=Path("data/reference"), help="New directory")
    args = parser.parse_args()
    try:
        prepare_reference(args.data, args.out)
    except DATA_ERRORS as exc:
        parser.error(str(exc))
    print_message(f"Matched all reference data fingerprints. Wrote {args.out}")


if __name__ == "__main__":
    main()
