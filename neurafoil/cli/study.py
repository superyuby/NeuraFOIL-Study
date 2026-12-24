"""Run the Chebyshev study. By default, fit the CNN and CNN with self-attention for each seed."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neurafoil.cli import INPUT_ERRORS, print_message
from neurafoil.cli.variants import add_variant_arguments, selected_variants
from neurafoil.data.io import SHAPES, open_archive, read_cases, read_manifest
from neurafoil.data.normalization import target_scales, training_stats
from neurafoil.paths import DEFAULT_DATA, DEFAULT_WEIGHTS, variant_name
from neurafoil.provenance import data_fingerprint, source_fingerprint, training_recipe, validate_seeds
from neurafoil.report import write_comparison

# The official study uses exactly these numbers of cases and these settings. They are fixed here
# and are not options, so that every run of the study is the same experiment.
EXPECTED_COUNTS = {"full_train": 720, "full_val": 80, "full_test": 200}
EPOCHS = 5500
BATCH = 64
LEARNING_RATE = 2e-4


def check_data(data: Path) -> dict[str, Any]:
    """Check training and validation inputs without loading held-out test cases.

    "Held-out" means kept aside: nobody looks at the test cases until all models are trained.

    Args:
        data: The folder with the prepared cases.

    Returns:
        A summary of the data that becomes part of the study plan.

    Raises:
        FileNotFoundError: If a test case is missing.
        ValueError: If the groups do not have the expected sizes or a file is damaged.
    """
    path = data / "manifest.json"
    manifest = read_manifest(path, prepared=True)
    metadata = json.loads(path.read_bytes()).get("preprocessing", {})
    counts = {key: len(names) for key, names in manifest.items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Expected split sizes {EXPECTED_COUNTS}, found {counts}")

    # Check archive integrity and field names without interpreting any held-out values.
    required = {*SHAPES, "station_grid", "x_le"}
    for name in manifest["full_test"]:
        case = data / f"{name}.npz"
        with open_archive(case) as archive:
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"{case} is missing {', '.join(sorted(missing))}")

    # Reading these two groups also runs all the checks in io.py.
    train, val = read_cases(data, "train"), read_cases(data, "val")
    return {
        "grid": "chebyshev",
        "counts": counts,
        "split_ids_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "data_sha256": data_fingerprint(data, train, val),
        "preprocessing": metadata,
        "coordinates": "nose_to_trailing_edge",
        "target_scales": target_scales(training_stats(train)),
    }


def prepare_output(folder: Path, settings: dict[str, Any], *, resume: bool) -> None:
    """Prevent accidental overwrites or continuation on different cases or settings.

    A new study needs a new folder and writes its plan to run.json. With --resume, the plan in
    that file must be exactly the same as the current one.

    Args:
        folder: The folder of the study.
        settings: The complete plan.
        resume: True to continue an existing study, False to start a new one.

    Raises:
        FileExistsError: If a new study would use an existing folder.
        ValueError: If the plan has changed since the study started.
    """
    path = folder / "run.json"
    if resume:
        if json.loads(path.read_bytes()) != settings:
            raise ValueError(
                "Resume requires the same dataset, encoder selection, seeds, device, source code and software settings"
            )
    else:
        if folder.exists():
            raise FileExistsError(f"{folder} already exists. Use --resume or choose a fresh --out folder.")
        folder.mkdir(parents=True)
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Run one complete experiment or check data without importing PyTorch.

    The steps are: check the data, write down the plan, train all models, then score them on
    validation and on test, and write the reports.

    Args:
        argv: The words typed after the command. None reads them from the terminal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_variant_arguments(parser, paired=True)
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="Prepared dataset (default: %(default)s)"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS, help="Run folder (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--check", action="store_true", help="Verify inputs and print the plan without fitting"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a previous run with identical settings"
    )
    args = parser.parse_args(argv)

    variants = selected_variants(args)
    data = args.data
    output = args.out
    try:
        # Check the data and collect all settings in one plan.
        validate_seeds(args.seeds)
        inputs = check_data(data)
        recipe = training_recipe(
            data_sha256=inputs["data_sha256"],
            epochs=EPOCHS,
            batch=BATCH,
            device=args.device,
            learning_rate=LEARNING_RATE,
        )
        settings = {
            "protocol": "encoder_self_attention_v2",
            "variants": [variant_name(enabled) for enabled in variants],
            "coefficient_pooling": "mean",
            "primary_metrics": ["cp", "cf"],
            **inputs,
            **recipe,
            "geometry_stats": "symmetric",
            "seeds": args.seeds,
        }
        print(json.dumps(settings, indent=2), flush=True)
        # With --check we stop here, before any training.
        if args.check:
            if args.resume:
                prepare_output(output, settings, resume=True)
            return

        if recipe["torch"] == "unavailable":
            parser.error("Training requires PyTorch. Use an environment with the project dependencies.")
        # Import PyTorch code only now, so that --check also works without PyTorch.
        from neurafoil.evaluation import evaluate
        from neurafoil.training import train, validate_device

        # Train every variant for every seed. This is the part that takes a long time.
        validate_device(args.device)
        prepare_output(output, settings, resume=args.resume)
        train(
            data=data,
            output=output,
            seeds=args.seeds,
            variants=variants,
            epochs=EPOCHS,
            batch=BATCH,
            device=args.device,
            learning_rate=LEARNING_RATE,
            save_every=50,
            resume=args.resume,
            expected_recipe=recipe,
        )
        # With only one variant there is nothing to compare.
        if len(variants) == 1:
            print_message(f"Checkpoints saved in {output}. A paired comparison requires both encoders.")
            return
        # Everything is trained. Score the validation cases first and the test cases last.
        manifest = read_manifest(data / "manifest.json", prepared=True)
        for split in ("val", "test"):
            # Long fits keep the imported code in memory even if the checkout changes.
            if source_fingerprint() != recipe["source_sha256"]:
                raise ValueError(
                    "Source changed during training. Restore the original code and use --resume."
                )
            rows, differences = evaluate(data, output, args.seeds, split)
            write_comparison(output, split, rows, differences, manifest[f"full_{split}"])
        print_message(f"Reports saved in {output}")
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
