"""Compare matched models on a shared validation or test split in physical units."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from data import DEFAULT_DATA, read_split, tensors, training_stats
from predict import WEIGHTS, load_model, predict


def errors(model, stats, cases):
    results = []
    for y, flow in zip(cases["airfoil_y"].split(32), cases["flow_params"].split(32)):
        results.append(predict(model, stats, y, flow))
    diff = {
        key: (torch.cat([batch[key] for batch in results]) - cases[key]).abs()
        for key in ("cp", "cf", "coeffs")
    }
    cl, cd = diff["coeffs"].double().numpy().T
    high = cases["flow_params"][:, 1].numpy() < np.cos(np.deg2rad(12.5))
    metrics = {
        "cd": cd.mean(),
        "cl": cl.mean(),
        "cp": diff["cp"].double().mean().item(),
        "cf": diff["cf"].double().mean().item(),
        "cd_p95": np.percentile(cd, 95),
    }
    if high.any():
        metrics["cd_high"] = cd[high].mean()
    return metrics, cd


def compare(data, folder, seeds, split):
    reference = tensors(training_stats(read_split(data, "train")))
    cases = read_split(data, split)
    rows, differences = [], []
    for seed in seeds:
        paired = []
        for use in (False, True):
            name = "attention" if use else "mean"
            model, stats = load_model(folder, attention=use, seed=seed)
            if any(not torch.equal(stats[key], val) for key, val in reference.items()):
                raise ValueError(f"{name}/{seed} normalization differs from this training split")
            metrics, cd = errors(model, stats, cases)
            paired.append(cd)
            rows.append({"split": split, "seed": seed, "pool": name, **metrics})
            print(f"{seed} {name:10} Cd MAE={metrics['cd']:.8f}  Cl MAE={metrics['cl']:.6f}")
        differences.append(paired[1] - paired[0])

    # Average within each case before resampling. A seed is not another CFD case.
    by_case = np.mean(differences, axis=0)
    draws = np.random.default_rng(42).choice(by_case, size=(5000, len(by_case)))
    lo, hi = np.percentile(draws.mean(1), [2.5, 97.5])
    print(f"{split} · {len(by_case)} cases · {len(seeds)} seeds")
    print(
        f"Cd MAE difference (attention - mean) {by_case.mean():+.8f}  95% case bootstrap [{lo:+.8f}, {hi:+.8f}]"
    )
    for key in metrics:
        mean, attention = [np.mean([r[key] for r in rows[i::2]]) for i in (0, 1)]
        change = f"{100 * (attention / mean - 1):+.2f}%" if mean > 0 else "n/a"
        print(f"{key:8} {mean:.8f} -> {attention:.8f}  {change}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use each seed once")
    rows = compare(args.data, args.weights, args.seeds, args.split)
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        with args.csv.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
