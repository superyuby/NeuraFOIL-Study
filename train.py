"""Fit the same network with mean or attention pooling under a fixed training recipe."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DEFAULT_DATA, Cases, read_split, tensors, training_stats
from model import AirfoilCpNet


def objective(outputs, targets, stats):
    """Keep the original multi-task loss identical in both branches."""
    cp, cf, coeffs = outputs
    true_cp, true_cf, true_coeffs = targets
    relative = (cp - true_cp).flatten(1).norm(dim=1) / (true_cp.flatten(1).norm(dim=1) + 1e-8)
    gradient = F.l1_loss(cp.diff(dim=-1), true_cp.diff(dim=-1))
    # Approximate lift consistency in physical units on the uniform grid.
    pressure = cp * stats["cp_std"] + stats["cp_mean"]
    lift = coeffs[:, 0] * stats["coeff_std"][0] + stats["coeff_mean"][0]
    consistency = F.mse_loss((pressure[:, 1] - pressure[:, 0]).mean(dim=1), lift)
    return (
        relative.mean()
        + 0.05 * gradient
        + 0.3 * F.l1_loss(cf, true_cf)
        + 0.5 * F.mse_loss(coeffs, true_coeffs)
        + 0.05 * consistency
    )


def epoch(model, loader, stats, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            geometry, flow, *targets = [value.to(device) for value in batch]
            if training:
                optimizer.zero_grad()
            loss = objective(model(geometry, flow), targets, stats)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(geometry)
    return total / len(loader.dataset)


def fit(train, val, stats, *, attention, seed, epochs, batch, device, output):
    """Reset the RNG for each paired run. Test cases never enter this function."""
    torch.manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch)
    config = {"attention": "pool" if attention else "none"}
    model = AirfoilCpNet(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    on_device = tensors(stats, device)
    best = math.inf
    for step in range(1, epochs + 1):
        train_loss = epoch(model, train_loader, on_device, device, optimizer)
        val_loss = epoch(model, val_loader, on_device, device)
        scheduler.step()
        if not math.isfinite(train_loss + val_loss):
            raise RuntimeError(f"Non-finite loss at epoch {step}")
        if val_loss < best:
            best = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_kwargs": config,
                    "stats": stats,
                    "seed": seed,
                    "epoch": step,
                    "val_loss": best,
                },
                output,
            )
        if step == 1 or step % 10 == 0 or step == epochs:
            print(
                f"{output.name} {step}/{epochs} train={train_loss:.5f} val={val_loss:.5f} best={best:.5f}",
                flush=True,
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attention", action=argparse.BooleanOptionalAction, default=False)
    mode.add_argument("--both", action="store_true", help="Train a matched pair for each seed")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch) < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use positive epochs and batch size, and distinct seeds")
    variants = [False, True] if args.both else [args.attention]
    jobs = [
        (seed, use, args.out / f"{'attention' if use else 'mean'}_{seed}.pt")
        for seed in args.seeds
        for use in variants
    ]
    if any(path.exists() for _, _, path in jobs):
        parser.error("A requested model already exists. Choose a new --out directory.")
    train = read_split(args.data, "train")
    val = read_split(args.data, "val")
    stats = training_stats(train)
    cpu_stats = tensors(stats)
    train_set = Cases(train, cpu_stats, reflect=True)
    val_set = Cases(val, cpu_stats)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed, attention, path in jobs:
        fit(
            train_set,
            val_set,
            stats,
            attention=attention,
            seed=seed,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            output=path,
        )


if __name__ == "__main__":
    main()
