"""Predict lift, drag, pressure and wall friction from a NACA profile or a prepared case."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import features, tensors
from model import AirfoilCpNet
from naca import X_GRID, generate_naca_sample

WEIGHTS = Path(__file__).parent / "weights"


def load_model(folder=WEIGHTS, *, attention=False, seed=42):
    name = "attention" if attention else "mean"
    path = Path(folder) / f"{name}_{seed}.pt"
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    config = checkpoint["model_kwargs"]
    expected = "pool" if attention else "none"
    if config["attention"] != expected or checkpoint["seed"] != seed:
        raise ValueError(f"{path} does not match the requested variant or seed")
    model = AirfoilCpNet(**config)
    model.load_state_dict(checkpoint["model"])
    stats = checkpoint["stats"]
    if not np.array_equal(stats["cp_x"], X_GRID):
        raise ValueError(f"Incompatible chord grid in {path}")
    return model.eval(), tensors(stats)


@torch.inference_mode()
def predict(model, stats, airfoil_y, flow_params):
    """Return physical outputs and normalized pooling weights for a batch of profiles."""
    y = torch.as_tensor(airfoil_y, dtype=torch.float32)
    flow = torch.as_tensor(flow_params, dtype=torch.float32)
    if y.ndim != 3 or y.shape[1:] != (2, 200) or flow.shape != (len(y), 3):
        raise ValueError("Expected airfoil_y [B,2,200] and flow_params [B,3]")
    if not torch.isfinite(y).all() or not torch.isfinite(flow).all():
        raise ValueError("Geometry and flow must be finite")
    cp, cf, coeff, weights = model(*features(y, flow, stats), return_weights=True)
    return {
        "cp": cp * stats["cp_std"] + stats["cp_mean"],
        "cf": cf * stats["cf_std"] + stats["cf_mean"],
        "coeffs": coeff * stats["coeff_std"] + stats["coeff_mean"],
        "weights": weights,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attention", action=argparse.BooleanOptionalAction, default=False)
    mode.add_argument("--both", action="store_true", help="Compare two independently fitted networks")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--naca", default="2412")
    source.add_argument("--input", type=Path, help="NPZ with airfoil_y, cp_x and flow_params")
    parser.add_argument("--aoa", type=float, help="NACA angle in degrees, default 5")
    parser.add_argument("--re", type=float, help="NACA Reynolds number, default 3000000")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, help="Write surface fields and weights to NPZ")
    parser.add_argument("--plot", type=Path, help="Write a figure using optional Matplotlib")
    args = parser.parse_args(argv)
    if args.input:
        if args.aoa is not None or args.re is not None:
            parser.error("--input already contains the flow conditions")
        with np.load(args.input, allow_pickle=False) as archive:
            sample = {key: archive[key] for key in ("cp_x", "airfoil_y", "flow_params")}
        if not np.array_equal(sample["cp_x"], X_GRID):
            parser.error("Expected 200 uniformly spaced chord positions")
        title = args.input.stem
    else:
        angle = 5.0 if args.aoa is None else args.aoa
        re = 3e6 if args.re is None else args.re
        if not np.isfinite([angle, re]).all() or re <= 0:
            parser.error("Use a finite angle and positive Reynolds number")
        sample = generate_naca_sample(args.naca, X_GRID, angle, re)
        title = f"NACA {args.naca}   ·   α = {angle:g}°   ·   Re = {re:g}"
    print(title)
    results = {}
    for use in [False, True] if args.both else [args.attention]:
        model, stats = load_model(args.weights, attention=use, seed=args.seed)
        out = predict(model, stats, sample["airfoil_y"][None], sample["flow_params"][None])
        name = "attention" if use else "mean"
        results[name] = {key: value[0].numpy() for key, value in out.items()}
        cl, cd = results[name]["coeffs"]
        print(f"{name:10} Cl={cl:.6f}  Cd={cd:.7f}")
    if args.save:
        arrays = {f"{name}_{k}": v for name, result in results.items() for k, v in result.items()}
        args.save.parent.mkdir(exist_ok=True, parents=True)
        with args.save.open("xb") as file:
            np.savez_compressed(file, **sample, **arrays)
    if args.plot:
        from plot import plot_prediction

        plot_prediction(title, sample, results, args.plot)


if __name__ == "__main__":
    main()
