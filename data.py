"""Read prepared surface arrays. Only the training partition supplies statistics."""

import json
from pathlib import Path

import numpy as np
import torch

from naca import X_GRID

FIELDS = {"airfoil_y": "airfoil_y", "flow_params": "flow", "cp": "cp", "cf": "cf", "coeffs": "coeff"}
SHAPES = {"airfoil_y": (2, 200), "flow_params": (3,), "cp": (2, 200), "cf": (2, 200), "coeffs": (2,)}
DEFAULT_DATA = Path(__file__).parent / "data"


def read_split(folder, split):
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing manifest.json in {folder}. Pass --data with the prepared cases.")
    manifest = json.loads((folder / "manifest.json").read_text())
    groups = [manifest[f"full_{part}"] for part in ("train", "val", "test")]
    if not all(isinstance(group, list) and group for group in groups):
        raise ValueError("Expected three nonempty splits")
    names = [name for group in groups for name in group]
    if len(set(names)) != len(names) or any(Path(name).name != name or not name for name in names):
        raise ValueError("Use unique case names without paths or overlap between splits")
    cases = []
    for name in manifest[f"full_{split}"]:
        with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["cp_x"], X_GRID):
                raise ValueError(f"{name} needs a uniform 200-point chord grid")
            sample = {key: archive[key].astype(np.float32) for key in FIELDS}
        for key, shape in SHAPES.items():
            if sample[key].shape != shape or not np.isfinite(sample[key]).all():
                raise ValueError(f"Bad {key} in {name}, expected finite {shape}")
        cases.append(sample)
    return {key: torch.from_numpy(np.stack([case[key] for case in cases])) for key in FIELDS}


def training_stats(train):
    stats = {"cp_x": X_GRID.tolist()}
    for key, prefix in FIELDS.items():
        values = train[key].numpy().astype(np.float64)
        std = values.std(axis=0)
        stats[f"{prefix}_mean"] = values.mean(axis=0).astype(np.float32).tolist()
        stats[f"{prefix}_std"] = np.where(std < 1e-8, 1, std).astype(np.float32).tolist()
    return stats


def tensors(stats, device="cpu"):
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in stats.items()}


def features(y, flow, stats):
    """Build the same five inputs for a single example or a batch."""
    y = (y - stats["airfoil_y_mean"]) / stats["airfoil_y_std"]
    top, bottom = y.unbind(-2)
    geometry = torch.stack(
        (top, bottom, top - bottom, (top + bottom) / 2, stats["cp_x"].expand_as(top)), dim=-2
    )
    return geometry, (flow - stats["flow_mean"]) / stats["flow_std"]


class Cases(torch.utils.data.Dataset):
    def __init__(self, data, stats, reflect=False):
        self.data = data
        self.stats = stats
        self.reflect = reflect

    def __len__(self):
        return len(self.data["coeffs"])

    def __getitem__(self, index):
        y, flow, cp, cf, coeffs = (self.data[key][index] for key in FIELDS)
        if self.reflect and torch.rand(1).item() < 0.5:
            # Mirror in physical units. Drag and the cosine of incidence keep their signs.
            y, cp, cf = -y.flip(0), cp.flip(0), cf.flip(0)
            flow, coeffs = flow.clone(), coeffs.clone()
            flow[0], coeffs[0] = -flow[0], -coeffs[0]
        geometry, params = features(y, flow, self.stats)
        targets = [
            (value - self.stats[key + "_mean"]) / self.stats[key + "_std"]
            for key, value in (("cp", cp), ("cf", cf), ("coeff", coeffs))
        ]
        return geometry, params, *targets
