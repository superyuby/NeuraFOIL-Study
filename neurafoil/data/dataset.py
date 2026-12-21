"""Convert CFD cases to model inputs and apply optional training augmentation."""

from pathlib import Path

import torch
from torch import Tensor

from .io import read_cases
from .normalization import Stats

TensorMap = dict[str, Tensor]
Sample = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


def read_split(folder: Path, split: str) -> TensorMap:
    """Wrap each array in a CPU tensor without copying its contents."""
    arrays = read_cases(folder, split)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def tensors(stats: Stats, device: str = "cpu") -> TensorMap:
    """Convert checkpoint statistics to float32 on a single device."""
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in stats.items()}


def features(y: Tensor, flow: Tensor, stats: TensorMap, *, x_le: Tensor) -> tuple[Tensor, Tensor]:
    """Build the five features, using physical x/c in the last channel."""
    y = (y - stats["airfoil_y_mean"]) / stats["airfoil_y_std"]
    top, bottom = y.unbind(-2)
    x = stats["cp_x"].expand_as(top)
    x = x + x_le.unsqueeze(-1) * (1 - x)
    geometry = torch.stack((top, bottom, top - bottom, (top + bottom) / 2, x), dim=-2)
    return geometry, (flow - stats["flow_mean"]) / stats["flow_std"]


class Cases(torch.utils.data.Dataset[Sample]):
    """Serve normalized geometry, flow and three targets with optional random reflection."""

    def __init__(self, data: TensorMap, stats: TensorMap, reflect: bool = False) -> None:
        if not torch.equal(data["cp_x"], stats["cp_x"]):
            raise ValueError("Dataset and training statistics have different chord grids")
        self.data = data
        self.stats = stats
        self.reflect = reflect

    def __len__(self) -> int:
        return len(self.data["coeffs"])

    def __getitem__(self, index: int) -> Sample:
        y = self.data["airfoil_y"][index]
        flow = self.data["flow_params"][index]
        cp, cf = self.data["cp"][index], self.data["cf"][index]
        coeffs = self.data["coeffs"][index]
        if self.reflect and torch.rand(1).item() < 0.5:
            # Mirror in physical units. Drag and the cosine of incidence keep their signs.
            y, cp, cf = -y.flip(0), cp.flip(0), cf.flip(0)
            flow, coeffs = flow.clone(), coeffs.clone()
            flow[0], coeffs[0] = -flow[0], -coeffs[0]
        x_le = self.data["x_le"][index]
        geometry, params = features(y, flow, self.stats, x_le=x_le)
        targets = [
            (value - self.stats[key + "_median"]) / self.stats[key + "_scale"]
            for key, value in (("cp", cp), ("cf", cf), ("coeff", coeffs))
        ]
        return geometry, params, targets[0], targets[1], targets[2]
