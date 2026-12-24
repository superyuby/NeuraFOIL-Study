"""Convert CFD cases to model inputs and apply optional training augmentation.

This is the last step before the network. It turns a stored case into the five input curves,
scales everything, and sometimes flips an airfoil upside down to get extra training data
("augmentation").
"""

from pathlib import Path

import torch
from torch import Tensor

from .io import read_cases
from .normalization import Stats

# Name -> tensor. A tensor is PyTorch's version of an array.
TensorMap = dict[str, Tensor]
# One training example: geometry, flow, Cp, Cf and the coefficients.
Sample = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


def read_split(folder: Path, split: str) -> TensorMap:
    """Wrap each array in a CPU tensor without copying its contents.

    Args:
        folder: The folder with the prepared cases.
        split: "train", "val" or "test".

    Returns:
        The cases by name, in real units.
    """
    arrays = read_cases(folder, split)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def tensors(stats: Stats, device: str = "cpu") -> TensorMap:
    """Convert checkpoint statistics to float32 on a single device.

    Args:
        stats: The result of training_stats.
        device: Where to put the tensors: cpu, cuda or mps.

    Returns:
        The same values as tensors.
    """
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in stats.items()}


def features(y: Tensor, flow: Tensor, stats: TensorMap, *, x_le: Tensor) -> tuple[Tensor, Tensor]:
    """Build the five features, using physical x/c in the last channel.

    This works for one airfoil and for a whole batch. The "..." below stands for the batch
    dimension, if there is one.

    Args:
        y: Surface heights, [..., 2, 200].
        flow: The flow conditions, [..., 3].
        stats: The averages and scales from training.
        x_le: The nose position of each airfoil.

    Returns:
        The scaled geometry [..., 5, 200] and the scaled flow [..., 3].
    """
    # Standardize the heights: subtract the mean and divide by the spread. Then separate the upper
    # and the lower surface.
    y = (y - stats["airfoil_y_mean"]) / stats["airfoil_y_std"]
    top, bottom = y.unbind(-2)
    # Compute the real x positions: x_le + (1 - x_le) * xi, written in another order. This gives
    # the network the position of each station, which it could not know otherwise.
    x = stats["station_grid"].expand_as(top)
    x = x + x_le.unsqueeze(-1) * (1 - x)
    # The five channels are upper height, lower height, difference (thickness), average (camber)
    # and position.
    geometry = torch.stack((top, bottom, top - bottom, (top + bottom) / 2, x), dim=-2)
    return geometry, (flow - stats["flow_mean"]) / stats["flow_std"]


class Cases(torch.utils.data.Dataset[Sample]):
    """Serve normalized geometry, flow and three targets with optional random reflection.

    PyTorch's DataLoader only needs two things from this class: how many cases there are (__len__)
    and how to get case number i (__getitem__).

    Args:
        data: The cases in real units.
        stats: The averages and scales from training.
        reflect: Flip about half of the airfoils upside down. Only used for training.

    Raises:
        ValueError: If data and stats have different stations.
    """

    def __init__(self, data: TensorMap, stats: TensorMap, reflect: bool = False) -> None:
        if not torch.equal(data["station_grid"], stats["station_grid"]):
            raise ValueError("Dataset and training statistics have different chord grids")
        self.data = data
        self.stats = stats
        self.reflect = reflect

    def __len__(self) -> int:
        """Return the number of airfoils."""
        return len(self.data["coeffs"])

    def __getitem__(self, index: int) -> Sample:
        """Prepare one airfoil for the network.

        Args:
            index: The number of the case.

        Returns:
            Geometry [5, 200], flow [3], Cp [2, 200], Cf [2, 200] and coefficients [2], all
            scaled.
        """
        y = self.data["airfoil_y"][index]
        flow = self.data["flow_params"][index]
        cp, cf = self.data["cp"][index], self.data["cf"][index]
        coeffs = self.data["coeffs"][index]
        # Flip a coin. An airfoil upside down in mirrored flow has mirrored results. That is exact
        # physics, so we get new training examples without running new simulations.
        if self.reflect and torch.rand(1).item() < 0.5:
            # flip(0) swaps the upper and lower surface. The heights also change sign.
            #
            # Mirror in physical units. Drag and the cosine of incidence keep their signs.
            y, cp, cf = -y.flip(0), cp.flip(0), cf.flip(0)
            # Copy before changing a value in place. Otherwise we would damage the stored data,
            # and the case would be wrong in the next epoch.
            flow, coeffs = flow.clone(), coeffs.clone()
            # The sine of the angle and the lift change sign.
            flow[0], coeffs[0] = -flow[0], -coeffs[0]
        x_le = self.data["x_le"][index]
        geometry, params = features(y, flow, self.stats, x_le=x_le)
        # Scale the targets: subtract the median and divide by the typical error.
        targets = [
            (value - self.stats[key + "_median"]) / self.stats[key + "_scale"]
            for key, value in (("cp", cp), ("cf", cf), ("coeff", coeffs))
        ]
        return geometry, params, targets[0], targets[1], targets[2]
