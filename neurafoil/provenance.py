"""Portable identity for paired fits, including uncommitted package edits."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike

from .data.io import SHAPES, read_manifest_with_checksums

PACKAGE_DIR = Path(__file__).resolve().parent
LOSS_NAME = "median_scaled_mae_v1"
# The coefficient head averages lift and drag, giving each half its weight.
LOSS_WEIGHTS = {"cp": 0.4, "cf": 0.4, "coeffs": 0.2}


class Recipe(TypedDict):
    """Settings shared across encoders and seeds, saved as a plain checkpoint dictionary."""

    source_sha256: str
    data_sha256: str
    loss: str
    loss_weights: dict[str, float]
    epochs: int
    batch: int
    device: str
    learning_rate: float
    weight_decay: float
    minimum_learning_rate: float
    numpy: str
    torch: str


def source_fingerprint(package: Path = PACKAGE_DIR) -> str:
    """Identify Python sources with the same digest across checkout paths and line endings."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        name = path.relative_to(package).as_posix()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode("utf-8") + b"\0")
    return digest.hexdigest()


def validate_seeds(seeds: Sequence[int]) -> None:
    """Keep distinct runs within the 32 bits used to initialize the CPU generator."""
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Provide seeds between 0 and 4294967295")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use each seed once")


def validate_distinct_inputs(**splits: Mapping[str, ArrayLike]) -> None:
    """Catch renamed copies even in older datasets without per-case checksums."""
    seen: dict[bytes, str] = {}
    for split, cases in splits.items():
        inputs = [np.asarray(cases[key], dtype="<f4") for key in ("airfoil_y", "flow_params", "x_le")]
        for index, row in enumerate(zip(*inputs, strict=True)):
            identity = b"".join(value.tobytes() for value in row)
            label = f"{split}[{index}]"
            if identity in seen:
                raise ValueError(f"Duplicate geometry and flow in {seen[identity]} and {label}")
            seen[identity] = label


def data_fingerprint(folder: Path, train: Mapping[str, ArrayLike], val: Mapping[str, ArrayLike]) -> str:
    """Hash case lists and validated float32 arrays without reading the test targets."""
    validate_distinct_inputs(train=train, val=val)
    manifest, hashes = read_manifest_with_checksums(folder / "manifest.json", prepared=True)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    if hashes:
        digest.update(json.dumps(hashes, sort_keys=True).encode())
    for split in (train, val):
        for key in (*SHAPES, "cp_x", "x_le"):
            digest.update(np.asarray(split[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def split_fingerprint(names: list[str], cases: Mapping[str, ArrayLike]) -> str:
    """Identify the ordered cases actually scored, including held-out targets only at evaluation."""
    digest = hashlib.sha256(json.dumps(names).encode())
    for key in (*SHAPES, "cp_x", "x_le"):
        digest.update(np.asarray(cases[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def training_recipe(
    *, data_sha256: str, epochs: int, batch: int, device: str, learning_rate: float
) -> Recipe:
    """Use one source of truth for preflight, optimizer setup and checkpoint compatibility."""
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        # A data-only preflight can run before the training environment is installed.
        torch_version = "unavailable"
    return Recipe(
        source_sha256=source_fingerprint(),
        data_sha256=data_sha256,
        loss=LOSS_NAME,
        loss_weights=LOSS_WEIGHTS.copy(),
        epochs=epochs,
        batch=batch,
        device=device,
        learning_rate=learning_rate,
        weight_decay=5e-4,
        minimum_learning_rate=1e-6,
        numpy=np.__version__,
        torch=torch_version,
    )
