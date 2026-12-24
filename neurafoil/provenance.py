"""Portable identity for paired fits, including uncommitted package edits.

"Provenance" means where something comes from. For each trained model we store which code, which
data and which settings produced it. This lets us prove that two models were trained in the same
way.

The main tool is a hash (SHA-256): a short fingerprint of any amount of data. The same content
always gives the same fingerprint. If anything changes, the fingerprint changes too.
"""

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from .data.io import SHAPES, read_manifest, read_manifest_with_checksums

# The folder with the source code of this package.
PACKAGE_DIR = Path(__file__).resolve().parent
# The name of the current loss. Models trained with another loss are rejected.
LOSS_NAME = "median_scaled_mae_v1"
# The coefficient head averages lift and drag, giving each half its weight.
LOSS_WEIGHTS = {"cp": 0.4, "cf": 0.4, "coeffs": 0.2}


class Recipe(TypedDict):
    """Settings shared across encoders and seeds, saved as a plain checkpoint dictionary.

    A TypedDict is a normal dictionary with a fixed list of keys and types.

    Attributes:
        source_sha256: Fingerprint of the source code.
        data_sha256: Fingerprint of the training and validation data.
        loss: Name of the loss we minimize.
        loss_weights: How much each quantity counts in the loss.
        epochs: How often to go through all training cases.
        batch: Airfoils per update of the weights.
        device: Where the training runs: cpu, cuda or mps.
        learning_rate: Step size at the start.
        weight_decay: How strongly weights are pulled towards zero.
        minimum_learning_rate: Step size at the end.
        numpy: Version of NumPy. Results can differ slightly between versions.
        torch: Version of PyTorch.
    """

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
    """Identify Python sources with the same digest across checkout paths and line endings.

    The whole text of every file counts, including comments and docstrings. So even editing a
    comment changes the fingerprint, and a study that is still running can then only be resumed
    with the original files.

    Args:
        package: The folder with the source code.

    Returns:
        The fingerprint as 64 hexadecimal characters.
    """
    digest = hashlib.sha256()
    # Go through the files in a fixed order, because the order affects the fingerprint.
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        name = path.relative_to(package).as_posix()
        # Add the file name and then its content. The zero byte marks the end of each part, so
        # that text cannot move from one part to the next without being noticed.
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode("utf-8") + b"\0")
    return digest.hexdigest()


def validate_seeds(seeds: Sequence[int]) -> None:
    """Keep distinct runs within the 32 bits used to initialize the CPU generator.

    A seed is the starting number of the random generator. The same seed always gives the same
    "random" numbers. Using a seed twice would only repeat the same training.

    Args:
        seeds: The seeds to check.

    Raises:
        ValueError: If the list is empty, a seed is repeated, or a seed is out of range.
    """
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Provide seeds between 0 and 4294967295")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use each seed once")


def read_study_plan(path: Path) -> dict[str, Any] | None:
    """Read run.json and validate its seeds. Standalone weights can have no plan."""
    try:
        settings = json.loads(path.read_bytes())
        if not isinstance(settings, dict) or not isinstance(settings.get("seeds"), list):
            raise TypeError("Expected a list of seeds")
        validate_seeds(settings["seeds"])
    except FileNotFoundError as exc:
        if path.is_symlink():
            raise ValueError(f"Invalid study plan {path}. Broken symlink") from exc
        return None
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid study plan {path}. {exc}") from exc
    return settings


def validate_distinct_inputs(**splits: Mapping[str, ArrayLike]) -> None:
    """Catch renamed copies even in older datasets without per-case checksums.

    If a test case were also in the training data, the model could simply remember the answer and
    its score would look too good. So compare the actual shape and flow of all cases, not just
    their names.

    Args:
        **splits: The cases of each split, for example train=... and val=...

    Raises:
        ValueError: If the same airfoil and flow appear twice.
    """
    seen: dict[bytes, str] = {}
    for split, cases in splits.items():
        # These three arrays together describe an airfoil and its flow.
        inputs = [np.asarray(cases[key], dtype="<f4") for key in ("airfoil_y", "flow_params", "x_le")]
        for index, row in enumerate(zip(*inputs, strict=True)):
            # Adding zero makes +0 and -0 identical here without changing the saved arrays.
            identity = b"".join((value + np.float32(0)).tobytes() for value in row)
            label = f"{split}[{index}]"
            if identity in seen:
                raise ValueError(f"Duplicate geometry and flow in {seen[identity]} and {label}")
            seen[identity] = label


def data_fingerprint(folder: Path, train: Mapping[str, ArrayLike], val: Mapping[str, ArrayLike]) -> str:
    """Hash case lists and validated float32 arrays without reading the test targets.

    This proves which data a model was trained with. It covers all case names, but the array
    contents of only the training and validation cases.

    Args:
        folder: The folder with the prepared cases, for its manifest.
        train: The training cases.
        val: The validation cases.

    Returns:
        The fingerprint as 64 hexadecimal characters.
    """
    # Leave out the checksums in the manifest. Older datasets have none, and the same arrays must
    # give the same fingerprint.
    manifest = read_manifest(folder / "manifest.json", prepared=True)
    return _data_fingerprint(manifest, train, val)


def matches_data_fingerprint(
    expected: str, folder: Path, train: Mapping[str, ArrayLike], val: Mapping[str, ArrayLike]
) -> bool:
    """When scoring, also accept older checkpoints that included the manifest checksums."""
    manifest, checksums = read_manifest_with_checksums(folder / "manifest.json", prepared=True)
    if expected == _data_fingerprint(manifest, train, val):
        return True
    return bool(checksums) and expected == _data_fingerprint(manifest, train, val, checksums)


def _data_fingerprint(
    manifest: dict[str, list[str]],
    train: Mapping[str, ArrayLike],
    val: Mapping[str, ArrayLike],
    checksums: dict[str, str] | None = None,
) -> str:
    validate_distinct_inputs(train=train, val=val)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    if checksums:
        digest.update(json.dumps(checksums, sort_keys=True).encode())
    for split in (train, val):
        for key in (*SHAPES, "station_grid", "x_le"):
            digest.update(np.asarray(split[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def split_fingerprint(names: list[str], cases: Mapping[str, ArrayLike]) -> str:
    """Identify the ordered cases actually scored, including held-out targets only at evaluation.

    Args:
        names: The case names in order.
        cases: The arrays of these cases.

    Returns:
        The fingerprint as 64 hexadecimal characters.
    """
    digest = hashlib.sha256(json.dumps(names).encode())
    for key in (*SHAPES, "station_grid", "x_le"):
        digest.update(np.asarray(cases[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def check_test_split(report: Path, fingerprint: str) -> None:
    """Compare with the published test data even if someone regenerated the case checksums."""
    if report.is_file():
        with report.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("split_sha256") and row["split_sha256"] != fingerprint:
                    raise ValueError(f"Existing report differs. The test cases do not match {report}")


def training_recipe(
    *, data_sha256: str, epochs: int, batch: int, device: str, learning_rate: float
) -> Recipe:
    """Use one source of truth for preflight, optimizer setup and checkpoint compatibility.

    "Preflight" is the check that runs before a long training. It builds the recipe with this same
    function, so the two can be compared directly.

    Args:
        data_sha256: The result of data_fingerprint.
        epochs: How often to go through all training cases.
        batch: Airfoils per update of the weights.
        device: Where the training runs: cpu, cuda or mps.
        learning_rate: Step size at the start.

    Returns:
        The full recipe, including the fixed settings and the library versions.
    """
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
