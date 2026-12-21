"""Default paths relative to the working directory for both scripts and installed commands."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("data") / "chebyshev-v2"
DEFAULT_WEIGHTS = Path("runs") / "self-attention"


def variant_name(attention: bool) -> str:
    """Identify the encoder consistently in files and comparisons."""
    return "self_attention" if attention else "cnn"


def checkpoint_path(folder: Path, *, attention: bool, seed: int) -> Path:
    """Use the same filenames when saving and loading a matched pair."""
    return folder / f"{variant_name(attention)}_{seed}.pt"
