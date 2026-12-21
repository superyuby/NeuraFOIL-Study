"""Command-line entry points for the NeuraFOIL study."""

from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

# NumPy and PyTorch report invalid archives and incompatible checkpoints differently.
DATA_ERRORS = (OSError, TypeError, ValueError, KeyError, BadZipFile, EOFError)
MODEL_ERRORS = (*DATA_ERRORS, RuntimeError, UnpicklingError)


def check_output(path: Path, *suffixes: str) -> None:
    """Reject output conflicts before loading data or running a model."""
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{path} must end in {' or '.join(suffixes)}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new output path.")
    for parent in path.parents:
        if parent.is_dir():
            break
        if parent.exists() or parent.is_symlink():
            raise NotADirectoryError(f"{parent} is not a directory")


def print_message(message: str) -> None:
    """Keep Unicode filenames printable even on a redirected legacy console."""
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="backslashreplace").decode("ascii"))
