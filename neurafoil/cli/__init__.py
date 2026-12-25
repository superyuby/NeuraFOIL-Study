"""Shared CLI checks. Command module docstrings supply argparse help text."""

from pathlib import Path

# Convert expected input failures to CLI errors and retain tracebacks for other exceptions.
INPUT_ERRORS = (OSError, ValueError)


def check_output(path: Path, *suffixes: str) -> None:
    """Reject unsupported suffixes, existing outputs and blocked paths before computation."""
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
