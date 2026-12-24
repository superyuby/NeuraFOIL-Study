"""Command-line entry points for the NeuraFOIL study.

CLI means command-line interface: the commands you type in a terminal. Each file in this folder is
one command, except variants.py, which holds options shared by several commands.

All commands work the same way. Read the options, check them, do the work, and show expected
problems as one short message instead of a long Python error.

The first docstring of each command file is also the text shown by --help.
"""

from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

# The kinds of error we expect from bad input files. Anything else is a bug in our code, so we let
# it show its full error.
#
# NumPy and PyTorch report invalid archives and incompatible checkpoints differently.
DATA_ERRORS = (OSError, TypeError, ValueError, KeyError, BadZipFile, EOFError)
MODEL_ERRORS = (*DATA_ERRORS, RuntimeError, UnpicklingError)


def check_output(path: Path, *suffixes: str) -> None:
    """Reject output conflicts before loading data or running a model.

    It would be frustrating to wait for a long calculation and then find out that the result
    cannot be saved. So check this first.

    Args:
        path: The file we want to create.
        *suffixes: The allowed file endings, for example ".png".

    Raises:
        FileExistsError: If the file already exists.
        NotADirectoryError: If a file is in the place of a needed folder.
        ValueError: If the ending is not allowed.
    """
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{path} must end in {' or '.join(suffixes)}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new output path.")
    # Go up through the parent folders until one exists. If a file is in the way, we could not
    # create the folder.
    for parent in path.parents:
        if parent.is_dir():
            break
        if parent.exists() or parent.is_symlink():
            raise NotADirectoryError(f"{parent} is not a directory")


def print_message(message: str) -> None:
    """Keep Unicode filenames printable even on a redirected legacy console.

    Some older terminals cannot show characters such as α. Print its character code instead of
    crashing.

    Args:
        message: The text to print.
    """
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="backslashreplace").decode("ascii"))
