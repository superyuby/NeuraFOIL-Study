"""Default paths relative to the working directory for both scripts and installed commands.

Every file name is decided here, so the code that saves a model and the code that loads it can
never disagree about where it is.
"""

from pathlib import Path

# The folder that contains the neurafoil package. __file__ is this file, parents[0] is neurafoil/
# and parents[1] is the folder above it.
REPO_ROOT = Path(__file__).resolve().parents[1]
# These two are relative on purpose. They are looked up from the folder you run the command in,
# not from the folder where the package is installed.
DEFAULT_DATA = Path("data") / "chebyshev-v2"
DEFAULT_WEIGHTS = Path("runs") / "self-attention"


def variant_name(attention: bool) -> str:
    """Turn the on/off attention switch into the name used in files and tables.

    Args:
        attention: True for the model with self-attention, False for the plain CNN.

    Returns:
        "self_attention" or "cnn".
    """
    return "self_attention" if attention else "cnn"


def checkpoint_path(folder: Path, *, attention: bool, seed: int) -> Path:
    """Build the file name of one trained model, for example cnn_42.pt.

    A checkpoint is a file with the trained weights of a model. The name contains the variant and
    the seed, because we train every variant once per seed.

    Args:
        folder: The folder with the trained models.
        attention: Which variant, see variant_name.
        seed: The random seed the model was trained with.

    Returns:
        The path of the file. The file does not have to exist yet.
    """
    return folder / f"{variant_name(attention)}_{seed}.pt"
