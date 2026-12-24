"""Shared encoder selection for training, prediction and the paired study.

"Encoder" here means the choice between the plain CNN and the CNN with self-attention.
"""

import argparse


def add_variant_arguments(parser: argparse.ArgumentParser, *, paired: bool = False) -> None:
    """Default to the CNN for individual commands and both encoders for the study.

    This adds the options --self-attention, --no-self-attention and --both to a command.

    Args:
        parser: The command that gets the options.
        paired: Use both models when the user does not choose. True only for the study.
    """
    # Mutually exclusive: you can use only one of these options at a time.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--self-attention",
        "--attention",
        dest="attention",
        action="store_true",
        help="Use the CNN with global self-attention before the prediction heads",
    )
    mode.add_argument(
        "--no-self-attention",
        "--no-attention",
        dest="attention",
        action="store_false",
        help="Use the CNN alone",
    )
    mode.add_argument("--both", action="store_true", help="Use both the CNN and CNN with self-attention")
    # None means that the user did not choose. selected_variants then applies the default.
    parser.set_defaults(attention=None, paired_by_default=paired)


def selected_variants(args: argparse.Namespace) -> tuple[bool, ...]:
    """Always put the unmodified CNN first in a matched comparison.

    Args:
        args: The options after parsing.

    Returns:
        (False,) for the CNN, (True,) for self-attention, or (False, True) for both.
    """
    if args.attention is not None:
        return (args.attention,)
    if args.both or args.paired_by_default:
        return (False, True)
    return (False,)
