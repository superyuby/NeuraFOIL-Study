"""Shared encoder selection for training, prediction and the paired study."""

import argparse


def add_variant_arguments(parser: argparse.ArgumentParser, *, paired: bool = False) -> None:
    """Default to the CNN for individual commands and both encoders for the study."""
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
    # Distinguish an explicit CNN choice from the paired default.
    parser.set_defaults(attention=None, paired_by_default=paired)


def selected_variants(args: argparse.Namespace) -> tuple[bool, ...]:
    """Return attention flags in evaluation order, with the CNN first when paired."""
    if args.attention is not None:
        return (args.attention,)
    if args.both or args.paired_by_default:
        return (False, True)
    return (False,)
