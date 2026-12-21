"""
Generate/merge the `supertonic3` entry of the voice-model feed.

    uv run python -m versta.feed --version v2.0.0 --bundle <tarball>
"""

import argparse

from argparse import ArgumentParser
from pathlib import Path

from .feed import merge_feed


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        prog="versta.feed",
        description="Merge the supertonic3 entry into the voice-model feed.",
    )
    parser.add_argument(
        "--feed",
        type=Path,
        default=Path("models.json"),
        help="Path of the checked-in voice-model feed JSON.",
    )
    parser.add_argument("--version", required=True, help="Bundle version, e.g. v2.0.0.")
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="The published tarball (size is measured from the file).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_feed(args.feed, args.version, args.bundle.stat().st_size)


if __name__ == "__main__":
    main()
