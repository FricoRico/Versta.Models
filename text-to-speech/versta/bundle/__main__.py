"""
Assemble and lint the shippable `supertonic3-bundle.tar.gz`.

    uv run python -m versta.bundle --converted <dir> --version v2.0.0
"""

import argparse

from argparse import ArgumentParser
from pathlib import Path

from .build_bundle import bundle


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        prog="versta.bundle",
        description="Build the shippable supertonic3 bundle tarball + sha256.",
    )
    parser.add_argument(
        "--converted",
        type=Path,
        required=True,
        help="Conversion output dir (from `convert`).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory the tarball and .sha256 are written to.",
    )
    parser.add_argument("--version", required=True, help="Bundle version, e.g. v2.0.0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle(args.converted, args.output_dir, args.version)


if __name__ == "__main__":
    main()
