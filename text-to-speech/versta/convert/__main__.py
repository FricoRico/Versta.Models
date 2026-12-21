"""
Convert the upstream Supertonic 3 ONNX stages to MNN.

    uv run python -m versta.convert --upstream_revision <sha>
"""

import argparse

from argparse import ArgumentParser
from pathlib import Path

from .convert_to_mnn import convert_all


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        prog="versta.convert",
        description="Convert Supertonic 3 upstream ONNX stages to MNN (fp32/fp16/int8).",
    )
    parser.add_argument(
        "--upstream_revision",
        required=True,
        help="Pinned commit sha of Supertone/supertonic-3 (moving refs are rejected).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output/supertonic3"),
        help="Conversion output directory; per-precision subdirs are created.",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path(".cache/supertonic3"),
        help="Hugging Face snapshot cache directory.",
    )
    parser.add_argument(
        "--mnnconvert",
        type=Path,
        default=None,
        help="Explicit MNNConvert binary; defaults to the vendored build.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_all(
        args.upstream_revision, args.output_dir, args.cache_dir, args.mnnconvert
    )


if __name__ == "__main__":
    main()
