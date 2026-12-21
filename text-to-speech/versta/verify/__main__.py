"""
Seeded numerics verification of MNN conversions against the ONNX reference.

    uv run python -m versta.verify --snapshot <dir> --converted <dir> --upstream_revision <sha>
"""

import argparse
import json
import sys

from argparse import ArgumentParser
from pathlib import Path

from .verify_numerics import verify
from ..sources import UPSTREAM_REPO
from ..typing import UpstreamRecord


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        prog="versta.verify",
        description="Seeded numerics verification of MNN conversions vs the ONNX reference.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="Local upstream snapshot (from the convert step).",
    )
    parser.add_argument(
        "--converted",
        type=Path,
        required=True,
        help="Conversion output dir containing <precision>/<stage>.mnn.",
    )
    parser.add_argument(
        "--upstream_revision",
        required=True,
        help="Pinned commit sha of Supertone/supertonic-3 used by convert.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Probe-input seed; recorded in the verification report.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="JSON report output path."
    )
    parser.add_argument(
        "--dim",
        action="append",
        default=[],
        help="Dynamic dim override, e.g. --dim T=162 (repeatable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dim_overrides = dict(pair.split("=", 1) for pair in args.dim)
    record_path = Path(args.converted) / "conversion-record.json"
    with open(record_path, encoding="utf-8") as handle:
        record = json.load(handle)
    report = verify(
        args.snapshot,
        args.converted,
        UpstreamRecord(repo=UPSTREAM_REPO, revision=args.upstream_revision),
        record["toolchain"],
        args.seed,
        args.output,
        {name: int(value) for name, value in dim_overrides.items()},
    )
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
