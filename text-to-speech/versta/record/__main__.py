"""
Append the shipped bundle to the checked-in conversion ledger.

    uv run python -m versta.record --converted <dir> --bundle <tarball> --version v2.0.0
"""

import argparse

from argparse import ArgumentParser
from pathlib import Path

from .record_ledger import MODULE_ROOT, record
from ..ledger import ledger_path


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        prog="versta.record",
        description="Append the shipped bundle to the checked-in conversion ledger.",
    )
    parser.add_argument(
        "--converted",
        type=Path,
        required=True,
        help="Conversion output dir (from `convert`, with verify's JSON report).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="The tarball produced by `bundle`.",
    )
    parser.add_argument("--version", required=True, help="Bundle version, e.g. v2.0.0.")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ledger_path(MODULE_ROOT),
        help="Ledger document; defaults to the checked-in evals/ledger file.",
    )
    parser.add_argument(
        "--override_reason",
        default=None,
        help="Non-empty reason, required when the verification gate failed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record(args.converted, args.bundle, args.version, args.ledger, args.override_reason)


if __name__ == "__main__":
    main()
