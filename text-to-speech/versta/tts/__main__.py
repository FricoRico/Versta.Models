"""
CLI dispatcher for the Supertonic 3 pipeline.

    uv run python -m versta.tts convert --upstream_revision <sha>
    uv run python -m versta.tts verify --snapshot <dir> --converted <dir> --upstream_revision <sha>
    uv run python -m versta.tts bundle --converted <dir> --version v2.0.0
    uv run python -m versta.tts record --converted <dir> --bundle <tarball> --version v2.0.0
    uv run python -m versta.tts feed --version v2.0.0 --bundle <tarball>
"""

import sys

from . import build_bundle, convert_to_mnn, feed, record_ledger, verify_numerics

COMMANDS = {
    "convert": convert_to_mnn.main,
    "verify": verify_numerics.main,
    "bundle": build_bundle.main,
    "record": record_ledger.main,
    "feed": feed.main,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(
            f"usage: python -m versta.tts <{'|'.join(COMMANDS)}> [args]",
            file=sys.stderr,
        )
        sys.exit(2)
    command = sys.argv[1]
    sys.argv = [f"versta.tts {command}", *sys.argv[2:]]
    COMMANDS[command]()


if __name__ == "__main__":
    main()
