import re

from argparse import ArgumentTypeError
from pathlib import Path

_VERSION_PATTERN = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+$")

with open(Path(__file__).parent / ".." / "version.txt", "r") as _version_file:
    VERSION = _version_file.read().strip()


def parse_version(value: str) -> str:
    """
    Parses and validates a deployment version of the form ``vX.Y.Z``.

    Args:
        value (str): The version string supplied on the command line.

    Returns:
        str: The validated version string.

    Raises:
        ArgumentTypeError: When the value is not of the form ``vX.Y.Z``.
    """
    if not _VERSION_PATTERN.fullmatch(value):
        raise ArgumentTypeError(f"expected a version of the form vX.Y.Z, got '{value}'")
    return value
