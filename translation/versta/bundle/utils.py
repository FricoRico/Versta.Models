from argparse import ArgumentTypeError
from shutil import rmtree, copy2
from pathlib import Path
from typing import List

from ..schema import ValidationError, validate_version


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
    try:
        validate_version(value)
    except ValidationError as error:
        raise ArgumentTypeError(str(error)) from error
    return value


def copy_folder(src: Path, dest: Path) -> None:
    """
    Copies the contents of the source directory to the destination directory.

    Args:
        src (Path): Source directory path.
        dest (Path): Destination directory
    """
    if src.exists() and src.is_dir():
        dest = dest / src.name
        dest.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            dest_item = dest / item.name
            if item.is_dir():
                copy_folder(item, dest)
            else:
                copy2(item, dest_item)


def copy_folders(src_dirs: List[Path], dest: Path) -> None:
    """
    Copies the contents of multiple source directories to the destination directory.

    Args:
        src_dirs (List[Path]): List of source directory paths.
        dest (Path): Destination directory
    """
    for src in src_dirs:
        copy_folder(src, dest)


def remove_folder(dir: Path) -> None:
    """
    Removes the specified directory and all its contents.

    Args:
        dir (Path): Directory path to be removed.
    """
    if dir.exists() and dir.is_dir():
        rmtree(dir)
