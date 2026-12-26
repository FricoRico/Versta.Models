import os

from argparse import ArgumentParser, Namespace
from pathlib import Path

from .export import (
    export_models,
    load_catalog,
    reject_catalog_overwrite,
    save_catalog,
)
from ..version import parse_version


def parse_args() -> Namespace:
    parser = ArgumentParser(
        os.path.basename(__file__),
        description="""Batch download and bundle every whisper.cpp (ggml) speech recognition
        model in a catalog, then write the refreshed app-facing catalog. Each bundle is
        renamed and stamped with the deployment version supplied by the caller.
        """,
    )

    parser.add_argument(
        "--version",
        type=parse_version,
        required=True,
        help="Deployment version stamped into the catalog and bundles, of the form vX.Y.Z.",
    )

    parser.add_argument(
        "--input_file",
        type=Path,
        default=Path("models.json"),
        help="Catalog containing the entries to export. It is read-only; the refreshed "
        "catalog is written to --output_dir instead. Defaults to 'models.json'.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output/export"),
        help="Directory where the bundles and refreshed models.json are written.",
    )

    return parser.parse_args()


def main(version: str, input_file: Path, output_dir: Path) -> Path:
    """
    Exports every catalogued speech-recognition bundle at the deployment version.

    Args:
        version (str): Deployment version of the form ``vX.Y.Z``.
        input_file (Path): Checked-in catalog to export. It is never modified.
        output_dir (Path): Directory where the bundles and refreshed catalog are written.

    Returns:
        Path: The written catalog path.

    Raises:
        argparse.ArgumentTypeError: When ``version`` is not of the form ``vX.Y.Z``.
        ValueError: When the refreshed catalog would overwrite the input catalog, or
            when the catalog has duplicate ids or filenames.
    """
    version = parse_version(version)

    reject_catalog_overwrite(input_file, output_dir)
    models = load_catalog(input_file)
    exported = export_models(models, output_dir, version)
    return save_catalog(exported, output_dir)


if __name__ == "__main__":
    args = parse_args()
    main(
        version=args.version,
        input_file=args.input_file,
        output_dir=args.output_dir,
    )
