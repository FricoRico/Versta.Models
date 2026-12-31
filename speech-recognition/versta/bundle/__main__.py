import json
import os

from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import TypedDict

from .bundle_tar import bundle_files, create_checksum
from .metadata import generate_bundle_metadata
from .utils import copy_contents, remove_folder
from ..version import VERSION


class Output(TypedDict):
    bundle: Path
    checksum: Path


def bundle_id(model_id: str) -> str:
    """
    Builds the bundle id for a TinyASR model.

    The full model id is kept so that models sharing a first segment (the four
    ``en-*`` models) keep distinct ids and archive names.

    Args:
        model_id (str): TinyASR model id, e.g. ``fr-de``.

    Returns:
        str: The bundle id, e.g. ``tinyasr.fr-de``.
    """
    return f"tinyasr.{model_id}"


def parse_args() -> Namespace:
    parser = ArgumentParser(
        os.path.basename(__file__),
        description="""Bundle a previously downloaded TinyASR model into a single tarball file.
        The tarball is directly deployable to the Versta application for speech recognition.
        The model should first have been downloaded using the 'export' module.
        """,
    )

    parser.add_argument(
        "--input_dir",
        type=Path,
        help="Directory containing the downloaded model, VAD model and metadata.json. "
        "The model id is read from metadata.json.",
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Provide an output directory for the bundle and configuration file.",
    )

    parser.add_argument(
        "--keep_intermediates",
        action="store_true",
        default=False,
        help="Whether to remove intermediate files created during the bundling process."
        "This will default to False if not specified.",
    )

    parser.add_argument(
        "--keep_input",
        action="store_true",
        default=False,
        help="Whether to remove the input directory after bundling."
        "This will default to False if not specified.",
    )

    parsed_args = parser.parse_args()
    return parsed_args


def main(
    input_dir: Path,
    output_dir: Path,
    keep_intermediates: bool = False,
    keep_input: bool = False,
    version: str = VERSION,
) -> Output:
    """
    Bundles a previously exported TinyASR model directory into a tarball plus checksum.

    Args:
        input_dir (Path): Directory produced by ``versta.export``.
        output_dir (Path): Directory where the bundle and checksum are written.
        keep_intermediates (bool): Keep the staging directory when True.
        keep_input (bool): Keep the input directory when True.
        version (str): Version stamped into the bundle metadata. Defaults to the module
            ``version.txt`` value; the deploy batch injects the release tag.

    Returns:
        Output: The bundle and checksum paths.

    Raises:
        ValueError: When ``input_dir`` is inside the staging directory.
    """

    # Step 1: Load the per-model metadata written by the export module. The model id is
    # read from this file, so the bundle step does not need it passed in explicitly.
    metadata_path = input_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}.")

    with open(metadata_path, "r", encoding="utf-8") as handle:
        model_metadata = json.load(handle)

    model_id = model_metadata.get("id") or input_dir.name
    name = bundle_id(model_id)

    intermediates_dir = output_dir / "intermediates"

    # Bundling writes into the staging directory, so never accept an input inside
    # it. Check the supplied path too: a symlink inside the staging directory can
    # resolve outside it.
    supplied_input = Path(input_dir).absolute()
    resolved_input = Path(input_dir).resolve()
    if supplied_input.is_relative_to(
        intermediates_dir.absolute()
    ) or resolved_input.is_relative_to(intermediates_dir.resolve()):
        raise ValueError(
            f"--input_dir {input_dir} is inside the staging directory "
            f"{intermediates_dir}; choose another --input_dir or --output_dir"
        )

    # A kept-intermediates run from another model may still be on disk. Do not clear
    # it: archive only this run's metadata and model directory so it cannot leak into
    # this bundle.
    intermediates_dir.mkdir(parents=True, exist_ok=True)

    # Step 2: Copy the model contents into a subfolder named after the model id, so the
    # tarball layout matches the ``directory`` referenced by the bundle metadata.
    copy_contents(input_dir, intermediates_dir / model_id)

    # Step 3: Generate the bundle-level metadata (SpeechRecognitionBundleMetadata schema).
    # Languages are taken automatically from the bundled model metadata.
    metadata_file = generate_bundle_metadata(
        name, model_metadata, intermediates_dir, directory=model_id, version=version
    )

    # Step 4: Bundle this run's output into a single .tar.gz file
    output_archive = output_dir / f"{name}-bundle.tar.gz"

    bundle_file = bundle_files(
        [metadata_file, intermediates_dir / model_id], output_archive
    )
    checksum_file = create_checksum(bundle_file)
    # Step 5: Remove intermediate files if specified
    if not keep_intermediates:
        remove_folder(intermediates_dir)
        print("Intermediates files cleaned.")

    # Step 6: Remove input directories if specified
    if not keep_input:
        remove_folder(input_dir)
        print("Input directories removed.")

    return Output(
        bundle=bundle_file,
        checksum=checksum_file,
    )


if __name__ == "__main__":
    args = parse_args()
    main(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        keep_intermediates=args.keep_intermediates,
        keep_input=args.keep_input,
    )
