import os
import shutil

from argparse import ArgumentParser
from pathlib import Path
from typing import List, Tuple, TypedDict

from versta.export.definitions import PACK_NAME
from versta.export.typing import FolderMetadata

from .bundle_tar import bundle_files, create_checksum
from .catalog import update_catalog
from .metadata import generate_metadata, load_metadata


class Output(TypedDict):
    bundle: Path
    checksum: Path


with open(Path(__file__).parent / ".." / "version.txt", "r") as version_file:
    version = version_file.read().strip()


def parse_args():
    parser = ArgumentParser(
        os.path.basename(__file__).replace(".py", ""),
        description="""Bundle a converted OCR pack into a single tarball file.
        The tarball is directly deployable to the Versta application for OCR purposes.
        The pack should first have been produced using the 'export' module.
        Also refreshes the checked-in models.json catalog entry.
        """,
    )

    parser.add_argument(
        "--unique_id",
        type=str,
        default="paddle-ocr",
        help="Provide the unique identifier for the model in the models.json catalog. "
        "Defaults to 'paddle-ocr'.",
    )

    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("output") / PACK_NAME,
        help=f"Provide the pack directory produced by the export module. "
        f"If unspecified, 'output/{PACK_NAME}' is used.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Provide an output directory for the bundle and checksum file. "
        "If unspecified, the bundle will be in the 'output' directory.",
    )

    return parser.parse_args()


def verify_pack(
    pack_dir: Path, folders: List[Tuple[Path, FolderMetadata]]
) -> List[Tuple[Path, str]]:
    """
    Verifies a pack directory against its folder metadata: every listed
    inference and vocab file must exist next to its folder's metadata.json.
    (Per-file sizes and checksums are not tracked; the tarball checksum covers
    integrity end-to-end.)

    Args:
        pack_dir (Path): The pack directory produced by the export module.
        folders (List[Tuple[Path, FolderMetadata]]): The parsed folder
            metadata.

    Returns:
        List[Tuple[Path, str]]: (file path, archive name) pairs to bundle —
        every folder's metadata.json plus all its files.

    Raises:
        FileNotFoundError: If a listed file is missing.
    """
    files: List[Tuple[Path, str]] = []
    for folder, metadata in folders:
        metadata_path = folder / "metadata.json"
        files.append((metadata_path, metadata_path.relative_to(pack_dir).as_posix()))
        for entry in metadata["files"]:
            for name in [entry["inference"], entry.get("vocab")]:
                if not name:
                    continue
                file_path = folder / name
                if not file_path.exists():
                    raise FileNotFoundError(f"Pack file missing: {file_path}")
                arcname = file_path.relative_to(pack_dir).as_posix()
                if (file_path, arcname) not in files:
                    files.append((file_path, arcname))

    return files


def main(
    unique_id: str,
    input_dir: Path,
    output_dir: Path,
) -> Output:
    """
    Bundles a converted OCR pack into a single tarball file + checksum,
    embedding a bundle-level metadata.json (version / id / architecture /
    base_model / modules / languages / per-folder root entries), and
    refreshes the checked-in models.json catalog entry.

    Args:
        unique_id (str): Unique identifier for the bundle in the catalog.
        input_dir (Path): Pack directory produced by the export module.
        output_dir (Path): Directory where the bundle and checksum are saved.

    Returns:
        Output: A dictionary containing the bundle tarball and checksum paths.
    """
    folders = load_metadata(input_dir)
    files = verify_pack(input_dir, folders)

    output_dir.mkdir(parents=True, exist_ok=True)

    work_dir = output_dir / f"{unique_id}-intermediates"
    work_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = generate_metadata(version, unique_id, folders, work_dir)

    bundle_file = bundle_files(
        [*files, (metadata_path, "metadata.json")],
        output_dir / f"{unique_id}-bundle.tar.gz",
    )
    shutil.rmtree(work_dir)

    checksum_file = create_checksum(bundle_file)
    print(f"Checksum written to {checksum_file}")

    catalog_path = update_catalog(unique_id, version, bundle_file, checksum_file)
    print(f"Catalog updated: {catalog_path}")

    return Output(
        bundle=bundle_file,
        checksum=checksum_file,
    )


if __name__ == "__main__":
    args = parse_args()
    main(
        unique_id=args.unique_id,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )
