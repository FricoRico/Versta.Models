import json

from pathlib import Path
from typing import List, Tuple

from versta.export.definitions import ARCHITECTURE, BASE_MODEL
from versta.export.typing import FolderMetadata

from .typing import BundleMetadata, RootEntry


def load_metadata(pack_dir: Path) -> List[Tuple[Path, FolderMetadata]]:
    """
    Loads every model folder's metadata.json from the pack directory. Folders
    without a metadata.json are ignored.

    Args:
        pack_dir (Path): The pack directory produced by the export module.

    Returns:
        List[Tuple[Path, FolderMetadata]]: (folder path, parsed metadata)
        pairs, in deterministic directory-name order.

    Raises:
        FileNotFoundError: If the pack directory has no model folders.
    """
    folders: List[Tuple[Path, FolderMetadata]] = []
    for folder in sorted(pack_dir.iterdir()):
        metadata_path = folder / "metadata.json"
        if folder.is_dir() and metadata_path.exists():
            with open(metadata_path, "r") as f:
                folders.append((folder, json.load(f)))

    if not folders:
        raise FileNotFoundError(f"Metadata not found in any folder of {pack_dir}")

    return folders


def generate_metadata(
    version: str,
    unique_id: str,
    folders: List[Tuple[Path, FolderMetadata]],
    output_dir: Path,
) -> Path:
    """
    Generates the bundle-level metadata.json: the bundle identity framed by
    the aggregate module/language lists and per-folder root entries
    ({directory, module, languages}), mirroring the v1 bundle layout. The
    detail per folder stays in its own metadata.json inside the tarball.

    Args:
        version (str): Bundle version stamp (from versta/version.txt).
        unique_id (str): Bundle identifier (catalog id, e.g. "paddle-ocr").
        folders (List[Tuple[Path, FolderMetadata]]): The folder metadata.
        output_dir (Path): Where metadata.json is written (bundle work dir).

    Returns:
        Path: The written metadata.json path.
    """
    entries = [
        RootEntry(
            directory=folder.name,
            module=metadata["module"],
            languages=metadata["languages"],
        )
        for folder, metadata in folders
    ]
    modules = sorted({metadata["module"] for _, metadata in folders})
    languages = sorted(
        {
            language
            for _, metadata in folders
            if metadata["module"] == "recognizer"
            for language in metadata["languages"]
        }
    )

    metadata = BundleMetadata(
        version=version,
        id=unique_id,
        architecture=ARCHITECTURE,
        base_model=BASE_MODEL,
        modules=modules,
        languages=languages,
        metadata=entries,
    )

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    return metadata_path
