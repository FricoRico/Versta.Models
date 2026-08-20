import json

from pathlib import Path
from typing import List

from versta.export.typing import FileMetadata, PackMetadata

from .typing import BundleMetadata


def load_metadata(pack_dir: Path) -> PackMetadata:
    """
    Loads the pack-level metadata.json produced by the export module.

    Args:
        pack_dir (Path): The pack directory containing metadata.json.

    Returns:
        PackMetadata: The parsed pack metadata.

    Raises:
        FileNotFoundError: If metadata.json is missing from the pack dir.
    """
    metadata_path = pack_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found in {pack_dir}")

    with open(metadata_path, "r") as f:
        return json.load(f)


def generate_metadata(
    version: str,
    unique_id: str,
    pack: str,
    entries: List[FileMetadata],
    output_dir: Path,
) -> Path:
    """
    Generates the bundle-level metadata.json: the pack metadata framed by the
    bundle identity ({version, id, pack, metadata: [...]}), mirroring the
    aggregate metadata.json the translation module ships inside its tarballs.

    Args:
        version (str): Bundle version stamp (from versta/version.txt).
        unique_id (str): Bundle identifier (catalog id, e.g. "paddle-ocr").
        pack (str): Pack name from the pack-level metadata.
        entries (List[FileMetadata]): File entries from the pack metadata.
        output_dir (Path): Where metadata.json is written (bundle work dir).

    Returns:
        Path: The written metadata.json path.
    """
    metadata = BundleMetadata(
        version=version,
        id=unique_id,
        pack=pack,
        metadata=entries,
    )

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    return metadata_path
