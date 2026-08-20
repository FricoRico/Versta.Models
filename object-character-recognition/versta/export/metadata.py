import json

from pathlib import Path
from typing import List, Optional, cast

from .definitions import ARCHITECTURE, BASE_MODEL
from .typing import FileMetadata, FileRole, PackMetadata


def file_entry(
    path: Path,
    role: FileRole,
    priority: int,
    script: Optional[str] = None,
) -> FileMetadata:
    """
    Builds a metadata entry for a produced pack file.

    Args:
        path (Path): The produced file inside the pack directory.
        role (FileRole): The file's role in the OCR pipeline.
        priority (int): Selection priority within the role (1 = preferred).
        script (Optional[str]): Script slot for recognizers and keys
            ("latin"/"cj").

    Returns:
        FileMetadata: The metadata entry.
    """
    entry = FileMetadata(
        name=path.name,
        role=role,
        priority=priority,
    )
    if script is not None:
        entry["script"] = script
    return entry


def write_metadata(version: str, pack_dir: Path, entries: List[FileMetadata]) -> Path:
    """
    Writes the pack metadata (`metadata.json`) listing every file the app
    downloads, with roles and priorities. This is the per-pack counterpart of
    the per-language-pair metadata.json in the translation module; the bundle
    step later consumes it into the bundle-level metadata.json.

    Entries produced by this run replace same-named entries already in the
    metadata, so partial re-runs (`--models`) keep the rest of the pack
    intact.

    Args:
        version (str): Pack version stamp (from versta/version.txt).
        pack_dir (Path): The pack output directory.
        entries (List[FileMetadata]): Metadata entries for the produced files.

    Returns:
        Path: The written metadata path.
    """
    metadata_path = pack_dir / "metadata.json"
    merged: List[FileMetadata] = []
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            merged = cast(PackMetadata, json.load(f))["metadata"]
    for entry in entries:
        merged = [e for e in merged if e["name"] != entry["name"]] + [entry]

    metadata = PackMetadata(
        version=version,
        architecture=ARCHITECTURE,
        base_model=BASE_MODEL,
        metadata=merged,
    )
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    return metadata_path
