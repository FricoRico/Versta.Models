import json

from pathlib import Path

from .typing import FolderMetadata


def write_folder_metadata(folder: Path, metadata: FolderMetadata) -> Path:
    """
    Writes a model folder's self-contained `metadata.json` (module, languages
    and produced inference/vocab files with priorities). Each folder owns its
    own metadata, so partial re-runs (`--models`) rewrite only their folder.

    Args:
        folder (Path): The model folder inside the pack directory.
        metadata (FolderMetadata): The folder metadata to write.

    Returns:
        Path: The written metadata.json path.
    """
    metadata_path = folder / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    return metadata_path
