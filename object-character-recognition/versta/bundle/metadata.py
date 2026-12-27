import json

from pathlib import Path
from typing import List, Tuple

from versta.export.definitions import (
    ARCHITECTURE,
    BASE_MODEL,
    MODELS,
    SLOT_LANGUAGES,
    folder_name,
)
from versta.export.typing import FolderMetadata

from .typing import BundleMetadata, RootEntry


def load_metadata(pack_dir: Path) -> List[Tuple[Path, FolderMetadata]]:
    """
    Loads every expected model folder's metadata.json from the pack directory.
    A folder is identified by its model's pack name, so leftovers beside the
    model folders are ignored.

    Args:
        pack_dir (Path): The pack directory produced by the export module.

    Returns:
        List[Tuple[Path, FolderMetadata]]: (folder path, parsed metadata)
        pairs, in deterministic directory-name order.

    Raises:
        FileNotFoundError: If any model folder has no metadata.json.
        ValueError: If a recognizer folder's languages differ from the
            current lane table.
    """
    specs = {folder_name(spec): spec for spec in MODELS}
    names = sorted(specs)
    missing = [
        name for name in names if not (pack_dir / name / "metadata.json").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Pack is incomplete in {pack_dir}; missing metadata.json for: "
            + ", ".join(missing)
        )

    folders: List[Tuple[Path, FolderMetadata]] = []
    for name in names:
        with open(pack_dir / name / "metadata.json", "r") as f:
            metadata: FolderMetadata = json.load(f)
        spec = specs[name]
        if spec["kind"] == "recognizer":
            expected = SLOT_LANGUAGES[spec["script"]]
            if sorted(metadata["languages"]) != sorted(expected):
                raise ValueError(
                    f"Stale metadata in {pack_dir / name}: languages no longer "
                    f"match the {spec['script']} lane; re-export {spec['stem']}"
                )
        folders.append((pack_dir / name, metadata))
    return folders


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
