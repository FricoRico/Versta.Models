import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

from .metadata import generate_metadata, load_metadata, verify_pack


def sha256_file(path: Path) -> str:
    """
    Computes the hex SHA256 of a file, streaming in 1 MiB chunks.

    Args:
        path (Path): File to hash.

    Returns:
        str: The lowercase hex digest.
    """
    digest = sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_pack(
    version: str, unique_id: str, input_dir: Path, output_file: Path
) -> Path:
    """
    Loads and verifies a converted OCR pack, writes the bundle-level
    metadata.json in a temporary work directory, and archives every model
    folder plus that metadata into a single .tar.gz file.

    Args:
        version (str): Bundle version stamp (from versta/version.txt).
        unique_id (str): Bundle identifier (catalog id, e.g. "paddle-ocr").
        input_dir (Path): Pack directory produced by the export module.
        output_file (Path): Path for the output .tar.gz file.

    Returns:
        Path: The written archive path.

    Raises:
        FileNotFoundError: If the pack is incomplete or a listed file is
            missing.
    """
    folders = load_metadata(input_dir)
    files = verify_pack(input_dir, folders)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work_dir:
        metadata_path = generate_metadata(version, unique_id, folders, Path(work_dir))
        return bundle_files(
            [*files, (metadata_path, "metadata.json")],
            output_file,
        )


def bundle_files(files: List[tuple[Path, str]], output_file: Path) -> Path:
    """
    Bundles the specified files into a single .tar.gz file, preserving the
    pack's folder layout via the given archive names.

    Args:
        files (List[tuple[Path, str]]): (file path, archive name) pairs.
        output_file (Path): Path for the output .tar.gz file.

    Returns:
        Path: The written archive path.
    """
    print(f"Bundling files into {output_file}")

    with tarfile.open(output_file, "w:gz") as tar:
        for file, arcname in sorted(files, key=lambda f: f[1]):
            tar.add(file, arcname=arcname)

    return output_file


def create_checksum(file_path: Path) -> Path:
    """
    Computes the SHA-256 checksum of a file and writes it next to it.

    Args:
        file_path (Path): Path to the file for which the checksum is computed.

    Returns:
        Path: The written checksum file path.
    """
    checksum_filename = file_path.with_suffix(".sha256")

    with open(checksum_filename, "w") as f:
        f.write(sha256_file(file_path))

    return checksum_filename
