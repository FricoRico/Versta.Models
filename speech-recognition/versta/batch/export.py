import json
import shutil
import tempfile

from pathlib import Path
from typing import List, Set

from .typing import CatalogEntry
from ..bundle import __main__ as bundle
from ..export.download import download_model

LINK_PREFIX = "https://models.versta.app/speech-recognition/"


def load_catalog(input_file: Path) -> List[CatalogEntry]:
    """
    Loads the checked-in speech-recognition catalog.

    Args:
        input_file (Path): Catalog with one entry per bundle to export.

    Returns:
        List[CatalogEntry]: The catalog entries.

    Raises:
        FileNotFoundError: When the catalog file does not exist.
    """
    if not input_file.exists():
        raise FileNotFoundError(f"Catalog not found: {input_file}")

    with open(input_file, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _file_name(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def _reject_duplicates(models: List[CatalogEntry]) -> None:
    ids: Set[str] = set()
    bundle_names: Set[str] = set()
    checksum_names: Set[str] = set()

    for entry in models:
        bundle_name = _file_name(entry["bundle"])
        checksum_name = _file_name(entry["checksum"])

        if entry["id"] in ids:
            raise ValueError(f"duplicate catalog id: {entry['id']}")
        if bundle_name in bundle_names:
            raise ValueError(f"duplicate bundle filename: {bundle_name}")
        if checksum_name in checksum_names:
            raise ValueError(f"duplicate checksum filename: {checksum_name}")

        ids.add(entry["id"])
        bundle_names.add(bundle_name)
        checksum_names.add(checksum_name)


def reject_catalog_overwrite(input_file: Path, output_dir: Path) -> None:
    """
    Rejects an output directory whose catalog would overwrite the input catalog.

    Args:
        input_file (Path): Checked-in catalog to export. It must stay read-only.
        output_dir (Path): Directory where the refreshed catalog would be written.

    Raises:
        ValueError: When the refreshed catalog resolves to the input catalog.
    """
    output_catalog = Path(output_dir) / "models.json"
    if output_catalog.resolve() == Path(input_file).resolve():
        raise ValueError(
            "--output_dir would write models.json over --input_file; "
            "choose another directory"
        )


def export_models(
    models: List[CatalogEntry], output_dir: Path, version: str
) -> List[CatalogEntry]:
    """
    Exports every catalog entry as a bundle and refreshes its computed fields.

    Each entry is downloaded and bundled in a fresh temporary directory, then moved
    to its catalogued filename. The output catalog is written only by the caller,
    after every entry succeeded.

    Args:
        models (List[CatalogEntry]): Catalog entries to export.
        output_dir (Path): Directory where the bundles and catalog are written.
        version (str): Deployment version stamped into every bundle and catalog entry.

    Returns:
        List[CatalogEntry]: The refreshed catalog entries.

    Raises:
        ValueError: When two entries share an id, bundle filename or checksum filename.
    """
    _reject_duplicates(models)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models.json").unlink(missing_ok=True)

    for entry in models:
        bundle_name = _file_name(entry["bundle"])
        checksum_name = _file_name(entry["checksum"])

        with tempfile.TemporaryDirectory(prefix=f"versta-{entry['id']}-") as temp:
            temp_dir = Path(temp)
            downloaded = download_model(
                repo_id=entry["base_model"],
                model_type=entry["id"],
                output_dir=temp_dir / "download",
                version=version,
            )
            exported = bundle.main(
                input_dir=downloaded,
                output_dir=temp_dir / "bundle",
                version=version,
            )

            target_bundle = output_dir / bundle_name
            target_checksum = output_dir / checksum_name
            shutil.move(str(exported["bundle"]), str(target_bundle))
            shutil.move(str(exported["checksum"]), str(target_checksum))

        entry["version"] = version
        entry["size"] = target_bundle.stat().st_size
        entry["bundle"] = f"{LINK_PREFIX}{version}/{bundle_name}"
        entry["checksum"] = f"{LINK_PREFIX}{version}/{checksum_name}"

    return models


def save_catalog(models: List[CatalogEntry], output_dir: Path) -> Path:
    """
    Writes the refreshed catalog after every bundle was exported.

    Args:
        models (List[CatalogEntry]): Refreshed catalog entries.
        output_dir (Path): Directory where models.json is written.

    Returns:
        Path: The written catalog path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog_file = output_dir / "models.json"
    with open(catalog_file, "w", encoding="utf-8") as handle:
        json.dump(models, handle, indent=4)
        handle.write("\n")

    return catalog_file
