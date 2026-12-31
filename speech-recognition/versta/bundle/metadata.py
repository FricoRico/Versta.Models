import json

from pathlib import Path
from typing import Any, Dict

from ..version import VERSION


def generate_bundle_metadata(
    id: str,
    model_metadata: Dict[str, Any],
    output_dir: Path,
    directory: str,
    version: str = VERSION,
) -> Path:
    """
    Generates the bundle-level metadata.json following the SpeechRecognitionBundleMetadata
    schema consumed by the Versta Android application.

    The supported languages are taken directly from the bundled model metadata, so the
    bundle automatically inherits every language the model supports.

    Args:
        id (str): Unique bundle identifier (e.g. "tinyasr.fr-de").
        model_metadata (Dict[str, Any]): Per-model metadata produced by the export module.
        output_dir (Path): Directory where the bundle metadata file will be written.
        directory (str): Subdirectory (within the bundle) holding the model files and its
            per-model metadata, e.g. the model id (e.g. "fr-de").
        version (str): Version stamped into the bundle metadata. Defaults to the module
            ``version.txt`` value; the deploy batch injects the release tag.

    Returns:
        Path: The path to the written bundle metadata file.
    """
    languages = model_metadata.get("languages", [])

    bundle_metadata = {
        "id": id,
        "version": version,
        "languages": languages,
        "modules": ["recognition"],
        "metadata": [
            {
                "directory": directory,
                "languages": languages,
                "module": "recognition",
            }
        ],
    }

    metadata_file = output_dir / "metadata.json"

    with open(metadata_file, "w") as f:
        json.dump(bundle_metadata, f, indent=4)

    return metadata_file
