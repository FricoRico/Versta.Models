import json

from pathlib import Path
from typing import List

from .config import UPSTREAM
from ..version import VERSION


def model_languages(model: str) -> List[str]:
    """
    Returns the language codes carried by a TinyASR model.

    Upstream encodes a model's languages in its filename, e.g. ``fr-de``.

    Args:
        model (str): Speech model id, e.g. ``fr-de``.

    Returns:
        List[str]: The upstream language codes, e.g. ``["fr", "de"]``.
    """
    return model.split("-")


def generate_metadata(output_dir: Path, model: str, version: str = VERSION) -> Path:
    """
    Generates the per-model metadata.json describing a TinyASR model, in the format
    expected by the Versta speech-recognition module.

    Args:
        output_dir (Path): Directory where the metadata file will be written.
        model (str): Speech model id, e.g. ``fr-de``.
        version (str): Version stamped into the metadata. Defaults to the module
            ``version.txt`` value; the deploy batch injects the release tag.

    Returns:
        Path: The path to the written metadata file.
    """
    metadata = {
        "id": model,
        "version": version,
        "base_model": UPSTREAM.repo_id,
        "languages": model_languages(model),
        "architectures": ["TinyASR"],
        "files": {
            "inference": {
                "model": f"{model}.tzf",
                "vad": UPSTREAM.vad_filename,
            }
        },
    }

    metadata_file = output_dir / "metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=4)

    return metadata_file
