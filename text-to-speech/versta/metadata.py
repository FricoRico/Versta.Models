"""
Writers for the two-level bundle manifests (STT layout).

The tarball root holds one `metadata.json` shaped like
`SpeechRecognitionBundleMetadata`: the bundle id, version, the union of
languages, the module kinds and a `metadata` array pointing at each model
directory. Each model directory (`supertonic3/`) holds its own
`metadata.json`, pinned by the app-side parser `VoiceModelMetadata` /
`VoiceInferenceFilesMetadata` (NEU-68 / NEU-70 workstream): the model id
and languages, a four-key `models` map plus the `tts.json` engine config,
the unicode indexer as tokenizer, and the ten voice-style files. All model
paths are relative to that directory. App deserializers run
`ignoreUnknownKeys = true`, but these writers intentionally emit exactly
the contract keys and nothing else.
"""

import json

from pathlib import Path
from typing import Dict

from .sources import BUNDLE_ID, LANGUAGES, PASSTHROUGH_FILES, VOICE_STYLE_FILES
from .typing import MODEL_STAGES, BundleMetadata

BASE_MODEL = "Supertone/supertonic-3"
ARCHITECTURES = ["Supertonic3"]

TTS_CONFIG = PASSTHROUGH_FILES["onnx/tts.json"]  # "tts.json"
UNICODE_INDEXER = PASSTHROUGH_FILES["onnx/unicode_indexer.json"]


def build_metadata(version: str) -> Dict:
    """
    Builds the per-model `metadata.json` payload for the `supertonic3/` directory.

    Args:
        version (str): Bundle version, e.g. "v2.0.0" (from versta/version.txt).

    Returns:
        dict: Contract-shaped model metadata payload.
    """
    return {
        "id": BUNDLE_ID,
        "version": version,
        "base_model": BASE_MODEL,
        "languages": list(LANGUAGES),
        "architectures": ARCHITECTURES,
        "files": {
            "inference": {
                "models": {stage: f"{stage}.mnn" for stage in MODEL_STAGES},
                "config": TTS_CONFIG,
            },
            "tokenizer": {"unicode_indexer": UNICODE_INDEXER},
            "voices": [
                VOICE_STYLE_FILES[f"voice_styles/{name}.json"]
                for name in ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]
            ],
        },
    }


def build_bundle_metadata(version: str) -> BundleMetadata:
    """
    Builds the root bundle `metadata.json` (two-level STT layout).

    Args:
        version (str): Bundle version, e.g. "v2.0.0" (from versta/version.txt).

    Returns:
        BundleMetadata: Root manifest pointing at the `supertonic3/` model
            directory.
    """
    languages = list(LANGUAGES)
    return {
        "id": BUNDLE_ID,
        "version": version,
        "languages": languages,
        "modules": ["synthesis"],
        "metadata": [
            {
                "directory": BUNDLE_ID,
                "languages": languages,
                "module": "synthesis",
            }
        ],
    }


def write_metadata(output_dir: Path, version: str) -> Path:
    """
    Writes the per-model metadata.json into its bundle model directory.

    Args:
        output_dir (Path): Model root directory (e.g. staging/supertonic3) the
            app's relative paths resolve against.
        version (str): Bundle version.

    Returns:
        Path: The written metadata.json path.
    """
    metadata_file = output_dir / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as handle:
        json.dump(build_metadata(version), handle, indent=2, sort_keys=False)
        handle.write("\n")
    return metadata_file
