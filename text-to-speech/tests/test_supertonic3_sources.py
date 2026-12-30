"""Upstream source pins: the download pattern set covers every pinned file."""

import re

from versta import sources
from versta.convert.convert_to_mnn import ALL_UPSTREAM_PATTERNS
from versta.sources import (
    EXPECTED_SHA256,
    LICENSE_UPSTREAM_PATH,
    ONNX_FILES,
    PASSTHROUGH_FILES,
    VOICE_STYLE_FILES,
)


def test_download_patterns_are_upstream_paths():
    upstream_paths = {
        *ONNX_FILES.values(),
        *PASSTHROUGH_FILES,
        *VOICE_STYLE_FILES,
        LICENSE_UPSTREAM_PATH,
    }
    assert set(ALL_UPSTREAM_PATTERNS) == upstream_paths
    assert all(
        path in EXPECTED_SHA256 or path in ONNX_FILES.values()
        for path in upstream_paths
    )


def test_upstream_revision_is_the_validated_full_commit_sha():
    """The deploy converts this pin, and nothing downstream rejects a moving ref."""
    assert re.fullmatch(r"[0-9a-f]{40}", sources.UPSTREAM_REVISION)
    assert sources.UPSTREAM_REVISION == "3cadd1ee6394adea1bd021217a0e650ede09a323"
