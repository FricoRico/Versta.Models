"""Bundle assembly, lint and reproducibility (NEU-68 / OpenRAIL obligations)."""

import hashlib
import json
import os
import sys
import tarfile

from pathlib import Path

import pytest

from versta import sources
from versta.bundle import build_bundle
from versta.bundle.__main__ import main
from versta.bundle.build_bundle import bundle, lint_bundle, write_tarball
from versta.config import REQUIRED_BUNDLE_FILES
from versta.metadata import build_bundle_metadata, write_metadata
from versta.sources import BUNDLE_ID
from versta.typing import MODEL_STAGES

STYLE_NAMES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]

EXPECTED_TARBALL_NAMES = sorted(
    ["metadata.json"]
    + [f"{BUNDLE_ID}/{stage}.mnn" for stage in MODEL_STAGES]
    + [
        f"{BUNDLE_ID}/{name}"
        for name in ("tts.json", "unicode_indexer.json", "LICENSE", "README.md")
    ]
    + [f"{BUNDLE_ID}/metadata.json"]
    + [f"{BUNDLE_ID}/voice_styles/{name}.json" for name in STYLE_NAMES]
)


def _fake_converted(tmp_path: Path, name: str = "converted") -> Path:
    """A minimal but complete conversion output tree."""
    converted = tmp_path / name
    for stage in MODEL_STAGES:
        stage_dir = converted / "int8"
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / f"{stage}.mnn").write_bytes(b"mnn-weights-" + stage.encode())
    for relative in ("tts.json", "unicode_indexer.json", "LICENSE"):
        target = converted / "passthrough" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(("content-of-" + relative).encode())
    for name in STYLE_NAMES:
        target = converted / "passthrough" / "voice_styles" / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"{}")
    record = {
        "converted_at": "2026-10-15T00:00:00+00:00",
        "upstream": {"repo": "Supertone/supertonic-3", "revision": "deadbeef"},
        "toolchain": {"mnn_commit": "d407447e", "mnn_tag": "3.6.1", "python": "3.12"},
        "artifacts": [],
    }
    (converted / "conversion-record.json").write_text(json.dumps(record))
    return converted


def _staged_bundle(tmp_path: Path) -> Path:
    """A complete staged bundle: assemble + README + both manifests."""
    converted = _fake_converted(tmp_path)
    staging = tmp_path / "staging"
    build_bundle.assemble_bundle_dir(converted, staging)
    record = json.loads((converted / "conversion-record.json").read_text())
    model_root = staging / BUNDLE_ID
    build_bundle.write_readme(model_root, record)
    write_metadata(model_root, "v2.0.0")
    with open(staging / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(build_bundle_metadata("v2.0.0"), handle, indent=2)
    return staging


def test_full_bundle_contains_every_required_file(tmp_path):
    tarball, checksum = bundle(_fake_converted(tmp_path), tmp_path / "out", "v2.0.0")
    assert checksum.exists()
    with tarfile.open(tarball) as tar:
        names = sorted(tar.getnames())
    assert names == EXPECTED_TARBALL_NAMES
    assert names == sorted(REQUIRED_BUNDLE_FILES)
    with tarfile.open(tarball) as tar:
        readme = tar.extractfile(f"{BUNDLE_ID}/README.md").read().decode()
        root_manifest = json.loads(tar.extractfile("metadata.json").read().decode())
        model_manifest = json.loads(
            tar.extractfile(f"{BUNDLE_ID}/metadata.json").read().decode()
        )
    assert "Open RAIL-M" in readme and "deadbeef" in readme
    languages = list(sources.LANGUAGES)
    assert root_manifest == {
        "id": BUNDLE_ID,
        "version": "v2.0.0",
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
    assert len(languages) == 31
    assert model_manifest["id"] == BUNDLE_ID
    assert model_manifest["languages"] == languages
    with tarfile.open(tarball) as tar:
        present = set(tar.getnames())
    for referenced in model_manifest["files"]["inference"]["models"].values():
        assert f"{BUNDLE_ID}/{referenced}" in present


def test_bundle_is_byte_reproducible(tmp_path):
    converted = _fake_converted(tmp_path)
    first, _ = bundle(converted, tmp_path / "a", "v2.0.0")
    second, _ = bundle(converted, tmp_path / "b", "v2.0.0")
    assert first.read_bytes() == second.read_bytes()


def test_bundle_keeps_the_documented_output_layout_alive(tmp_path):
    """README invocation: --converted output/supertonic3 --output_dir output.

    Regression: the staging dir once aliased the converted dir, so the
    bundler destroyed the conversion tree before copying from it.
    """
    output = tmp_path / "output"
    converted = _fake_converted(output, name="supertonic3")
    tarball, _ = bundle(converted, output, "v2.0.0")
    assert tarball.exists()
    assert (converted / "int8" / "vocoder.mnn").exists()
    assert (converted / "conversion-record.json").exists()


def test_bundle_refuses_staging_alias(tmp_path):
    converted = _fake_converted(tmp_path, name="supertonic3-bundle-staging")
    with pytest.raises(ValueError, match="aliases the staging dir"):
        bundle(converted, tmp_path, "v2.0.0")
    assert (converted / "int8" / "vocoder.mnn").exists()


def test_lint_accepts_a_complete_bundle(tmp_path):
    assert lint_bundle(_staged_bundle(tmp_path)) == []


@pytest.mark.parametrize(
    "relative",
    [
        f"{BUNDLE_ID}/LICENSE",
        f"{BUNDLE_ID}/README.md",
        f"{BUNDLE_ID}/vocoder.mnn",
        "metadata.json",
    ],
)
def test_lint_fails_closed_on_missing_file(tmp_path, relative):
    staging = _staged_bundle(tmp_path)
    (staging / relative).unlink()
    assert any(relative in violation for violation in lint_bundle(staging))


def test_assemble_fails_fast_on_missing_stage(tmp_path):
    converted = _fake_converted(tmp_path)
    (converted / "int8" / "vocoder.mnn").unlink()
    with pytest.raises(FileNotFoundError):
        build_bundle.assemble_bundle_dir(converted, tmp_path / "staging")


def test_tarball_enforces_size_cap(tmp_path, monkeypatch):
    staging = tmp_path / "st"
    staging.mkdir()
    # Incompressible bytes so gzip cannot shrink the tarball under the cap.
    (staging / "big.bin").write_bytes(os.urandom(4096))
    monkeypatch.setattr(build_bundle, "BUNDLE_SIZE_CAP_BYTES", 1024)
    with pytest.raises(RuntimeError, match="120 MB int8 cap"):
        write_tarball(staging, tmp_path / "out")


def test_cli_stamps_the_injected_version_into_both_manifests(tmp_path, monkeypatch):
    """The deploy passes the release tag, never the checked-in version.txt."""
    output = tmp_path / "export"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versta.bundle",
            "--converted",
            str(_fake_converted(tmp_path)),
            "--output_dir",
            str(output),
            "--version",
            "v9.9.9",
        ],
    )

    main()

    tarball = output / "supertonic3-bundle.tar.gz"
    with tarfile.open(tarball) as tar:
        versions = {
            name: json.loads(tar.extractfile(name).read())["version"]
            for name in ("metadata.json", "supertonic3/metadata.json")
        }
    assert versions == {
        "metadata.json": "v9.9.9",
        "supertonic3/metadata.json": "v9.9.9",
    }
    # The publish script accepts only a bare digest in the sidecar.
    sidecar = output / "supertonic3-bundle.tar.sha256"
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    assert sidecar.read_text(encoding="utf-8").strip() == digest


def test_bundle_with_lint_violations_is_never_produced(tmp_path, monkeypatch):
    monkeypatch.setattr(build_bundle, "write_readme", lambda staging, record: None)

    with pytest.raises(RuntimeError, match="bundle lint failed.*README.md"):
        bundle(_fake_converted(tmp_path), tmp_path / "out", "v9.9.9")

    assert list((tmp_path / "out").glob("*.tar.*")) == []


def test_oversize_bundle_fails_the_build_without_a_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(build_bundle, "BUNDLE_SIZE_CAP_BYTES", 1)

    with pytest.raises(RuntimeError, match="120 MB int8 cap"):
        bundle(_fake_converted(tmp_path), tmp_path / "out", "v9.9.9")

    assert list((tmp_path / "out").glob("*.sha256")) == []
