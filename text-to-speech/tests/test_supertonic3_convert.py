"""Conversion: mnn_uuid determinism, upstream pin checks and the snapshot hand-off."""

import json
import sys

from pathlib import Path

import pytest

from versta.convert import convert_to_mnn
from versta.convert.__main__ import main
from versta.convert.convert_to_mnn import (
    ALL_UPSTREAM_PATTERNS,
    NIL_UUID,
    PinVerificationError,
    canonicalize_mnn_uuid,
    sha256_file,
)
from versta.sources import EXPECTED_SHA256
from versta.typing import MODEL_STAGES, PRECISIONS

REVISION = "a" * 40

# Stands in for the vendored converter: writes a model carrying one random uuid.
FAKE_MNNCONVERT = f"""#!{sys.executable}
import sys

with open(sys.argv[sys.argv.index("--MNNModel") + 1], "wb") as model:
    model.write(b"net eec8803f-7555-43c1-8bbc-818d8a0ce062 weights")
"""


def _fake_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A complete upstream snapshot whose pinned hashes match its files."""
    snapshot = tmp_path / "hub" / "snapshots" / REVISION
    for upstream_path in ALL_UPSTREAM_PATTERNS:
        target = snapshot / upstream_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"content-of-{upstream_path}".encode())
    pins = {path: sha256_file(snapshot / path) for path in EXPECTED_SHA256}

    def fake_download(**kwargs: object) -> str:
        assert kwargs["revision"] == REVISION
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    monkeypatch.setattr(convert_to_mnn, "EXPECTED_SHA256", pins)
    monkeypatch.setattr(convert_to_mnn, "mnn_commit", lambda: "d407447e")
    return snapshot


def _run_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the convert CLI with the fake converter into ``tmp_path/converted``."""
    converter = tmp_path / "MNNConvert"
    converter.write_text(FAKE_MNNCONVERT, encoding="utf-8")
    converter.chmod(0o755)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versta.convert",
            "--upstream_revision",
            REVISION,
            "--output_dir",
            str(tmp_path / "converted"),
            "--cache_dir",
            str(tmp_path / "cache"),
            "--mnnconvert",
            str(converter),
        ],
    )
    main()


def test_convert_prints_the_snapshot_directory_it_used(tmp_path, monkeypatch, capsys):
    """The deploy hands this directory to `versta.verify --snapshot`."""
    snapshot = _fake_upstream(tmp_path, monkeypatch)

    _run_convert(tmp_path, monkeypatch)

    converted = tmp_path / "converted"
    for precision in PRECISIONS:
        for stage in MODEL_STAGES:
            assert NIL_UUID in (converted / precision / f"{stage}.mnn").read_bytes()
    record = json.loads((converted / "conversion-record.json").read_text())
    assert record["upstream"]["revision"] == REVISION
    printed = [
        line.removeprefix("snapshot: ")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("snapshot: ")
    ]
    assert printed == [str(snapshot)]


@pytest.mark.parametrize(
    "upstream_path", ["onnx/tts.json", "LICENSE", "voice_styles/M5.json"]
)
def test_passthrough_hash_mismatch_stops_before_any_conversion(
    tmp_path, monkeypatch, upstream_path
):
    snapshot = _fake_upstream(tmp_path, monkeypatch)
    (snapshot / upstream_path).write_bytes(b"moved upstream content")

    with pytest.raises(PinVerificationError, match=upstream_path):
        _run_convert(tmp_path, monkeypatch)

    converted = tmp_path / "converted"
    assert list(converted.rglob("*.mnn")) == []
    assert not (converted / "conversion-record.json").exists()


def test_canonicalize_replaces_random_uuid(tmp_path):
    model = tmp_path / "stage.mnn"
    head = b"\x00" * 56 + b"$t\x00"
    uuid = b"eec8803f-7555-43c1-8bbc-818d8a0ce062"
    tail = b"\xaa\xbb" * 128
    model.write_bytes(head + uuid + tail)

    canonicalize_mnn_uuid(model)
    assert model.read_bytes() == head + NIL_UUID + tail


def test_canonicalize_is_idempotent(tmp_path):
    model = tmp_path / "stage.mnn"
    payload = b"\x00" * 16 + NIL_UUID + b"\xff" * 64
    model.write_bytes(payload)

    canonicalize_mnn_uuid(model)
    assert model.read_bytes() == payload


def test_canonicalize_fails_closed_without_a_uuid(tmp_path):
    model = tmp_path / "stage.mnn"
    model.write_bytes(b"no uuid here")
    with pytest.raises(RuntimeError, match="mnn_uuid"):
        canonicalize_mnn_uuid(model)


def test_canonicalize_fails_closed_on_duplicate_uuids(tmp_path):
    model = tmp_path / "stage.mnn"
    uuid = b"eec8803f-7555-43c1-8bbc-818d8a0ce062"
    model.write_bytes(uuid + b"\x00" * 8 + uuid)
    with pytest.raises(RuntimeError, match="mnn_uuid"):
        canonicalize_mnn_uuid(model)
