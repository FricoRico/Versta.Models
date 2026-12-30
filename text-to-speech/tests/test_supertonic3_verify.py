"""Numerics gate: real MNN bindings, and a verify CLI that fails closed."""

import json
import sys

from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pytest

from versta.config import MNN_RUN_CONFIG
from versta.typing import MODEL_STAGES, PRECISIONS, VerificationReport
from versta.verify import verify_numerics
from versta.verify.__main__ import main

REVISION = "a" * 40
TOOLCHAIN = {"mnn_commit": "d407447e", "mnn_tag": "3.6.1", "python": "3.12"}

SAMPLES = 8192
#: A tone over a faint noise floor: noise added to it barely moves SNR and
#: cosine but fills the quiet spectrum, which only the wav metrics notice.
REFERENCE = (
    np.sin(2 * np.pi * 256 * np.arange(SAMPLES) / SAMPLES)
    + 1e-3 * np.random.default_rng(1).standard_normal(SAMPLES)
).astype(np.float32)
NOISE = np.random.default_rng(2).standard_normal(SAMPLES).astype(np.float32)

#: Near-identical (about 77 dB SNR). An exact match would be infinite SNR,
#: which the JSON report rejects.
CLEAN_NOISE = 1e-4

#: Noise amplitude per (precision, stage); everything else stays clean.
Degraded = Dict[Tuple[str, str], float]


class FakeSession:
    """ONNX Runtime session with one float input and the reference output."""

    def __init__(self, path: str, providers: List[str]) -> None:
        pass

    def get_inputs(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name="x", shape=["batch_size"], type="tensor(float)")]

    def get_outputs(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name="y")]

    def run(self, names: None, feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return [REFERENCE.reshape(1, -1)]


def _fake_mnn_outputs(monkeypatch: pytest.MonkeyPatch, degraded: Degraded) -> None:
    """Replaces the MNN run only, so the real metrics and thresholds decide."""

    def run(
        model_path: Path,
        feed: Dict[str, np.ndarray],
        input_names: List[str],
        output_names: List[str],
    ) -> Dict[str, np.ndarray]:
        key = (model_path.parent.name, model_path.stem)
        output = REFERENCE + np.float32(degraded.get(key, CLEAN_NOISE)) * NOISE
        return {output_names[0]: output.reshape(1, -1)}

    monkeypatch.setattr(verify_numerics, "_run_mnn", run)


def _prepare_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Sets up the verify CLI invocation and returns its report path."""
    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "conversion-record.json").write_text(
        json.dumps({"toolchain": TOOLCHAIN}), encoding="utf-8"
    )
    report = converted / "verification.json"
    monkeypatch.setattr("onnxruntime.InferenceSession", FakeSession)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versta.verify",
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--converted",
            str(converted),
            "--upstream_revision",
            REVISION,
            "--output",
            str(report),
        ],
    )
    return report


def _verify(report: Path) -> Tuple[object, VerificationReport]:
    """Exit code and written report of one verify CLI run."""
    with pytest.raises(SystemExit) as exit_info:
        main()
    return exit_info.value.code, json.loads(report.read_text(encoding="utf-8"))


def test_real_mnn_bindings_match_the_vendored_series():
    """Never skipped: without the bindings the deploy's gate cannot run."""
    import MNN

    assert version("MNN").split(".")[:2] == ["3", "6"]
    assert MNN.nn.create_runtime_manager((MNN_RUN_CONFIG,)) is not None


def test_missing_bindings_stop_verification(tmp_path, monkeypatch):
    report = _prepare_verify(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "MNN", None)

    with pytest.raises(RuntimeError, match="MNN python bindings not importable"):
        main()

    assert not report.exists()


def test_passing_gate_exits_zero_and_records_the_run(tmp_path, monkeypatch):
    path = _prepare_verify(tmp_path, monkeypatch)
    _fake_mnn_outputs(monkeypatch, {})

    code, report = _verify(path)

    assert code == 0
    assert report["passed"] is True
    assert report["upstream"]["revision"] == REVISION
    assert report["toolchain"] == TOOLCHAIN
    assert [(row["stage"], row["precision"]) for row in report["metrics"]] == [
        (stage, precision) for stage in MODEL_STAGES for precision in PRECISIONS
    ]


@pytest.mark.parametrize(
    ("precision", "stage", "noise"),
    [
        pytest.param("int8", "text_encoder", 1.0, id="int8-snr"),
        pytest.param("int8", "vocoder", 0.1, id="int8-wav-spectrum"),
        # The same noise passes the int8 thresholds on this stage.
        pytest.param("fp32", "text_encoder", 0.1, id="fp32-control"),
    ],
)
def test_failed_gate_exits_non_zero_with_the_report_written(
    tmp_path, monkeypatch, precision, stage, noise
):
    path = _prepare_verify(tmp_path, monkeypatch)
    _fake_mnn_outputs(monkeypatch, {(precision, stage): noise})

    code, report = _verify(path)

    assert code == 1
    assert report["passed"] is False
    failed = [
        (row["precision"], row["stage"])
        for row in report["metrics"]
        if not row["passed"]
    ]
    assert failed == [(precision, stage)]


def test_tolerated_divergence_does_not_fail_the_gate(tmp_path, monkeypatch):
    """int8 has its own looser thresholds and fp16 is informational only."""
    path = _prepare_verify(tmp_path, monkeypatch)
    _fake_mnn_outputs(
        monkeypatch, {("int8", "text_encoder"): 0.1, ("fp16", "vocoder"): 1.0}
    )

    code, report = _verify(path)

    assert code == 0
    assert report["passed"] is True
