"""Exporting one OCR model: its metadata.json only exists after a full success."""

import importlib
import io
import json
import sys
import unittest

from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import MagicMock, patch

from versta.export.definitions import MODELS, folder_name
from versta.export.typing import FolderFile, FolderMetadata, ModelSpec


def load_pipeline() -> ModuleType:
    """
    Imports the export pipeline, standing in for third-party packages that are
    not installed. The stand-ins are removed from sys.modules afterwards.

    Returns:
        ModuleType: The real versta.export.pipeline module.
    """
    packages = ["huggingface_hub", "numpy", "onnx", "tqdm", "yaml"]
    missing = [name for name in packages if find_spec(name) is None]
    for name in missing:
        sys.modules[name] = MagicMock()
    try:
        return importlib.import_module("versta.export.pipeline")
    finally:
        for name in missing:
            del sys.modules[name]


pipeline = load_pipeline()


def fake_download(url: str, dest: Path) -> Path:
    return dest


def fake_convert(mnnconvert: Path, onnx_path: Path, mnn_path: Path) -> Path:
    mnn_path.write_text("converted", encoding="utf-8")
    return mnn_path


def truncated_convert(mnnconvert: Path, onnx_path: Path, mnn_path: Path) -> Path:
    mnn_path.write_text("conv", encoding="utf-8")
    raise RuntimeError("MNNConvert failed")


def fake_vocab(inference_yml: Path, vocab_path: Path) -> int:
    vocab_path.write_text("a\n", encoding="utf-8")
    return 1


def find_model(stem: str) -> ModelSpec:
    return next(spec for spec in MODELS if spec["stem"] == stem)


class ConvertModelTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.work_dir = root / "work"
        self.pack_dir = root / "pack"

        steps = patch.multiple(
            pipeline,
            hf_hub_download=MagicMock(return_value="glyphmatte.onnx"),
            download_file=fake_download,
            extract_tar=MagicMock(),
            convert_to_onnx=MagicMock(),
            fold_variant_graph=MagicMock(),
            convert_to_mnn=fake_convert,
            write_vocab=fake_vocab,
        )
        steps.start()
        self.addCleanup(steps.stop)

    def export(self, spec: ModelSpec) -> Path:
        with redirect_stdout(io.StringIO()):
            return pipeline.convert_model(
                spec, self.work_dir, self.pack_dir, Path("MNNConvert")
            )

    def read_metadata(self, spec: ModelSpec) -> FolderMetadata:
        path = self.pack_dir / folder_name(spec) / "metadata.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_failed_reexport_leaves_no_metadata_for_any_model(self) -> None:
        for spec in MODELS:
            with self.subTest(model=spec["stem"]):
                metadata_path = self.export(spec) / "metadata.json"
                first = self.read_metadata(spec)

                with patch.object(pipeline, "convert_to_mnn", truncated_convert):
                    with self.assertRaisesRegex(RuntimeError, "MNNConvert failed"):
                        self.export(spec)
                self.assertFalse(metadata_path.exists())

                self.export(spec)
                self.assertEqual(self.read_metadata(spec), first)

    def test_failure_at_any_step_leaves_no_metadata(self) -> None:
        steps = [
            ("korean_PP-OCRv5_mobile_rec_infer", "download_file"),
            ("korean_PP-OCRv5_mobile_rec_infer", "extract_tar"),
            ("korean_PP-OCRv5_mobile_rec_infer", "convert_to_onnx"),
            ("korean_PP-OCRv5_mobile_rec_infer", "write_vocab"),
            ("PP-OCRv6_tiny_det_infer", "fold_variant_graph"),
            ("docaligner_lcnet050", "download_file"),
            ("glyphmatte", "hf_hub_download"),
        ]
        for stem, step in steps:
            with self.subTest(model=stem, step=step):
                spec = find_model(stem)
                metadata_path = self.export(spec) / "metadata.json"
                self.assertTrue(metadata_path.exists())

                failure = MagicMock(side_effect=OSError("step failed"))
                with patch.object(pipeline, step, failure):
                    with self.assertRaisesRegex(OSError, "step failed"):
                        self.export(spec)

                self.assertFalse(metadata_path.exists())

    def test_failed_reexport_keeps_other_models(self) -> None:
        kept = find_model("PP-OCRv6_tiny_rec_infer")
        failed = find_model("PP-OCRv6_small_rec_infer")
        self.export(kept)
        self.export(failed)
        before = self.read_metadata(kept)

        with patch.object(pipeline, "convert_to_mnn", truncated_convert):
            with self.assertRaises(RuntimeError):
                self.export(failed)

        self.assertEqual(self.read_metadata(kept), before)

    def test_detector_metadata_lists_all_variants(self) -> None:
        spec = find_model("PP-OCRv6_tiny_det_infer")
        folder = self.export(spec)
        metadata = self.read_metadata(spec)

        self.assertEqual(metadata["module"], "detector")
        self.assertEqual(metadata["languages"], ["*"])
        self.assertEqual(
            {file["inference"]: file["priority"] for file in metadata["files"]},
            {
                "PP-OCRv6_tiny_det_int8.mnn": 2,
                "PP-OCRv6_tiny_det_half_int8.mnn": 1,
                "PP-OCRv6_tiny_det_quarter_int8.mnn": 3,
            },
        )
        for file in metadata["files"]:
            self.assertTrue((folder / file["inference"]).is_file())

    def test_recognizer_metadata_lists_vocab_and_languages(self) -> None:
        cyrillic = find_model("cyrillic_PP-OCRv5_mobile_rec_infer")
        folder = self.export(cyrillic)
        metadata = self.read_metadata(cyrillic)

        self.assertEqual(metadata["module"], "recognizer")
        expected = FolderFile(
            inference="PP-OCRv5_cyrillic_rec_int8.mnn",
            vocab="PP-OCRv5_cyrillic_vocab.txt",
            priority=1,
        )
        self.assertEqual(metadata["files"], [expected])
        self.assertTrue((folder / "PP-OCRv5_cyrillic_vocab.txt").is_file())
        self.assertIn("av", metadata["languages"])

        chinese = find_model("PP-OCRv6_small_rec_infer")
        self.export(chinese)
        languages = self.read_metadata(chinese)["languages"]
        self.assertCountEqual(languages, ["zh", "zh_hant", "ja"])


if __name__ == "__main__":
    unittest.main()
