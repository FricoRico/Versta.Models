"""Regression tests for the review corrections: converter output and stale lanes."""

import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from versta.bundle.metadata import load_metadata
from versta.export.convert_mnn import convert_to_mnn
from versta.export.definitions import MODELS, SLOT_LANGUAGES, folder_name


class ConvertToMnnTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.onnx = root / "model.onnx"
        self.mnn = root / "model_int8.mnn"

    def test_exit_zero_without_output_raises_and_clears_stale_file(self) -> None:
        # A re-export must not leave the previous model beside fresh metadata.
        self.mnn.write_text("stale", encoding="utf-8")
        result = MagicMock(returncode=0, stdout="", stderr="")

        with patch("versta.export.convert_mnn.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "wrote no output"):
                convert_to_mnn(Path("MNNConvert"), self.onnx, self.mnn)

        self.assertFalse(self.mnn.exists())


class StaleRecognizerLanguagesTest(unittest.TestCase):
    def test_outdated_lane_languages_raise_naming_the_model(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        pack = Path(temporary.name) / "pack"
        for spec in MODELS:
            folder = pack / folder_name(spec)
            folder.mkdir(parents=True)
            languages = (
                SLOT_LANGUAGES[spec["script"]]
                if spec["kind"] == "recognizer"
                else ["*"]
            )
            metadata = {"module": spec["kind"], "languages": languages, "files": []}
            (folder / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )

        stale = next(
            spec for spec in MODELS if spec["stem"] == "PP-OCRv6_small_rec_infer"
        )
        path = pack / folder_name(stale) / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["languages"] = ["zh", "zt", "ja"]
        path.write_text(json.dumps(metadata), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "re-export PP-OCRv6_small_rec_infer"):
            load_metadata(pack)


if __name__ == "__main__":
    unittest.main()
