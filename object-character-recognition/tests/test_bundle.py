"""Bundling a converted OCR pack: completeness, archive layout and languages."""

import io
import json
import tarfile
import unittest

from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List
from unittest.mock import patch

from versta.bundle import __main__ as bundle_cli
from versta.bundle import catalog
from versta.bundle.typing import BundleMetadata
from versta.export.definitions import (
    FOLD_VARIANTS,
    MODELS,
    SLOT_LANGUAGES,
    folder_name,
    mnn_filename,
    vocab_filename,
)
from versta.export.metadata import write_folder_metadata
from versta.export.typing import FolderFile, FolderMetadata, ModelSpec

VERSION_FILE = Path(__file__).parents[1] / "versta" / "version.txt"
VERSION = VERSION_FILE.read_text(encoding="utf-8").strip()
ALL_FOLDERS = [folder_name(spec) for spec in MODELS]


def write_model_folder(pack_dir: Path, spec: ModelSpec) -> List[str]:
    """
    Writes one exported model folder with small stand-in model files.

    Args:
        pack_dir (Path): The pack directory.
        spec (ModelSpec): The model catalog entry.

    Returns:
        List[str]: Pack-relative names of every file written.
    """
    folder = pack_dir / folder_name(spec)
    folder.mkdir(parents=True)

    files = [FolderFile(inference=mnn_filename(spec), priority=1)]
    names = [mnn_filename(spec)]
    languages = ["*"]
    if spec["kind"] == "detector":
        for variant in FOLD_VARIANTS:
            files.append(FolderFile(inference=mnn_filename(spec, variant), priority=1))
            names.append(mnn_filename(spec, variant))
    if spec["kind"] == "recognizer":
        files[0]["vocab"] = vocab_filename(spec)
        names.append(vocab_filename(spec))
        languages = SLOT_LANGUAGES[spec["script"]]

    for name in names:
        (folder / name).write_text(f"{folder.name}/{name}", encoding="utf-8")
    write_folder_metadata(
        folder,
        FolderMetadata(module=spec["kind"], languages=languages, files=files),
    )
    return [f"{folder.name}/{name}" for name in [*names, "metadata.json"]]


class BundleTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.pack_dir = root / "pack"
        self.output_dir = root / "bundles"

        # Never let a test rewrite the checked-in catalog.
        self.catalog_path = root / "models.json"
        entry = catalog.CatalogEntry(
            id="paddle-ocr",
            name="Paddle OCR",
            base_model="old",
            architectures=["PaddleOCR"],
            size=1,
            version="v0.0.0",
            bundle="old",
            checksum="old",
            languages=["en", "zt"],
        )
        self.catalog_path.write_text(json.dumps([entry]), encoding="utf-8")
        catalog_patch = patch.object(catalog, "MODELS_JSON", self.catalog_path)
        catalog_patch.start()
        self.addCleanup(catalog_patch.stop)

        self.pack_files = [
            name for spec in MODELS for name in write_model_folder(self.pack_dir, spec)
        ]

    def bundle(self) -> bundle_cli.Output:
        with redirect_stdout(io.StringIO()):
            return bundle_cli.main("paddle-ocr", self.pack_dir, self.output_dir)

    def bundle_metadata(self, bundle_file: Path) -> BundleMetadata:
        with tarfile.open(bundle_file) as tar:
            member = tar.extractfile("metadata.json")
            assert member is not None
            return json.load(member)

    def assert_bundling_fails(self) -> str:
        catalog_before = self.catalog_path.read_bytes()
        with self.assertRaises(FileNotFoundError) as caught:
            self.bundle()
        self.assertEqual(list(self.output_dir.rglob("*-bundle.tar*")), [])
        self.assertEqual(self.catalog_path.read_bytes(), catalog_before)
        return str(caught.exception)

    def test_incomplete_pack_names_every_missing_model(self) -> None:
        # One folder never exported, two left without metadata by a failed run.
        missing = [
            "korean_PP-OCRv5_mobile_rec",
            "language_classification",
            "glyphmatte",
        ]
        for name in missing:
            (self.pack_dir / name / "metadata.json").unlink()
        for file in (self.pack_dir / missing[0]).iterdir():
            file.unlink()
        (self.pack_dir / missing[0]).rmdir()

        message = self.assert_bundling_fails()

        self.assertEqual([n for n in ALL_FOLDERS if n in message], missing)

    def test_each_model_is_required(self) -> None:
        for name in ALL_FOLDERS:
            with self.subTest(model=name):
                metadata_path = self.pack_dir / name / "metadata.json"
                content = metadata_path.read_bytes()
                metadata_path.unlink()

                self.assertIn(name, self.assert_bundling_fails())

                metadata_path.write_bytes(content)

    def test_empty_pack_names_all_models(self) -> None:
        self.pack_dir = self.pack_dir.parent / "empty"
        self.pack_dir.mkdir()

        message = self.assert_bundling_fails()

        self.assertEqual([n for n in ALL_FOLDERS if n in message], ALL_FOLDERS)

    def test_listed_file_missing_from_folder_fails(self) -> None:
        for name in ["PP-OCRv5_thai_rec_int8.mnn", "PP-OCRv5_thai_vocab.txt"]:
            with self.subTest(file=name):
                path = self.pack_dir / "th_PP-OCRv5_mobile_rec" / name
                content = path.read_bytes()
                path.unlink()

                self.assertIn(name, self.assert_bundling_fails())

                path.write_bytes(content)

    def test_archive_keeps_each_model_in_its_own_folder(self) -> None:
        # Leftovers beside the model folders are not part of the pack.
        (self.pack_dir / "intermediates").mkdir()
        (self.pack_dir / "intermediates" / "model.onnx").write_text("scratch")
        (self.pack_dir / "docaligner_lcnet050_int8.mnn").write_text("v2 leftover")

        output = self.bundle()

        with tarfile.open(output["bundle"]) as tar:
            names = tar.getnames()
            self.assertCountEqual(names, [*self.pack_files, "metadata.json"])
            self.assertEqual([n for n in names if "/" not in n], ["metadata.json"])
            for name in self.pack_files:
                member = tar.extractfile(name)
                assert member is not None
                self.assertEqual(member.read(), (self.pack_dir / name).read_bytes())

        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            {"paddle-ocr-bundle.tar.gz", "paddle-ocr-bundle.tar.sha256"},
        )
        self.assertEqual(
            output["checksum"].read_text(encoding="utf-8"),
            sha256(output["bundle"].read_bytes()).hexdigest(),
        )

    def test_root_metadata_describes_every_folder(self) -> None:
        metadata = self.bundle_metadata(self.bundle()["bundle"])

        self.assertEqual(metadata["id"], "paddle-ocr")
        self.assertEqual(metadata["version"], VERSION)
        self.assertEqual(
            [entry["directory"] for entry in metadata["metadata"]],
            sorted(ALL_FOLDERS),
        )
        self.assertEqual(
            metadata["modules"],
            [
                "aligner",
                "detector",
                "glyphmatte",
                "recognizer",
                "scriptClassifier",
                "textlineOrientation",
            ],
        )

    def test_bundle_and_catalog_list_the_same_languages(self) -> None:
        output = self.bundle()
        metadata = self.bundle_metadata(output["bundle"])
        entry = json.loads(self.catalog_path.read_text(encoding="utf-8"))[0]

        self.assertEqual(metadata["languages"], entry["languages"])
        self.assertEqual(len(set(entry["languages"])), 83)
        self.assertEqual(len(entry["languages"]), 83)
        self.assertIn("av", entry["languages"])
        self.assertIn("zh_hant", entry["languages"])
        self.assertNotIn("zt", entry["languages"])

        lanes = {e["directory"]: e["languages"] for e in metadata["metadata"]}
        self.assertIn("av", lanes["cyrillic_PP-OCRv5_mobile_rec"])
        self.assertCountEqual(
            lanes["PP-OCRv6_small_rec"],
            ["zh", "zh_hant", "ja"],
        )

    def test_catalog_entry_points_at_the_new_bundle(self) -> None:
        output = self.bundle()
        entry = json.loads(self.catalog_path.read_text(encoding="utf-8"))[0]
        base_url = f"https://models.versta.app/object-character-recognition/{VERSION}"

        self.assertEqual(entry["id"], "paddle-ocr")
        self.assertEqual(entry["name"], "Paddle OCR")
        self.assertEqual(entry["architectures"], ["PaddleOCR"])
        self.assertEqual(entry["version"], VERSION)
        self.assertEqual(entry["size"], output["bundle"].stat().st_size)
        self.assertEqual(entry["bundle"], f"{base_url}/paddle-ocr-bundle.tar.gz")
        self.assertEqual(entry["checksum"], f"{base_url}/paddle-ocr-bundle.tar.sha256")


if __name__ == "__main__":
    unittest.main()
