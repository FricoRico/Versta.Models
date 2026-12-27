import copy
import hashlib
import json
import tarfile
import tempfile
import unittest

from argparse import ArgumentTypeError
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from versta.batch.__main__ import main as batch_main
from versta.bundle.__main__ import main as bundle_main
from versta.bundle.metadata import generate_bundle_metadata
from versta.export import download as download_module
from versta.export.download import download_model
from versta.export.metadata import generate_metadata
from versta.version import VERSION

CATALOG_PATH = Path(__file__).resolve().parent.parent / "models.json"
VERSION_UNDER_TEST = "v9.8.7"
VAD_REPO = "ggml-org/whisper-vad"
VAD_FILE = "ggml-silero-v6.2.0.bin"

MODEL_FILES: Dict[str, Tuple[str, str]] = {
    "small-q8_0": ("ggerganov/whisper.cpp", "ggml-small-q8_0.bin"),
    "small-q4_k": ("Pomni/whisper-small-ggml-allquants", "ggml-small-q4_k.bin"),
    "medium-q8_0": ("ggerganov/whisper.cpp", "ggml-medium-q8_0.bin"),
    "medium-q4_k": ("Pomni/whisper-medium-ggml-allquants", "ggml-medium-q4_k.bin"),
}

MODEL_NAMES: Dict[str, str] = {
    "small-q8_0": "Whisper Small",
    "small-q4_k": "Whisper Small Q4_K",
    "medium-q8_0": "Whisper Medium",
    "medium-q4_k": "Whisper Medium Q4_K",
}

BUNDLE_FILES: Dict[str, str] = {
    "small-q8_0": "whisper.small-bundle.tar.gz",
    "small-q4_k": "whisper.small-bundle-q4.tar.gz",
    "medium-q8_0": "whisper.medium-bundle.tar.gz",
    "medium-q4_k": "whisper.medium-bundle-q4.tar.gz",
}


class FakeHfApi:
    def get_paths_info(self, repo_id: str, paths: List[str]) -> List[Any]:
        return []


class FakeHuggingFace:
    def __init__(self, fail_on: Optional[Tuple[str, str]] = None) -> None:
        self.calls: List[Tuple[str, str]] = []
        self.fail_on = fail_on

    def list_repo_files(self, repo_id: str) -> List[str]:
        files = [name for repo, name in MODEL_FILES.values() if repo == repo_id]
        if repo_id == VAD_REPO:
            files.append(VAD_FILE)
        return files

    def hf_hub_download(self, repo_id: str, filename: str, local_dir: str) -> str:
        self.calls.append((repo_id, filename))
        if self.fail_on == (repo_id, filename):
            raise RuntimeError(f"download failed for {repo_id}/{filename}")

        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{repo_id}/{filename}".encode("utf-8"))
        return str(path)


class BatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _fake_huggingface(self, fake: FakeHuggingFace) -> None:
        patcher = patch.multiple(
            download_module,
            list_repo_files=fake.list_repo_files,
            hf_hub_download=fake.hf_hub_download,
            HfApi=FakeHfApi,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _catalog(self, output_dir: Path) -> List[Dict[str, Any]]:
        return json.loads((output_dir / "models.json").read_text(encoding="utf-8"))

    def test_checked_in_catalog_exports_every_catalogued_bundle(self) -> None:
        before = CATALOG_PATH.read_bytes()
        original = {entry["id"]: entry for entry in json.loads(before)}
        output_dir = self.root / "export"
        fake = FakeHuggingFace()
        self._fake_huggingface(fake)

        result = batch_main(
            version=VERSION_UNDER_TEST,
            input_file=CATALOG_PATH,
            output_dir=output_dir,
        )

        self.assertEqual(CATALOG_PATH.read_bytes(), before)
        self.assertEqual(result, output_dir / "models.json")

        catalog = self._catalog(output_dir)
        self.assertEqual([entry["id"] for entry in catalog], list(MODEL_FILES))
        self.assertEqual(
            {entry["bundle"].rsplit("/", 1)[-1] for entry in catalog},
            set(BUNDLE_FILES.values()),
        )
        self.assertEqual(len({entry["bundle"] for entry in catalog}), 4)
        self.assertEqual({entry["id"]: entry["name"] for entry in catalog}, MODEL_NAMES)
        for entry in catalog:
            self.assertEqual(entry["languages"], original["small-q8_0"]["languages"])
            self.assertEqual(entry["architectures"], ["Whisper"])

        expected_calls = []
        for model_id in MODEL_FILES:
            expected_calls.append(MODEL_FILES[model_id])
            expected_calls.append((VAD_REPO, VAD_FILE))
        self.assertEqual(fake.calls, expected_calls)

        base = f"https://models.versta.app/speech-recognition/{VERSION_UNDER_TEST}/"
        for entry in catalog:
            model_id = entry["id"]
            repo_id, model_file = MODEL_FILES[model_id]
            bundle_name = BUNDLE_FILES[model_id]
            checksum_name = bundle_name.removesuffix(".gz") + ".sha256"
            bundle_path = output_dir / bundle_name
            checksum_path = output_dir / checksum_name

            self.assertEqual(entry["version"], VERSION_UNDER_TEST)
            self.assertEqual(entry["base_model"], repo_id)
            self.assertEqual(entry["name"], original[model_id]["name"])
            self.assertEqual(
                entry["architectures"], original[model_id]["architectures"]
            )
            self.assertEqual(entry["languages"], original[model_id]["languages"])
            self.assertEqual(entry["bundle"], base + bundle_name)
            self.assertEqual(entry["checksum"], base + checksum_name)
            self.assertEqual(entry["size"], bundle_path.stat().st_size)

            expected_digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
            self.assertEqual(
                checksum_path.read_text(encoding="utf-8").strip(), expected_digest
            )

            with tarfile.open(bundle_path, "r:gz") as archive:
                names = archive.getnames()
                model_metadata = json.load(
                    archive.extractfile(f"{model_id}/metadata.json")
                )
                bundle_metadata = json.load(archive.extractfile("metadata.json"))

            self.assertIn(f"{model_id}/{model_file}", names)
            self.assertIn(f"{model_id}/{VAD_FILE}", names)
            self.assertEqual(model_metadata["version"], VERSION_UNDER_TEST)
            self.assertEqual(bundle_metadata["version"], VERSION_UNDER_TEST)

    def test_failed_download_leaves_no_catalog_and_retry_replaces_stale_output(
        self,
    ) -> None:
        output_dir = self.root / "export"
        failing = FakeHuggingFace(fail_on=MODEL_FILES["small-q4_k"])
        self._fake_huggingface(failing)

        with self.assertRaises(RuntimeError):
            batch_main(
                version=VERSION_UNDER_TEST,
                input_file=CATALOG_PATH,
                output_dir=output_dir,
            )

        self.assertFalse((output_dir / "models.json").exists())

        (output_dir / "models.json").write_text("stale catalog", encoding="utf-8")
        (output_dir / BUNDLE_FILES["small-q4_k"]).write_bytes(b"stale bundle")

        fake = FakeHuggingFace()
        self._fake_huggingface(fake)
        batch_main(
            version=VERSION_UNDER_TEST,
            input_file=CATALOG_PATH,
            output_dir=output_dir,
        )

        catalog = self._catalog(output_dir)
        self.assertEqual(len(catalog), 4)
        for entry in catalog:
            bundle_path = output_dir / BUNDLE_FILES[entry["id"]]
            self.assertEqual(entry["size"], bundle_path.stat().st_size)
            expected_digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
            checksum_path = output_dir / (
                BUNDLE_FILES[entry["id"]].removesuffix(".gz") + ".sha256"
            )
            self.assertEqual(
                checksum_path.read_text(encoding="utf-8").strip(), expected_digest
            )

    def test_bad_version_fails_before_any_download(self) -> None:
        fake = FakeHuggingFace()
        self._fake_huggingface(fake)

        with self.assertRaises(ArgumentTypeError):
            batch_main(
                version="9.8.7",
                input_file=CATALOG_PATH,
                output_dir=self.root / "export",
            )

        self.assertEqual(fake.calls, [])

    def test_output_catalog_matching_input_fails_before_any_download(self) -> None:
        input_file = self.root / "models.json"
        input_file.write_bytes(CATALOG_PATH.read_bytes())
        before = input_file.read_bytes()

        fake = FakeHuggingFace()
        self._fake_huggingface(fake)

        with self.assertRaises(ValueError):
            batch_main(
                version=VERSION_UNDER_TEST,
                input_file=input_file,
                output_dir=self.root,
            )

        self.assertEqual(fake.calls, [])
        self.assertEqual(input_file.read_bytes(), before)

    def test_duplicate_ids_or_filenames_fail_before_any_download(self) -> None:
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

        duplicate_id = copy.deepcopy(catalog)
        duplicate_id[1]["id"] = duplicate_id[0]["id"]
        duplicate_files = copy.deepcopy(catalog)
        duplicate_files[1]["bundle"] = duplicate_files[0]["bundle"]
        duplicate_files[1]["checksum"] = duplicate_files[0]["checksum"]

        for name, entries in (
            ("ids", duplicate_id),
            ("filenames", duplicate_files),
        ):
            with self.subTest(duplicate=name):
                input_file = self.root / f"{name}.json"
                input_file.write_text(json.dumps(entries), encoding="utf-8")
                fake = FakeHuggingFace()
                self._fake_huggingface(fake)

                with self.assertRaises(ValueError):
                    batch_main(
                        version=VERSION_UNDER_TEST,
                        input_file=input_file,
                        output_dir=self.root / f"export-{name}",
                    )

                self.assertEqual(fake.calls, [])

    def test_single_model_defaults_keep_version_txt(self) -> None:
        fake = FakeHuggingFace()
        self._fake_huggingface(fake)

        downloaded = download_model(
            repo_id="ggerganov/whisper.cpp",
            model_type="small-q8_0",
            output_dir=self.root / "download",
        )
        model_metadata = json.loads(
            (downloaded / "metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(model_metadata["version"], VERSION)

        result = bundle_main(
            input_dir=downloaded,
            output_dir=self.root / "bundle",
        )
        with tarfile.open(result["bundle"], "r:gz") as archive:
            bundle_metadata = json.load(archive.extractfile("metadata.json"))
        self.assertEqual(bundle_metadata["version"], VERSION)

        standalone = self.root / "standalone"
        standalone.mkdir()
        generate_metadata(
            standalone,
            "small-q8_0",
            "ggerganov/whisper.cpp",
            "ggml-small-q8_0.bin",
            VAD_FILE,
        )
        self.assertEqual(
            json.loads((standalone / "metadata.json").read_text(encoding="utf-8"))[
                "version"
            ],
            VERSION,
        )

        bundle_metadata_dir = self.root / "bundle-metadata"
        bundle_metadata_dir.mkdir()
        generate_bundle_metadata(
            "whisper.small",
            {"languages": ["en"]},
            bundle_metadata_dir,
            "small-q8_0",
        )
        self.assertEqual(
            json.loads(
                (bundle_metadata_dir / "metadata.json").read_text(encoding="utf-8")
            )["version"],
            VERSION,
        )


if __name__ == "__main__":
    unittest.main()
