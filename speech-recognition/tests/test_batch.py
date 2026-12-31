import copy
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import unittest

from argparse import ArgumentTypeError
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union
from unittest.mock import patch

from versta.batch.__main__ import main as batch_main
from versta.bundle.__main__ import main as bundle_main
from versta.bundle.metadata import generate_bundle_metadata
from versta.export import download as download_module
from versta.export.__main__ import main as export_main
from versta.export.__main__ import parse_args as export_parse_args
from versta.export.download import download_model
from versta.version import VERSION

CATALOG_PATH = Path(__file__).resolve().parent.parent / "models.json"
VERSION_UNDER_TEST = "v9.8.7"
LINK_PREFIX = "https://models.versta.app/speech-recognition/"

# Stated here rather than imported, so that a changed pin has to be deliberate.
REPO = "TelegramMessenger/TinyASR"
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
LICENSE_SHA256 = "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd"

# Every upstream models/<model>.tzf.gz at the pinned revision, with its size.
MODEL_GZIP_BYTES: Dict[str, int] = {
    "am": 36730123,
    "ar": 31288180,
    "be": 36771925,
    "bg-sr-hr-bs-sl-mk": 36792910,
    "bn": 35834382,
    "el": 35845004,
    "en-es-it-pt": 32201841,
    "en-fa": 30111631,
    "en-km": 30127841,
    "en-ru-uk": 33400935,
    "fa": 35815690,
    "fr-de": 32274593,
    "gu-bn-pa-si-or-as": 38290793,
    "he": 37799563,
    "hi-mr-ur": 31845582,
    "hu-fi-et": 37774766,
    "id-ms": 31307736,
    "ja": 38764152,
    "ka-hy": 36813389,
    "kk-ky": 37766858,
    "ko": 37771646,
    "ku": 36787158,
    "lt-lv": 36807639,
    "mn": 36715471,
    "my": 35838550,
    "nl-sv-no-da-is-af": 38278216,
    "pl-cs-sk": 31813763,
    "ro-sq": 36809390,
    "ta-te-kn-ml": 38749394,
    "tg": 36742394,
    "th-lo": 36804870,
    "tk": 36778359,
    "tr-az": 31313496,
    "tt-ba": 37754681,
    "uz": 34192838,
    "vi": 36794068,
    "yue": 39728127,
    "zh": 37248428,
}
VAD_GZIP_BYTES = 1936861

VAD_FILE = "silero_vad.onnx"
VAD_UPSTREAM = f"models/{VAD_FILE}.gz"
CATALOG_KEYS = {
    "id",
    "name",
    "base_model",
    "architectures",
    "size",
    "version",
    "bundle",
    "checksum",
    "languages",
}


def upstream_path(model: str) -> str:
    return f"models/{model}.tzf.gz"


def bundle_name(model: str) -> str:
    return f"tinyasr.{model}-bundle.tar.gz"


def checksum_name(model: str) -> str:
    return f"tinyasr.{model}-bundle.tar.sha256"


def payload(filename: str) -> bytes:
    """Uncompressed content of an upstream file, longer than one copy buffer."""
    return f"uncompressed content of {filename}\n".encode("utf-8") * 2048


def model_files(model: str) -> List[str]:
    return [f"{model}.tzf", VAD_FILE, "metadata.json", "LICENSE", "NOTICE"]


class FakeHuggingFace:
    """The upstream repository: records every call and serves gzipped files."""

    def __init__(
        self, fail_on: str = "", truncate: str = "", missing: str = ""
    ) -> None:
        self.calls: List[Tuple[str, Optional[str]]] = []
        self.downloads: List[str] = []
        self.fail_on = fail_on
        self.truncate = truncate
        self.files = [
            name
            for name in [
                "LICENSE",
                "README.md",
                *map(upstream_path, MODEL_GZIP_BYTES),
                VAD_UPSTREAM,
            ]
            if name != missing
        ]

    def list_repo_files(
        self, repo_id: str, *, revision: Optional[str] = None
    ) -> List[str]:
        self.calls.append((repo_id, revision))
        return list(self.files)

    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        local_dir: Union[str, Path],
        revision: Optional[str] = None,
    ) -> str:
        self.calls.append((repo_id, revision))
        self.downloads.append(filename)
        if filename == self.fail_on:
            raise RuntimeError(f"download failed for {repo_id}/{filename}")
        if filename not in self.files:
            raise FileNotFoundError(f"{repo_id}/{filename}")

        content = gzip.compress(payload(filename))
        if filename == self.truncate:
            content = content[: len(content) // 2]

        # The real client keeps the repository path and leaves a cache behind.
        cache = Path(local_dir) / ".cache" / "huggingface"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "CACHEDIR.TAG").write_text("cache", encoding="utf-8")
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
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
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _catalog(self, output_dir: Path) -> List[Dict[str, Any]]:
        return json.loads((output_dir / "models.json").read_text(encoding="utf-8"))

    def _entries(self, *models: str) -> List[Dict[str, Any]]:
        """Checked-in catalog entries of the given models, in the given order."""
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        by_id = {entry["id"]: entry for entry in catalog}
        return [by_id[model] for model in models]

    def _write_input(self, name: str, entries: List[Dict[str, Any]]) -> Path:
        input_file = self.root / f"{name}.json"
        input_file.write_text(json.dumps(entries), encoding="utf-8")
        return input_file

    def _assert_pinned_source(self, fake: FakeHuggingFace) -> None:
        self.assertNotEqual(fake.calls, [])
        self.assertEqual(set(fake.calls), {(REPO, REVISION)})

    def _assert_bundle(self, bundle: Path, model: str, version: str) -> None:
        """Checks the complete content of a bundle against the upstream model."""
        with tarfile.open(bundle, "r:gz") as archive:
            files = {
                member.name: archive.extractfile(member).read()
                for member in archive.getmembers()
                if member.isfile()
            }

        self.assertEqual(
            set(files),
            {"metadata.json", *(f"{model}/{name}" for name in model_files(model))},
        )
        self.assertEqual(files[f"{model}/{model}.tzf"], payload(upstream_path(model)))
        self.assertEqual(files[f"{model}/{VAD_FILE}"], payload(VAD_UPSTREAM))

        languages = model.split("-")
        self.assertEqual(
            json.loads(files[f"{model}/metadata.json"]),
            {
                "id": model,
                "version": version,
                "base_model": REPO,
                "languages": languages,
                "architectures": ["TinyASR"],
                "files": {"inference": {"model": f"{model}.tzf", "vad": VAD_FILE}},
            },
        )
        self.assertEqual(
            json.loads(files["metadata.json"]),
            {
                "id": f"tinyasr.{model}",
                "version": version,
                "languages": languages,
                "modules": ["recognition"],
                "metadata": [
                    {
                        "directory": model,
                        "languages": languages,
                        "module": "recognition",
                    }
                ],
            },
        )

        self.assertEqual(
            hashlib.sha256(files[f"{model}/LICENSE"]).hexdigest(), LICENSE_SHA256
        )
        # Line wrapping and Markdown quote marks do not change the notices.
        quoted = files[f"{model}/NOTICE"].decode("utf-8")
        notice = " ".join(quoted.replace(">", " ").split())
        for expected in (
            REPO,
            REVISION,
            "Apache License 2.0",
            "YODAS",
            "Copyright (c) 2020-present Silero Team",
            "Permission is hereby granted, free of charge, to any person",
            "The above copyright notice and this permission notice shall be included",
            'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND',
        ):
            self.assertIn(expected, notice)

    def _assert_exported(self, output_dir: Path, entry: Dict[str, Any]) -> None:
        """Checks a refreshed entry against the files exported next to it."""
        model = entry["id"]
        bundle_path = output_dir / bundle_name(model)
        checksum_path = output_dir / checksum_name(model)
        base = f"{LINK_PREFIX}{VERSION_UNDER_TEST}/"

        self.assertEqual(entry["version"], VERSION_UNDER_TEST)
        self.assertEqual(entry["bundle"], base + bundle_path.name)
        self.assertEqual(entry["checksum"], base + checksum_path.name)
        self.assertEqual(entry["size"], bundle_path.stat().st_size)
        self.assertEqual(
            checksum_path.read_text(encoding="utf-8").strip(),
            hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        )
        self._assert_bundle(bundle_path, model, VERSION_UNDER_TEST)

    def test_checked_in_catalog_describes_exactly_the_upstream_models(self) -> None:
        text = CATALOG_PATH.read_text(encoding="utf-8")
        catalog = json.loads(text)

        self.assertNotIn("whisper", text.lower())
        self.assertEqual(len(catalog), 38)
        self.assertEqual(
            sorted(entry["id"] for entry in catalog), sorted(MODEL_GZIP_BYTES)
        )
        for entry in catalog:
            model = entry["id"]
            with self.subTest(model=model):
                base = f"{LINK_PREFIX}{entry['version']}/"
                self.assertEqual(set(entry), CATALOG_KEYS)
                self.assertEqual(entry["name"], f"TinyASR {model}")
                self.assertEqual(entry["base_model"], REPO)
                self.assertEqual(entry["architectures"], ["TinyASR"])
                self.assertEqual(entry["languages"], model.split("-"))
                self.assertEqual(entry["bundle"], base + bundle_name(model))
                self.assertEqual(entry["checksum"], base + checksum_name(model))
                # A deploy recalculates the size, so only its scale is fixed.
                upstream_size = MODEL_GZIP_BYTES[model] + VAD_GZIP_BYTES
                self.assertIsInstance(entry["size"], int)
                self.assertAlmostEqual(
                    entry["size"], upstream_size, delta=upstream_size * 0.05
                )

        models_by_language: Dict[str, List[str]] = {}
        for entry in catalog:
            for language in entry["languages"]:
                models_by_language.setdefault(language, []).append(entry["id"])
        self.assertEqual(len(models_by_language), 73)
        self.assertNotIn("ca", models_by_language)
        self.assertEqual(
            sorted(models_by_language["en"]),
            ["en-es-it-pt", "en-fa", "en-km", "en-ru-uk"],
        )
        self.assertEqual(sorted(models_by_language["fa"]), ["en-fa", "fa"])
        (fr_de,) = self._entries("fr-de")
        self.assertEqual(fr_de["languages"], ["fr", "de"])

    def test_checked_in_catalog_exports_every_catalogued_bundle(self) -> None:
        before = CATALOG_PATH.read_bytes()
        original = json.loads(before)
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

        self._assert_pinned_source(fake)
        self.assertEqual(
            [name for name in fake.downloads if name != VAD_UPSTREAM],
            [upstream_path(entry["id"]) for entry in original],
        )
        self.assertIn(VAD_UPSTREAM, fake.downloads)

        expected_files = {"models.json"}
        for model in MODEL_GZIP_BYTES:
            expected_files |= {bundle_name(model), checksum_name(model)}
        self.assertEqual(len(expected_files), 2 * 38 + 1)
        self.assertEqual({path.name for path in output_dir.iterdir()}, expected_files)

        catalog = self._catalog(output_dir)
        self.assertEqual(len(catalog), len(original))
        for entry, source in zip(catalog, original):
            with self.subTest(model=source["id"]):
                self.assertEqual(set(entry), CATALOG_KEYS)
                for field in (
                    "id",
                    "name",
                    "base_model",
                    "architectures",
                    "languages",
                ):
                    self.assertEqual(entry[field], source[field])
                self._assert_exported(output_dir, entry)

    def test_catalog_cannot_redirect_downloads(self) -> None:
        entries = self._entries("fr-de")
        entries[0]["base_model"] = "someone-else/TinyASR"
        output_dir = self.root / "export"
        fake = FakeHuggingFace()
        self._fake_huggingface(fake)

        batch_main(
            version=VERSION_UNDER_TEST,
            input_file=self._write_input("redirected", entries),
            output_dir=output_dir,
        )

        self._assert_pinned_source(fake)
        # Includes the base_model recorded in the model metadata.
        self._assert_bundle(
            output_dir / bundle_name("fr-de"), "fr-de", VERSION_UNDER_TEST
        )

    def test_kept_intermediates_do_not_leak_into_the_next_bundle(self) -> None:
        self._fake_huggingface(FakeHuggingFace())
        download_dir = self.root / "download"
        output_dir = self.root / "bundle"
        intermediates = output_dir / "intermediates"

        first = download_model(model="en-fa", output_dir=download_dir)
        bundle_main(
            input_dir=first,
            output_dir=output_dir,
            keep_intermediates=True,
            keep_input=True,
        )
        self.assertTrue((intermediates / "en-fa" / "en-fa.tzf").is_file())
        self.assertTrue(first.is_dir())

        second = download_model(model="fr-de", output_dir=download_dir)
        result = bundle_main(input_dir=second, output_dir=output_dir)

        self.assertEqual(result["bundle"], output_dir / bundle_name("fr-de"))
        self.assertEqual(result["checksum"], output_dir / checksum_name("fr-de"))
        self._assert_bundle(result["bundle"], "fr-de", VERSION)
        self.assertFalse(intermediates.exists())
        self.assertFalse(second.exists())

    def test_failed_export_removes_a_stale_catalog_and_writes_none(self) -> None:
        unknown = self._entries("en-fa", "fr-de")
        unknown[1]["id"] = "fr-xx"
        known = self._entries("en-fa", "fr-de")
        corrupt = (EOFError, OSError, ValueError)
        cases: Dict[
            str,
            Tuple[
                FakeHuggingFace,
                List[Dict[str, Any]],
                Union[Type[Exception], Tuple[Type[Exception], ...]],
            ],
        ] = {
            "failed-model": (
                FakeHuggingFace(fail_on=upstream_path("fr-de")),
                known,
                RuntimeError,
            ),
            "failed-vad": (FakeHuggingFace(fail_on=VAD_UPSTREAM), known, RuntimeError),
            "truncated-model": (
                FakeHuggingFace(truncate=upstream_path("fr-de")),
                known,
                corrupt,
            ),
            "truncated-vad": (FakeHuggingFace(truncate=VAD_UPSTREAM), known, corrupt),
            "unknown-model": (FakeHuggingFace(), unknown, ValueError),
        }

        for name, (fake, entries, error) in cases.items():
            with self.subTest(failure=name):
                self._fake_huggingface(fake)
                input_file = self._write_input(name, entries)
                output_dir = self.root / f"export-{name}"
                output_dir.mkdir()
                (output_dir / "models.json").write_text("stale", encoding="utf-8")

                with self.assertRaises(error):
                    batch_main(
                        version=VERSION_UNDER_TEST,
                        input_file=input_file,
                        output_dir=output_dir,
                    )

                # The run got as far as downloading, it was not rejected up front.
                self.assertNotEqual(fake.downloads, [])
                self.assertFalse((output_dir / "models.json").exists())

    def test_retry_replaces_stale_output(self) -> None:
        input_file = self._write_input("retry", self._entries("en-fa", "fr-de"))
        output_dir = self.root / "export"
        output_dir.mkdir()
        (output_dir / "models.json").write_text("stale catalog", encoding="utf-8")
        (output_dir / bundle_name("fr-de")).write_bytes(b"stale bundle")
        (output_dir / checksum_name("fr-de")).write_text("stale", encoding="utf-8")
        self._fake_huggingface(FakeHuggingFace())

        batch_main(
            version=VERSION_UNDER_TEST,
            input_file=input_file,
            output_dir=output_dir,
        )

        catalog = self._catalog(output_dir)
        self.assertEqual([entry["id"] for entry in catalog], ["en-fa", "fr-de"])
        for entry in catalog:
            self._assert_exported(output_dir, entry)

    def test_missing_upstream_file_is_rejected(self) -> None:
        for missing in (upstream_path("fr-de"), VAD_UPSTREAM):
            with self.subTest(missing=missing):
                fake = FakeHuggingFace(missing=missing)
                self._fake_huggingface(fake)

                with self.assertRaises(ValueError):
                    download_model(model="fr-de", output_dir=self.root / "download")

                self._assert_pinned_source(fake)

    def test_bad_version_fails_before_any_download(self) -> None:
        for version in ("9.8.7", "v9.8", "v9.8.7-rc1", ""):
            with self.subTest(version=version):
                fake = FakeHuggingFace()
                self._fake_huggingface(fake)

                with self.assertRaises(ArgumentTypeError):
                    batch_main(
                        version=version,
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

        # One field at a time, so that no check can hide behind another.
        for field in ("id", "bundle", "checksum"):
            with self.subTest(duplicate=field):
                entries = copy.deepcopy(catalog)
                entries[1][field] = entries[0][field]
                input_file = self._write_input(f"duplicate-{field}", entries)
                fake = FakeHuggingFace()
                self._fake_huggingface(fake)

                with self.assertRaises(ValueError):
                    batch_main(
                        version=VERSION_UNDER_TEST,
                        input_file=input_file,
                        output_dir=self.root / f"export-{field}",
                    )

                self.assertEqual(fake.calls, [])

    def test_single_model_defaults_keep_version_txt(self) -> None:
        fake = FakeHuggingFace()
        self._fake_huggingface(fake)
        download_dir = self.root / "download"

        arguments = ["export", "--model", "fr-de", "--output_dir", str(download_dir)]
        with patch("sys.argv", arguments):
            args = export_parse_args()
        downloaded = export_main(model=args.model, output_dir=args.output_dir)

        self._assert_pinned_source(fake)
        self.assertEqual(downloaded, download_dir / "fr-de")
        # Neither the compressed downloads nor the client's cache stay behind.
        self.assertEqual(
            {path.name for path in downloaded.iterdir()}, set(model_files("fr-de"))
        )
        self.assertEqual(list(download_dir.rglob("*.gz")), [])
        model_metadata = json.loads(
            (downloaded / "metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(model_metadata["version"], VERSION)

        result = bundle_main(
            input_dir=downloaded,
            output_dir=self.root / "bundle",
        )
        self._assert_bundle(result["bundle"], "fr-de", VERSION)

        bundle_metadata_dir = self.root / "bundle-metadata"
        bundle_metadata_dir.mkdir()
        generate_bundle_metadata(
            "tinyasr.fr-de",
            {"languages": ["fr", "de"]},
            bundle_metadata_dir,
            "fr-de",
        )
        self.assertEqual(
            json.loads(
                (bundle_metadata_dir / "metadata.json").read_text(encoding="utf-8")
            )["version"],
            VERSION,
        )

    def test_export_requires_a_model(self) -> None:
        errors = io.StringIO()
        with patch("sys.argv", ["export"]), redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                export_parse_args()

        self.assertNotEqual(raised.exception.code, 0)
        self.assertIn("--model", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
