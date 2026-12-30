import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT = (
    Path(__file__).resolve().parents[2] / ".github" / "scripts" / "publish-bundles.sh"
)
VERSION_UNDER_TEST = "v9.8.7"
BUCKET = "test-bucket"
REGION = "test-region"
ENDPOINT = f"https://s3.{REGION}.scw.cloud"

FLAT = "speech-recognition"
NESTED = "translation"
SHAPES: Dict[str, str] = {FLAT: "flat", NESTED: "nested"}

# Paths relative to the workspace, laid out as the two deploy artifacts are.
CATALOGS: Dict[str, str] = {
    FLAT: "speech-recognition/output/export/models.json",
    NESTED: "translation/models.json",
}
STEMS: Dict[str, List[str]] = {
    FLAT: ["whisper.small-bundle", "whisper.small-bundle-q4"],
    NESTED: ["ar-en-bundle", "lv-en-bundle"],
}

# Stands in for the AWS CLI: records every call and the bytes it would upload.
FAKE_AWS = """#!@PYTHON@
import hashlib
import json
import os
import sys

VALUED = {
    "--acl",
    "--bucket",
    "--endpoint-url",
    "--max-keys",
    "--output",
    "--prefix",
    "--query",
    "--region",
}

positional = []
options = {}
arguments = iter(sys.argv[1:])
for argument in arguments:
    if not argument.startswith("--"):
        positional.append(argument)
    elif "=" in argument:
        name, value = argument.split("=", 1)
        options[name] = value
    else:
        options[argument] = next(arguments) if argument in VALUED else ""

operation = " ".join(positional[:2])
call = {
    "operation": operation,
    "operands": positional[2:],
    "options": options,
    "environment": {k: v for k, v in os.environ.items() if k.startswith("AWS_")},
}
if operation == "s3 cp":
    with open(positional[2], "rb") as source:
        call["sha256"] = hashlib.sha256(source.read()).hexdigest()
with open(os.environ["FAKE_AWS_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(call) + "\\n")

if operation == "s3api list-objects-v2":
    print(os.environ["FAKE_AWS_KEY_COUNT"])
    sys.exit(int(os.environ["FAKE_AWS_LIST_STATUS"]))
if operation == "s3 cp":
    sys.exit(1 if positional[3] == os.environ["FAKE_AWS_FAIL_ON"] else 0)
sys.exit(f"unexpected aws call: {sys.argv[1:]}")
"""

# Receives a valid catalog and its export directory, breaks one of them and
# returns the catalog to write. A string is written verbatim.
Mutation = Callable[[List[Any], Path], Any]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries_of(catalog: List[Any]) -> List[Dict[str, Any]]:
    """The live entries of a flat or nested catalog."""
    if isinstance(catalog[0], dict):
        return catalog
    return [entry for group in catalog for entry in group]


def clear(export_dir: Path) -> None:
    for path in export_dir.glob("*.tar.*"):
        path.unlink()


class Workspace:
    """A downloaded deploy artifact plus a fake AWS CLI for one script run."""

    def __init__(self, root: Path, module: str) -> None:
        self.root = root
        self.module = module
        self.export_dir = root / module / "output" / "export"
        self.export_dir.mkdir(parents=True)
        self.catalog_path = root / CATALOGS[module]
        self.log = root / "aws.log"

        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        fake = self.bin_dir / "aws"
        fake.write_text(FAKE_AWS.replace("@PYTHON@", sys.executable), encoding="utf-8")
        fake.chmod(0o755)

        for stem in STEMS[module]:
            bundle = self.export_dir / f"{stem}.tar.gz"
            bundle.write_bytes(f"archive bytes of {stem}".encode("utf-8"))
            (self.export_dir / f"{stem}.tar.sha256").write_text(
                sha256(bundle) + "\n", encoding="utf-8"
            )

        first, second = STEMS[module]
        self.catalog: List[Any]
        if module == FLAT:
            self.catalog = [
                self._entry(first, {"id": "small-q8_0", "name": "Whisper Small"}),
                self._entry(second, {"id": "small-q4_k", "name": "Whisper Small Q4_K"}),
            ]
        else:
            self.catalog = [
                [
                    self._entry(first, {"source_language": "ar"}),
                    self._entry(first, {"source_language": "en"}),
                ],
                [self._entry(second, {"source_language": "lv"})],
            ]
        self.write_catalog(self.catalog)

    @property
    def prefix(self) -> str:
        return f"s3://{BUCKET}/{self.module}/{VERSION_UNDER_TEST}/"

    @property
    def catalog_target(self) -> str:
        return f"s3://{BUCKET}/{self.module}/models.json"

    def _entry(self, stem: str, identity: Dict[str, str]) -> Dict[str, Any]:
        base = f"https://models.versta.app/{self.module}/{VERSION_UNDER_TEST}/"
        return {
            **identity,
            "version": VERSION_UNDER_TEST,
            "size": (self.export_dir / f"{stem}.tar.gz").stat().st_size,
            "bundle": f"{base}{stem}.tar.gz",
            "checksum": f"{base}{stem}.tar.sha256",
        }

    def write_catalog(self, catalog: Any) -> None:
        text = catalog if isinstance(catalog, str) else json.dumps(catalog)
        self.catalog_path.write_text(text, encoding="utf-8")

    def default_arguments(self) -> List[str]:
        return [
            self.module,
            CATALOGS[self.module],
            f"{self.module}/output/export",
            SHAPES[self.module],
        ]

    def run(
        self,
        arguments: Optional[List[str]] = None,
        overwrite: Optional[str] = "false",
        key_count: str = "0",
        list_status: int = 0,
        fail_on: str = "",
    ) -> subprocess.CompletedProcess[str]:
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("AWS_", "SCW_")) and name != "OVERWRITE"
        }
        env.update(
            {
                "PATH": f"{self.bin_dir}{os.pathsep}{env['PATH']}",
                "VERSION": VERSION_UNDER_TEST,
                "SCW_ACCESS_KEY": "test-access-key",
                "SCW_SECRET_KEY": "test-secret-key",
                "SCW_BUCKET": BUCKET,
                "SCW_REGION": REGION,
                "FAKE_AWS_LOG": str(self.log),
                "FAKE_AWS_KEY_COUNT": key_count,
                "FAKE_AWS_LIST_STATUS": str(list_status),
                "FAKE_AWS_FAIL_ON": fail_on,
            }
        )
        if overwrite is not None:
            env["OVERWRITE"] = overwrite

        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                *(self.default_arguments() if arguments is None else arguments),
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def calls(self) -> List[Dict[str, Any]]:
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def uploads(self) -> List[Tuple[str, str]]:
        """Destination and content digest of every attempted upload, in order."""
        return [
            (call["operands"][1], call["sha256"])
            for call in self.calls()
            if call["operation"] == "s3 cp"
        ]


def drop_field(field: str) -> Mutation:
    def mutate(catalog: List[Any], export_dir: Path) -> Any:
        del entries_of(catalog)[1][field]
        return catalog

    return mutate


def set_field(field: str, value: Any) -> Mutation:
    def mutate(catalog: List[Any], export_dir: Path) -> Any:
        entries_of(catalog)[1][field] = value
        return catalog

    return mutate


def replace_in_urls(old: str, new: str) -> Mutation:
    def mutate(catalog: List[Any], export_dir: Path) -> Any:
        for entry in entries_of(catalog):
            entry["bundle"] = entry["bundle"].replace(old, new)
            entry["checksum"] = entry["checksum"].replace(old, new)
        return catalog

    return mutate


def without_files(replacement: Any) -> Mutation:
    """An empty catalog whose (lack of) files agrees with it."""

    def mutate(catalog: List[Any], export_dir: Path) -> Any:
        clear(export_dir)
        return replacement

    return mutate


def change_bytes(catalog: List[Any], export_dir: Path) -> Any:
    # Same length, so only the digest can reveal it.
    bundle = sorted(export_dir.glob("*.tar.gz"))[-1]
    bundle.write_bytes(b"X" * bundle.stat().st_size)
    return catalog


def empty_sidecar(catalog: List[Any], export_dir: Path) -> Any:
    sorted(export_dir.glob("*.tar.sha256"))[-1].write_text("", encoding="utf-8")
    return catalog


def wrong_size(catalog: List[Any], export_dir: Path) -> Any:
    entries_of(catalog)[1]["size"] += 1
    return catalog


def missing_bundle(catalog: List[Any], export_dir: Path) -> Any:
    sorted(export_dir.glob("*.tar.gz"))[-1].unlink()
    return catalog


def missing_sidecar(catalog: List[Any], export_dir: Path) -> Any:
    sorted(export_dir.glob("*.tar.sha256"))[-1].unlink()
    return catalog


def uncatalogued_bundle(catalog: List[Any], export_dir: Path) -> Any:
    bundle = export_dir / "extra-bundle.tar.gz"
    bundle.write_bytes(b"extra")
    (export_dir / "extra-bundle.tar.sha256").write_text(
        sha256(bundle) + "\n", encoding="utf-8"
    )
    return catalog


def uncatalogued_sidecar(catalog: List[Any], export_dir: Path) -> Any:
    (export_dir / "extra-bundle.tar.sha256").write_text("0" * 64, encoding="utf-8")
    return catalog


def swapped_checksums(catalog: List[Any], export_dir: Path) -> Any:
    entries = entries_of(catalog)
    first, last = entries[0], entries[-1]
    first["checksum"], last["checksum"] = last["checksum"], first["checksum"]
    return catalog


def object_instead_of_array(catalog: List[Any], export_dir: Path) -> Any:
    return {str(index): item for index, item in enumerate(catalog)}


# Every one of these must be caught before the bucket is contacted at all.
INVALID_ARTIFACTS: Dict[str, Mutation] = {
    "changed bytes": change_bytes,
    "empty sidecar": empty_sidecar,
    "wrong size": wrong_size,
    "other version": set_field("version", "v1.0.0"),
    "URLs of another version": replace_in_urls(VERSION_UNDER_TEST, "v1.0.0"),
    "URLs of another host": replace_in_urls("models.versta.app", "example.invalid"),
    "missing bundle": missing_bundle,
    "missing sidecar": missing_sidecar,
    "uncatalogued bundle": uncatalogued_bundle,
    "uncatalogued sidecar": uncatalogued_sidecar,
    "swapped checksums": swapped_checksums,
    "entry without version": drop_field("version"),
    "entry without size": drop_field("size"),
    "entry without bundle": drop_field("bundle"),
    "entry without checksum": drop_field("checksum"),
    "null bundle": set_field("bundle", None),
    "string at top level": lambda catalog, export_dir: [*catalog, "entry"],
    "null at top level": lambda catalog, export_dir: [*catalog, None],
    "object instead of array": object_instead_of_array,
    "truncated JSON": lambda catalog, export_dir: json.dumps(catalog)[:-1],
    "trailing garbage": lambda catalog, export_dir: json.dumps(catalog) + "]",
    "empty file": without_files(""),
    "empty array": without_files([]),
    "empty group": without_files([[]]),
    "empty groups": without_files([[], []]),
}


class PublishBundlesTest(unittest.TestCase):
    def setUp(self) -> None:
        # Without these, every "refused" assertion below would pass vacuously.
        self.assertTrue(SCRIPT.is_file(), f"{SCRIPT} is missing")
        self.assertIsNotNone(shutil.which("jq"), "jq is required by the publish script")

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self._workspaces = 0

    def _workspace(self, module: str) -> Workspace:
        self._workspaces += 1
        return Workspace(self.root / str(self._workspaces), module)

    def _assert_refused_untouched(
        self, workspace: Workspace, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(workspace.calls(), [])

    def _assert_published(
        self, workspace: Workspace, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        expected = {
            workspace.prefix + path.name: sha256(path)
            for path in workspace.export_dir.glob("*.tar.*")
        }
        self.assertEqual(len(expected), 4)
        expected[workspace.catalog_target] = sha256(workspace.catalog_path)

        uploads = workspace.uploads()
        self.assertEqual(len(uploads), len(expected))
        self.assertEqual(dict(uploads), expected)
        self.assertEqual(uploads[-1][0], workspace.catalog_target)

    def test_publishes_exact_bytes_publicly_with_the_catalog_last(self) -> None:
        for module in SHAPES:
            with self.subTest(module=module):
                workspace = self._workspace(module)

                result = workspace.run()

                self._assert_published(workspace, result)
                calls = workspace.calls()
                self.assertEqual(calls[0]["operation"], "s3api list-objects-v2")
                self.assertEqual(calls[0]["options"]["--bucket"], BUCKET)
                self.assertEqual(
                    calls[0]["options"]["--prefix"], f"{module}/{VERSION_UNDER_TEST}/"
                )
                self.assertEqual(calls[0]["options"]["--query"], "KeyCount")
                for call in calls:
                    self.assertEqual(call["options"]["--endpoint-url"], ENDPOINT)
                    environment = call["environment"]
                    self.assertEqual(
                        environment["AWS_ACCESS_KEY_ID"], "test-access-key"
                    )
                    self.assertEqual(
                        environment["AWS_SECRET_ACCESS_KEY"], "test-secret-key"
                    )
                    self.assertEqual(environment["AWS_DEFAULT_REGION"], REGION)
                    self.assertEqual(
                        environment["AWS_REQUEST_CHECKSUM_CALCULATION"],
                        "when_required",
                    )
                    self.assertEqual(
                        environment["AWS_RESPONSE_CHECKSUM_VALIDATION"],
                        "when_required",
                    )
                    if call["operation"] == "s3 cp":
                        self.assertEqual(call["options"]["--acl"], "public-read")

    def test_invalid_artifact_never_reaches_the_bucket(self) -> None:
        for module in SHAPES:
            for name, mutate in INVALID_ARTIFACTS.items():
                with self.subTest(module=module, artifact=name):
                    workspace = self._workspace(module)
                    workspace.write_catalog(
                        mutate(workspace.catalog, workspace.export_dir)
                    )

                    # Overwrite must not relax any of the verification.
                    result = workspace.run(overwrite="true")

                    self._assert_refused_untouched(workspace, result)

    def test_missing_artifact_parts_never_reach_the_bucket(self) -> None:
        for module in SHAPES:
            with self.subTest(module=module, missing="catalog"):
                workspace = self._workspace(module)
                workspace.catalog_path.unlink()
                self._assert_refused_untouched(workspace, workspace.run())

            with self.subTest(module=module, missing="export directory"):
                workspace = self._workspace(module)
                arguments = workspace.default_arguments()
                arguments[2] = f"{module}/output/absent"
                self._assert_refused_untouched(workspace, workspace.run(arguments))

    def test_catalog_must_have_the_declared_shape(self) -> None:
        for module, other in ((FLAT, "nested"), (NESTED, "flat")):
            for shape in (other, "unknown"):
                with self.subTest(module=module, shape=shape):
                    workspace = self._workspace(module)
                    arguments = [*workspace.default_arguments()[:-1], shape]
                    self._assert_refused_untouched(workspace, workspace.run(arguments))

        with self.subTest(module=NESTED, shape="object as a group"):
            workspace = self._workspace(NESTED)
            pair, single = workspace.catalog
            workspace.write_catalog([{"a": pair[0], "b": pair[1]}, single])
            self._assert_refused_untouched(workspace, workspace.run())

        with self.subTest(module=NESTED, shape="null inside a group"):
            workspace = self._workspace(NESTED)
            pair, single = workspace.catalog
            workspace.write_catalog([[*pair, None], single])
            self._assert_refused_untouched(workspace, workspace.run())

    def test_flat_entries_may_not_share_a_bundle(self) -> None:
        workspace = self._workspace(FLAT)
        first, second = workspace.catalog
        for field in ("bundle", "checksum", "size"):
            second[field] = first[field]
        workspace.write_catalog([first, second])
        # Drop the now unreferenced files: only the duplicate itself is wrong.
        for path in workspace.export_dir.glob(f"{STEMS[FLAT][1]}.tar.*"):
            path.unlink()

        self._assert_refused_untouched(workspace, workspace.run())

    def test_existing_prefix_is_refused_without_explicit_overwrite(self) -> None:
        for module in SHAPES:
            for overwrite in ("false", "", "TRUE", "1", None):
                with self.subTest(module=module, overwrite=overwrite):
                    workspace = self._workspace(module)

                    result = workspace.run(overwrite=overwrite, key_count="1")

                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(
                        [call["operation"] for call in workspace.calls()],
                        ["s3api list-objects-v2"],
                    )

            with self.subTest(module=module, overwrite="true"):
                workspace = self._workspace(module)
                result = workspace.run(overwrite="true", key_count="1")
                self._assert_published(workspace, result)

    def test_unreliable_prefix_listing_is_refused_even_with_overwrite(self) -> None:
        listings = (("0", 255), ("", 0), ("None", 0), ("-1", 0), ("1 key", 0))
        for module in SHAPES:
            for key_count, status in listings:
                for overwrite in ("false", "true"):
                    with self.subTest(
                        module=module,
                        key_count=key_count,
                        status=status,
                        overwrite=overwrite,
                    ):
                        workspace = self._workspace(module)

                        result = workspace.run(
                            overwrite=overwrite,
                            key_count=key_count,
                            list_status=status,
                        )

                        self.assertNotEqual(result.returncode, 0, result.stdout)
                        self.assertEqual(
                            [call["operation"] for call in workspace.calls()],
                            ["s3api list-objects-v2"],
                        )

    def test_failed_file_upload_never_publishes_the_catalog(self) -> None:
        for module in SHAPES:
            for stem in STEMS[module]:
                for suffix in (".tar.gz", ".tar.sha256"):
                    with self.subTest(module=module, file=stem + suffix):
                        workspace = self._workspace(module)
                        target = workspace.prefix + stem + suffix

                        result = workspace.run(fail_on=target)

                        self.assertNotEqual(result.returncode, 0, result.stdout)
                        attempted = [name for name, _ in workspace.uploads()]
                        self.assertIn(target, attempted)
                        self.assertNotIn(workspace.catalog_target, attempted)

    def test_failed_catalog_upload_fails_the_run(self) -> None:
        for module in SHAPES:
            with self.subTest(module=module):
                workspace = self._workspace(module)

                result = workspace.run(fail_on=workspace.catalog_target)

                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertEqual(workspace.uploads()[-1][0], workspace.catalog_target)

    def test_text_to_speech_export_follows_the_same_contract(self) -> None:
        module = "text-to-speech"
        export = f"{module}/output/export"
        arguments = [module, f"{export}/models.json", export, "flat"]
        prefix = f"s3://{BUCKET}/{module}/{VERSION_UNDER_TEST}/"

        def prepare() -> Tuple[Workspace, List[Tuple[str, str]]]:
            """A single-bundle export next to the fake AWS, and its uploads."""
            workspace = self._workspace(FLAT)
            export_dir = workspace.root / export
            export_dir.mkdir(parents=True)
            bundle = export_dir / "supertonic3-bundle.tar.gz"
            bundle.write_bytes(b"archive bytes of supertonic3")
            sidecar = export_dir / "supertonic3-bundle.tar.sha256"
            sidecar.write_text(sha256(bundle), encoding="utf-8")

            # The checked-in catalog, so its real shape has to be accepted.
            checked_in = SCRIPT.parents[2] / module / "models.json"
            (entry,) = json.loads(checked_in.read_text(encoding="utf-8"))
            base = f"https://models.versta.app/{module}/{VERSION_UNDER_TEST}/"
            entry["version"] = VERSION_UNDER_TEST
            entry["size"] = bundle.stat().st_size
            entry["bundle"] = base + bundle.name
            entry["checksum"] = base + sidecar.name
            catalog = export_dir / "models.json"
            catalog.write_text(json.dumps([entry]), encoding="utf-8")
            return workspace, [
                (prefix + bundle.name, sha256(bundle)),
                (prefix + sidecar.name, sha256(sidecar)),
                (f"s3://{BUCKET}/{module}/models.json", sha256(catalog)),
            ]

        for overwrite, key_count in (("false", "0"), ("true", "1")):
            with self.subTest(overwrite=overwrite, key_count=key_count):
                workspace, expected = prepare()
                result = workspace.run(
                    arguments, overwrite=overwrite, key_count=key_count
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(workspace.uploads(), expected)
                listing, *copies = workspace.calls()
                self.assertEqual(
                    listing["options"]["--prefix"], f"{module}/{VERSION_UNDER_TEST}/"
                )
                for call in copies:
                    self.assertEqual(call["options"]["--acl"], "public-read")

        with self.subTest("existing prefix without overwrite"):
            workspace, _ = prepare()
            result = workspace.run(arguments, key_count="1")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertEqual(workspace.uploads(), [])

        for failing in range(2):
            with self.subTest("failed file upload", failing=failing):
                workspace, expected = prepare()
                result = workspace.run(arguments, fail_on=expected[failing][0])
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertEqual(workspace.uploads(), expected[: failing + 1])


if __name__ == "__main__":
    unittest.main()
