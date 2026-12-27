# speech-recognition/

whisper.cpp speech recognition models for the Versta app. Read the root
`/AGENTS.md` first; it defines the shared Python, typing and CLI conventions
this module follows.

## Module purpose

This module exports pre-quantized whisper.cpp models in native `ggml-*.bin`
format from Hugging Face and bundles them into the tarballs the Versta app
side-loads for on-device speech recognition.

- No conversion step: whisper.cpp publishes models already in the runtime format. Export here means downloading the right file, recording its metadata and packaging it.
- Every model export also downloads the Silero-VAD model (`ggml-silero-v6.2.0.bin` from `ggml-org/whisper-vad`), which the app's speech-recognition pipeline requires alongside the whisper model.
- Dependencies: `huggingface_hub` only. Models come exclusively from Hugging Face (default repo `ggerganov/whisper.cpp`; VAD from `ggml-org/whisper-vad`).

## Tools

Run from within this directory after `uv sync` (dependencies are declared in `pyproject.toml`).

### `versta.export`

Downloads one whisper model variant plus the VAD model and writes
`output/<model-type>/ggml-<model-type>.bin`, `ggml-silero-v6.2.0.bin` and
`metadata.json`:

```bash
uv run python -m versta.export --model ggerganov/whisper.cpp --model-type base-q8_0 --output_dir ./output
```

- `--model`: Hugging Face repository id (default `ggerganov/whisper.cpp`).
- `--model-type`: whisper.cpp variant, used to build the filename `ggml-<model-type>.bin` (e.g. `base-q8_0` (default), `small.en`, `large-v3-turbo-q5_0`). The filename is verified against the repo file listing before downloading.
- `--languages`: supported language codes written to metadata. Defaults to the full 100-language Whisper set from `export/definitions.py`, or `["en"]` for English-only (`.en`) variants.
- Integrity: no hash verification (files carry no published hashes); sizes are recorded best-effort from the Hugging Face API.

### `versta.bundle`

Bundles a previously exported model directory into a tarball plus checksum:

```bash
uv run python -m versta.bundle --input_dir ./output/base-q8_0 --output_dir ./output
```

- `--input_dir` (single): the directory produced by `versta.export` containing the model, VAD model and `metadata.json`. The bundle id is derived from the metadata (`whisper.<variant stem>`), so no id flag is needed.
- Output: `whisper.<variant>` tarball (`.tar.gz` + `.tar.sha256`) stamped with the module version.

### `versta.batch`

Exports every checked-in catalog entry as a distinct bundle and writes the
refreshed catalog:

```bash
uv run python -m versta.batch --version v2.0.0 --input_file models.json --output_dir output/export
```

- `--version` (required): deployment version of the form `vX.Y.Z`, stamped into
  every bundle's model and bundle metadata and into every catalog entry.
- `--input_file`: catalog to export, defaults to `models.json`. It is read-only;
  an `--output_dir` whose catalog would resolve to it is rejected before any
  download. The refreshed catalog is written under `--output_dir`.
- `--output_dir`: defaults to `output/export`; a stale output catalog is
  deleted before exporting.
- Each entry is exported from its catalogued `base_model` and `id` (with the
  Silero-VAD model, as in `versta.export`) in a fresh temporary directory, then
  renamed to its catalogued archive name — the catalog entries' file names are
  kept because the bundler's first-segment id collides between the regular and
  Q4_K variants of the same model size. Only `version`, `size`, `bundle` and
  `checksum` change; `id`, `name`, `base_model`, `architectures` and `languages`
  stay as catalogued.
- Duplicate ids or filenames fail before any download. `models.json` is written
  only after every bundle succeeded, so a failed export leaves no catalog.
- The deploy workflow's publish job fetches `.github/scripts/publish-bundles.sh`
  at the commit SHA and runs it; the script re-verifies the catalog, checksums
  and sizes before uploading without a model list, uploads
  `speech-recognition/models.json` last, and a tag run refuses an existing
  `speech-recognition/<version>/` prefix.

## Conventions specific to this module

- Versioning here differs from the other modules: `version.txt` sits at the module root and is loaded via `versta/version.py` (exposing `VERSION` and `parse_version`). Import `VERSION` from there rather than re-reading the file. `version.txt` remains the single-model CLI default; the batch and deploy inject the caller's `vX.Y.Z` into the export metadata, bundle metadata and catalog.
- The exported `metadata.json` records the model id, filenames, sizes and the supported `languages` list; `models.json` at the module root holds the four app-facing catalog entries — `small-q8_0`, `small-q4_k`, `medium-q8_0`, `medium-q4_k` (Whisper architecture) — pointing at `models.versta.app/speech-recognition/<version>/...`. The Medium entries' version, URLs and size are export inputs whose URLs resolve only after the first deploy that includes them; the deploy recalculates `size` from the built archive.
- Language codes are ISO-639-1 as recognized by the Whisper tokenizer (see `export/definitions.py`), including Cantonese `yue`. Keep that list byte-identical to whisper.cpp's tokenizer table.
- This module has no `language.py`: whisper language handling is a single static list in `export/definitions.py`. Keep it that way.

## Verification

`tests/test_batch.py` uses the stdlib `unittest` runner and fakes only the
Hugging Face client. It exports the checked-in four-entry catalog at an
injected version and asserts the catalogued file names stay distinct, the
sidecars, archive contents, both metadata versions, URLs and sizes match, the
input catalog is untouched, bad versions and an output catalog equal to the
input are rejected before any download, and failures/duplicate names leave no
catalog.

`tests/test_publish_bundles.py` runs the real `.github/scripts/publish-bundles.sh`
with a fake `aws` CLI for both catalog shapes. It asserts exact-byte uploads
are public-read with the catalog last, and that wrong bytes, sizes, versions,
files or shapes, malformed entries and an existing prefix are refused before
the bucket is contacted (`jq` is required, not skipped).

```bash
uv run python -m unittest discover -s tests -v
uv run ruff check . && uv run ruff format --check .
```

Also smoke-check a change with the smallest variant and bundle it:

```bash
uv run python -m versta.export --model-type base-q8_0
uv run python -m versta.bundle --input_dir output/base-q8_0 --keep_intermediates --keep_input
```
