# speech-recognition/

TinyASR speech recognition models for the Versta app. Read the root
`/AGENTS.md` first; it defines the shared Python, typing and CLI conventions
this module follows.

## Module purpose

This module exports TinyASR INT4 speech models from Hugging Face and bundles
them into the tarballs the Versta app side-loads for on-device speech
recognition.

- No conversion step: upstream publishes the models already in the runtime format. Export here means downloading the right files, unpacking them, recording their metadata and packaging them.
- Every model export also downloads the Silero VAD model (`silero_vad.onnx.gz`) that upstream ships beside the models, which the tinyasr runtime requires alongside the ASR model.
- Source: only the official `TelegramMessenger/TinyASR` Hugging Face repository, pinned in `versta/export/config.py` to the full commit SHA `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Never pin a branch name. Every listing and download uses that repo and revision, so a catalog edit cannot redirect downloads.
- Dependencies: `huggingface_hub` only.

## Runtime load form

The bundle ships the uncompressed `.tzf` model and `silero_vad.onnx`. The
published `tinyasr` 0.1.0 crate documents this in `include/tinyasr.h`:

> the recognizer (.tzf, int4, uncompressed; …) and silero_vad.onnx (v5 or v6)

That header and its loader accept TZF1 through TZF7; all 38 pinned models unpack
to TZF3 through TZF7. The model card itself does not state a load form. The
format tags and the crate predating the pin were checked when the pin was
recorded; re-confirm against the runtime revision the app vendors.

## Licences

- TinyASR models and float32 checkpoints: Apache License 2.0. `versta/export/LICENSE` is byte-identical to the pinned repository's `LICENSE` (no final newline).
- The upstream model card states: "tinyasr, including the quantized models in `models/` and float32 checkpoints in `checkpoints/`, is licensed under the Apache License 2.0", with YODAS v3 attribution.
- Silero VAD: MIT. `versta/export/NOTICE` records the source repository and revision, quotes the model card's License and Attribution sections, and carries the full Silero MIT text.

Export copies both files into each model directory, so every bundle carries
them.

## Tools

Run from within this directory after `uv sync` (dependencies are declared in `pyproject.toml`).

### `versta.export`

Downloads one TinyASR speech model plus the VAD model, unpacks both and writes
`<model>/<model>.tzf`, `<model>/silero_vad.onnx`, `LICENSE`, `NOTICE` and
`metadata.json`:

```bash
uv run python -m versta.export --model fr-de --output_dir ./output
```

- `--model` (required): upstream model id, e.g. `fr-de`. The model and VAD file are verified against the pinned repository listing before downloading.
- `--output_dir`: defaults to `output`.
- The downloaded `.gz` files and the Hugging Face cache stay in a temporary directory and never reach the output.
- Integrity: downloads are not hash-checked; the pinned commit and gzip's CRC are the safeguards.

### `versta.bundle`

Bundles a previously exported model directory into a tarball plus checksum:

```bash
uv run python -m versta.bundle --input_dir ./output/fr-de --output_dir ./output
```

- `--input_dir` (single): the directory produced by `versta.export`. The full model id is read from `metadata.json`, so models sharing a first segment (the four `en-*` models) keep distinct ids.
- Output: `tinyasr.<model>-bundle.tar.gz` plus `tinyasr.<model>-bundle.tar.sha256`, stamped with the module version.
- The staging directory is not cleared between models; each bundle archives only its own metadata and model directory, so a kept-intermediates run cannot leak files into the next model.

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
- Each entry is exported from its `id` against the pinned source (with the
  Silero VAD model, as in `versta.export`) in a fresh temporary directory, then
  moved to its catalogued archive name. Only `version`, `size`, `bundle` and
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
- `models.json` at the module root holds one app-facing catalog entry per upstream model (38 at the pinned revision), each with `architectures: ["TinyASR"]`, `base_model: "TelegramMessenger/TinyASR"`, and `languages` exactly the codes in the model's filename (e.g. `fr-de` gives `["fr", "de"]`). No Whisper entries remain. Seed `size` values are the upstream model plus VAD compressed bytes; batch recalculates them from the built archive.
- The exported `metadata.json` records the model id, version, repo, languages, `["TinyASR"]` and `files.inference.model`/`files.inference.vad`; the bundle metadata keeps `modules: ["recognition"]`.
- Runtime language codes differ from the model names for `zh`, `ku`, `uz`, `ar`, `bg-sr-hr-bs-sl-mk`, `hi-mr-ur`, `ja` and `nl-sv-no-da-is-af`. The catalog keeps the filename codes; the consumer of these models must map them to the runtime codes, because the runtime silently ignores codes a model lacks.

## Verification

`tests/test_batch.py` uses the stdlib `unittest` runner and fakes only the
Hugging Face client. It exports the checked-in 38-entry catalog at an injected
version, asserts every listing and download uses the pinned repo and revision
even when a catalog entry's `base_model` is altered, and checks the uncompressed
model, VAD, both metadata files, `LICENSE`, `NOTICE`, URLs, sizes and versions.
It also covers kept intermediates, bad versions, duplicate ids or filenames and
an output catalog equal to the input being rejected before any download, and a
failed export leaving no catalog.

`tests/test_publish_bundles.py` runs the real `.github/scripts/publish-bundles.sh`
with a fake `aws` CLI for both catalog shapes. It asserts exact-byte uploads
are public-read with the catalog last, and that wrong bytes, sizes, versions,
files or shapes, malformed entries and an existing prefix are refused before
the bucket is contacted (`jq` is required, not skipped).

```bash
uv run python -m unittest discover -s tests -v
uv run ruff check . && uv run ruff format --check .
```

Also smoke-check a change with one real model and bundle it:

```bash
uv run python -m versta.export --model fr-de
uv run python -m versta.bundle --input_dir output/fr-de --keep_intermediates --keep_input
```
