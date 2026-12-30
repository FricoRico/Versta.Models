# text-to-speech/

Supertonic 3 text-to-speech models for the Versta app. Read the root
`/AGENTS.md` first; it defines the shared Python, typing and CLI conventions
this module follows.

## Module purpose

This module ships one path:

- **Supertonic 3 → MNN int8** (`versta/`, bundle v2.0.0): the shipped
  voice bundle — 4-stage MNN conversion, seeded numerics verification,
  OpenRAIL-compliant bundling, feed entry, conversion ledger. Usage and
  gates: `README.md`.

- Heavy dependencies: `onnxruntime`, `huggingface_hub`, `numpy`, and the `mnn` 3.6-series bindings on Linux (`mnn>=3.6,<3.7; sys_platform == 'linux'`) that `versta.verify` imports. Pin style stays `>=,<` per the root conventions.
- `vendor/mnn` pins MNN at tag 3.6.1 (the NEU-64-validated version) and provides the MNNConvert build the Supertonic 3 converter drives.
- The upstream commit is pinned once as `UPSTREAM_REVISION` in `versta/sources.py`. The deploy reads it, accepts no revision input and never reads a branch or tag name; bump it and the passthrough hashes in one reviewed diff.

## Tools

Each tool is its own package, run from within this directory after `uv sync`
(dependencies are declared in `pyproject.toml`):

```bash
uv run python -m versta.convert [args]
uv run python -m versta.verify [args]
uv run python -m versta.bundle [args]
uv run python -m versta.record [args]
uv run python -m versta.feed [args]
```

### `versta.convert`

Downloads the pinned upstream revision, verifies the byte-identical
passthroughs by sha256, and runs MNNConvert per stage (fp32 + fp16 +
int8-weight). Fails closed on any upstream content drift.

### `versta.verify`

Seeded numerics comparison of the MNN outputs against the ONNX fp32
reference (SNR/cosine per stage, LSD/spectral-r on wav) against the
threshold table calibrated on the NEU-64 spike data. Fails closed.

### `versta.bundle`

Assembles `supertonic3-bundle.tar.gz` (+ `.sha256`) in the two-level STT
layout: a root `metadata.json` bundle manifest plus the model tree under
`supertonic3/` (the four `.mnn` stages, `tts.json`,
`unicode_indexer.json`, `voice_styles/`, `LICENSE`, the generated
README/NOTICE, and the model `metadata.json`). Runs the bundle-lint gate
(required files, ≤ 120 MB int8 cap).

### `versta.record`

Appends the shipped version to the checked-in conversion ledger
(`evals/ledger/supertonic3.json`). It refuses a failed gate without an
explicit `--override_reason`.

### `versta.feed`

Generates/merges the `supertonic3` entry of `models.json` (62 voice rows,
canonical order pinned by the app-side feed test). The merge is idempotent
and raises on a non-array feed.

## Conventions specific to this module

- `version.txt` lives at `versta/version.txt` and is read at import time (currently `v2.0.0`). Bump it when the bundle format or metadata schema changes.
- Package tunables and gates live in `versta/config.py`; argparse `default=` values reference `sources.py`/`config.py` constants.
- The bundle id `supertonic3`, the bundle filename, the ledger path/schema and the `output/supertonic3`/`.cache/supertonic3` defaults are contract items with the app and the published feed — do not rename them.
- Strict typing holds here as everywhere: use the `versta/typing.py` TypedDicts, no loosely typed dicts crossing function boundaries.

## Verification

- `tests/` carries a pytest suite (`uv run pytest tests/`) covering the
  metadata contract, feed row order, bundle lint/tarball, conversion,
  sources and ledger/record behavior. Extend it with any schema touch.
- The `mnn` bindings are declared only on Linux. Only
  `test_supertonic3_verify.py::test_real_mnn_bindings_match_the_vendored_series`
  imports them; it runs where they are declared and fails rather than skipping
  when they are missing.
- The numerics gate (`versta.verify`) is the behavioral check for
  conversion changes; it runs seeded and fails closed.
- The full `convert → verify → bundle` run needs the `vendor/mnn`
  MNNConvert build and a Hugging Face download; run it as a manual check.

## Deployment

`.github/workflows/deploy-text-to-speech.yml` publishes the bundle at the
tag (or manual) version. Its keyless `build` job syncs the module, imports
the MNN 3.6-series bindings, converts `UPSTREAM_REVISION`, runs the numerics
gate, builds the bundle with `--version`, and merges a copy of `models.json`
with `versta.feed`. It keeps `conversion-record.json` and
`verification.json` as run artifacts for a later `versta.record`, but the
deploy itself never runs `record`, changes the checked-in ledger/catalog or
commits anything back. The separate publish job re-verifies and uploads the
bundle, its `.sha256` and then the catalog through the shared
`publish-bundles.sh` (`flat` shape). A tag run never overwrites; a manual
run may set `overwrite`, and if that version's
`text-to-speech/<version>/` prefix already exists the files are replaced by
freshly built bytes whose sha256 would differ from an earlier ledger entry.
