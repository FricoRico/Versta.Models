# text-to-speech/

Supertonic 3 text-to-speech models for the Versta app. Read the root
`/AGENTS.md` first; it defines the shared Python, typing and CLI conventions
this module follows.

## Module purpose

This module ships one path:

- **Supertonic 3 → MNN int8** (`versta/tts/`, bundle v2.0.0): the shipped
  voice bundle — 4-stage MNN conversion, seeded numerics verification,
  OpenRAIL-compliant bundling, feed entry, conversion ledger. Usage and
  gates: `README.md`.

- Heavy dependencies: `onnxruntime`, `huggingface_hub`, `numpy`. Pin style stays `>=,<` per the root conventions.
- `vendor/mnn` pins MNN at tag 3.6.1 (the NEU-64-validated version) and provides the MNNConvert build the Supertonic 3 converter drives.

## Tools

The CLI is a dispatcher, run from within this directory after `uv sync`
(dependencies are declared in `pyproject.toml`):

```bash
uv run python -m versta.tts <convert|verify|bundle|record|feed> [args]
```

With no subcommand (or an unknown one) it prints usage and exits 2.

### `versta.tts convert`

Downloads the pinned upstream revision, verifies the byte-identical
passthroughs by sha256, and runs MNNConvert per stage (fp32 + fp16 +
int8-weight). Fails closed on any upstream content drift.

### `versta.tts verify`

Seeded numerics comparison of the MNN outputs against the ONNX fp32
reference (SNR/cosine per stage, LSD/spectral-r on wav) against the
threshold table calibrated on the NEU-64 spike data. Fails closed.

### `versta.tts bundle`

Assembles `supertonic3-bundle.tar.gz` (+ `.sha256`) with `metadata.json`,
`LICENSE`, the generated README/NOTICE (OpenRAIL obligations), and runs the
bundle-lint gate (required files, ≤ 120 MB int8 cap).

### `versta.tts record`

Appends the shipped version to the checked-in conversion ledger
(`evals/ledger/supertonic3.json`). It refuses a failed gate without an
explicit `--override_reason`.

### `versta.tts feed`

Generates/merges the `supertonic3` entry of `models.json` (62 voice rows,
canonical order pinned by the app-side feed test). The merge is idempotent
and raises on a non-array feed.

## Conventions specific to this module

- `version.txt` lives at `versta/version.txt` and is read at import time (currently `v2.0.0`). Bump it when the bundle format or metadata schema changes.
- Package tunables and gates live in `versta/tts/config.py`; argparse `default=` values reference `sources.py`/`config.py` constants.
- The bundle id `supertonic3`, the bundle filename, the ledger path/schema and the `output/supertonic3`/`.cache/supertonic3` defaults are contract items with the app and the published feed — do not rename them.
- Strict typing holds here as everywhere: use the `versta/tts/typing.py` TypedDicts, no loosely typed dicts crossing function boundaries.

## Verification

- `tests/` carries a pytest suite (`uv run pytest tests/`) covering the
  metadata contract, feed row order, bundle lint/tarball, conversion,
  sources and ledger/record behavior. Extend it with any schema touch.
- The numerics gate (`versta.tts verify`) is the behavioral check for
  conversion changes; it runs seeded and fails closed.
- The full `convert → verify → bundle` run needs the `vendor/mnn`
  MNNConvert build and a Hugging Face download; run it as a manual check.
