# object-character-recognition/

PaddleOCR detection/recognition models for the Versta app. Read the root
`/AGENTS.md` first; it defines the shared Python, typing and CLI conventions
this module follows.

## Module purpose

This module exports PaddleOCR models to the on-device runtime format (MNN,
int8 weight-quantized) and bundles them for side-loading into the Versta app.

- Supported upstream: the official PP-OCRv6/PaddleX inference tars (PIR format), the PULC language classifier (PaddleClas, legacy pdmodel format), and the DocAligner `lcnet050` corner-regression model (DocsaidLab; ready ONNX from an HTTP mirror, no tar/paddle2onnx step). The catalog lives in `export/definitions.py` — guard against undocumented formats.
- Five module kinds exist: `detector`, `recognizer`, `scriptClassifier`, `textlineOrientation`, `aligner`. Every model lands in its own pack sub-folder (tar stem minus `_infer`) with a self-contained `metadata.json` (`module`/`languages`/`files`, recognizers also embed their `vocab` file name); the bundle step aggregates these into the tar-root metadata.json (`{directory, module, languages}` per folder) plus top-level `modules`/`languages` lists. Recognizers carry a per-lane character vocabulary (`*_vocab.txt`); the v6 tiny and v6 small tiers have different charsets (tiny drops Japanese kana and Pali — Pali falls back to the PP-OCRv5 latin lane) — always extract each lane's own dictionary from its `inference.yml`. Aligners skip the Paddle toolchain entirely (`pipeline.py` branches on kind).
- Heavy dependencies: `paddlepaddle`, `paddle2onnx` (>=2.1, required for PIR), `onnx`, `pyyaml`, `tqdm`. This module has its own `.venv` (Python 3.11) — do not share environments across modules.
- Native toolchain: `MNNConvert` is built from the vendored MNN source submodule (`vendor/mnn`, pinned to the `3.6.1` release tag) and needs **GCC (g++) and CMake** on PATH. On immutable distros run it inside a toolbox container.

## Tools

Run from within this directory after `uv sync` (dependencies are declared in `pyproject.toml`).

### `versta.export`

Downloads the official upstream tars and converts them to MNN int8, producing the PP-OCRv6 pack:

```bash
uv run python -m versta.export --output_dir ./output
```

- Output lands in `<output_dir>/paddle-ocr-v6/`: one sub-folder per model — `PP-OCRv6_tiny_det/` (three detector variants: full, `half` — exact, shipped for live mode — and `quarter`, stills-only), `PP-OCRv6_tiny_rec/` (latin slot, 47 languages, no Japanese kana or Pali) and `PP-OCRv6_small_rec/` (cj slot, zh/zh_hant/ja + Latin alphabet), eight PP-OCRv5 mobile fallback recognizers (`latin_v5` = Pali, korean, cyrillic, arabic, devanagari, tamil, telugu, thai), and `language_classification/`, `PP-LCNet_x0_25_textline_ori/`, `docaligner_lcnet050/`, `glyphmatte/`. Each folder owns its `metadata.json`, so `--models` re-runs only rewrite their folder.
- Pipeline per model: download tar → extract → `paddle2onnx` (opset 14 for PIR, opset 11 for PULC) → `MNNConvert -f ONNX --bizCode biz --weightQuantBits 8`. Detector variants fold the DBNet head deconvs into 1x1 convolutions (`export/fold_deconv.py`, ported from translator-rs, MIT).
- `--models` restricts the run to specific tar stems; `--mnnconvert` points at a prebuilt converter binary (otherwise the vendored submodule is built on first use); `--keep_intermediates` keeps tars/extracted models/ONNX.

### `versta.train.glyphmatte` + `versta.dataset.glyphmatte`

Training pipeline for the glyph-matte U-Net (`glyphmatte_int8.mnn`, metadata
role `glyphmatte`; four named outputs: matte, weight, foreground, background).

- Dataset synthesis lives in `versta/dataset/glyphmatte/` (`config`,
  `gen_data`, `synth`, `assets`, `materialize`, `parquet`), regenerated only
  when the published snapshot is updated:
  `uv run python -m versta.dataset.glyphmatte`.
- `uv run python -m versta.train.glyphmatte` runs the whole pipeline (HF
  dataset snapshot → train → export → eval → publish); every stage is a
  function in `pipeline.py`. The parquet shards come from the dataset repo
  `Neurora/versta-glyphmatte` via `huggingface_hub.snapshot_download` into
  `output/intermediates/dataset/` (skipped when already present). Training
  needs the `rocm` or `cu130` extra (`uv sync --extra rocm`); ROCm
  additionally needs a C++ toolchain at runtime for MIOpen/HIPRTC — run
  inside a toolbox container on immutable distros.
- Training consumes the downloaded shards (validation comes from the fixed
  `validation-*.parquet` shard); tuning knobs (batch, LR, dataset sizes, loss
  weights, model shape, `--compile`) live in `config.py` — the CLI surface is
  six flags: `--output_dir`, `--keep_intermediates`, `--steps`, `--resume`,
  `--device`, `--seed`. The publishable set lands at the output root
  (ONNX fp32 + fp16, safetensors, config.json → manual HF upload to the
  model repo `Neurora/versta-glyphmatte`); the dataset comes from HF, so no
  dataset re-export step exists.
- MNN conversion stays with `versta.export` — a read-only `glyphmatte` kind in
  MODELS fetched through `huggingface_hub.hf_hub_download` (never a raw
  huggingface.com URL; `--glyphmatte_onnx <path>` overrides it for offline
  runs).

### `versta.bundle`

Bundles a converted OCR pack into one tarball + `.sha256` and refreshes the
checked-in `models.json` catalog entry:

```bash
uv run python -m versta.bundle
```

- `--input_dir` defaults to `output/<PACK_NAME>` (the export pack); every metadata entry is verified (file exists) before bundling. Each model is archived in its own sub-folder; only the bundle-level `metadata.json` sits at the archive root (`{version, id, architecture, base_model, modules, languages, metadata: [...]}`, mirroring the translation module).
- Produces `<output_dir>/<unique_id>-bundle.tar.gz` + `.tar.sha256` and updates `models.json` in place: version (from `versta/version.txt`), tarball size, and `models.versta.app` bundle/checksum URLs. `id`, `name` and `architectures` are preserved; `base_model` and `languages` are rebuilt from the pack (the sorted, deduplicated union of the recognition lanes).
- Stdlib only; the legacy multi-input-dir metadata extraction (`metadata.py`/`language.py`) was removed with the ORT export.
- The catalog is **single-generation**: the app bakes `models.json` at build time, so entry `size`/URLs must match what the models host actually serves, and the entry is repointed (both here and on the host) only when the app's supported bundle generation switches. Bundler runs never add, remove, or stamp entries.

## Conventions specific to this module

- `version.txt` lives at `versta/version.txt` (currently `v1.1.0`), read at import time by each `__main__.py`.
- Entrypoints stay thin: `__main__.py` files contain only the module docstring, `parse_args()` and a `main()` calling into package modules (see the root AGENTS.md CLI pattern); stage/step logic lives in `pipeline.py`, `materialize.py` and friends.
- Package tunables live in per-package `config.py` files (`versta/dataset/glyphmatte/config.py`, `versta/train/glyphmatte/config.py`) — frozen dataclasses/dicts grouped by theme with calibration rationale in docstrings; do not reintroduce scattered module-level constants elsewhere.
- Paddle stack environment quirks (e.g. disabling MKLDNN) belong at process entrypoints (`os.environ` before importing paddle), not scattered through library code.
- Strict typing holds here as everywhere: `export/typing.py` defines the boundary-crossing TypedDicts; extend them when adding fields instead of passing loosely typed dicts.

## Verification

Standalone `unittest` suite (bundle completeness/layout/languages and
per-folder export metadata), run from this directory:

```bash
python3 -B -m unittest discover -s tests -v
```

Smoke-check export with a run restricted to a single model,
e.g. `uv run python -m versta.export --models PP-OCRv6_tiny_det_infer`.

`versta.export.check_docaligner` validates the DocAligner int8 MNN export
against CPU onnxruntime on synthetic document photos (corner points must
agree within a few px on the 256 grid). Its dependencies live in the `dev`
group (`onnxruntime`, `pillow`, `MNN`): `uv sync --group dev`. The PyMNN
wheel ships an execstack-flagged `_mnncengine*.so` — on kernels that reject
it, clear the X bit of the ELF `PT_GNU_STACK` header in-place.
