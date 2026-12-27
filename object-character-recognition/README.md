# OCR Models (PP-OCRv6, MNN int8)
The Versta app runs on-device OCR with PaddleOCR PP-OCRv6 models in MNN int8 format. This module downloads the official upstream inference models, converts them to ONNX via `paddle2onnx`, converts them to MNN with int8 weight quantization via `MNNConvert`, and produces a pack in `output/paddle-ocr-v6/` whose model folders each carry their own `metadata.json`, ready for bundling and upload to `models.versta.app`.

### Glyph matte (`versta.train.glyphmatte` + `versta.dataset.glyphmatte`)

Trains and publishes the glyph-matte U-Net (~2 MB int8, four named outputs:
`matte`, `weight`, `foreground`, `background`), bundled into the pack.

One command runs the whole pipeline (downloads the published dataset snapshot
from `huggingface.co/datasets/Neurora/versta-glyphmatte`, trains, exports,
evaluates and cleans intermediates):

    uv run python -m versta.train.glyphmatte

- `uv sync --extra rocm` for AMD (needs a C++ toolchain at train time — on
  immutable distros, prefix with `toolbox run -c glyphmatte`) or
  `--extra cu130` for NVIDIA (no toolbox needed).
- `--keep_intermediates` keeps `output/intermediates/` (dataset snapshot,
  checkpoints, fp32 ONNX); eval defaults to the materialized validation shard.
- Publishing: after the run, the output root mirrors the HF model repo —
  upload `onnx/glyphmatte{,_fp16}.onnx`, `glyphmatte.safetensors` and
  `config.json` to `Neurora/versta-glyphmatte`. Then
  `uv run python -m versta.export --models glyphmatte` converts the fp32 ONNX
  (fetched via `huggingface_hub`) into the pack
  (`--glyphmatte_onnx <path>` works offline before upload).
- The dataset can also be regenerated locally:
  `uv run python -m versta.dataset.glyphmatte` (auto-syncs the pinned
  fonts/word lists on first use) and re-uploaded to the dataset repo.
- Slim variants and other steady-state tunables are config constants, not
  flags: `TRAIN.size`, `TRAIN.dec1` and `LOSS_WEIGHTS` in
  `versta/train/glyphmatte/config.py`.

## Provenance
- Upstream models (all Apache-2.0): PP-OCRv6 tiny detector (with folded `half`/`quarter` variants), PP-OCRv6 tiny recognizer (latin script slot), PP-OCRv6 small recognizer (CJ script slot) and the PP-LCNet textline orientation model from the [PaddleX/PaddleOCR model zoo](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/); PP-OCRv5 mobile per-script recognizers (latin, korean, cyrillic, arabic, devanagari, tamil, telugu, thai) from the same zoo; the PULC language classifier from [PaddleClas](https://paddleclas.bj.bcebos.com/models/PULC/); the DocAligner `lcnet050` document-corner model from [DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner) (downloaded as ready ONNX from the [offline-translator mirror](https://offline-translator.davidv.dev/support/1/docaligner_lcnet050.onnx), a byte-stable copy of the Google Drive original).
- The conversion pipeline is a port of the MIT-licensed scripts by David Ventura from [translator-rs](https://github.com/DavidVentura/translator-rs) (`scripts/convert_ppocr_v6_mnn.py`, `scripts/convert_det_lowres_mnn.py`, `scripts/convert_pulc_language_mnn.sh`).
- The produced files match, byte-for-byte or within int8 rounding, the reference pack published at [offline-translator.davidv.dev/ocr/1/PP-OCRv6](https://offline-translator.davidv.dev/ocr/1/PP-OCRv6/) (MIT), which serves as a golden reference during development.

Pinned toolchain versions: `paddlepaddle 3.0`, `paddle2onnx 2.1` (required for PIR-format models), MNN `3.6.1` (converter built from the vendored source submodule).

## Requirements
Besides [uv](https://docs.astral.sh/uv/), building `MNNConvert` from source needs a C++ toolchain: **GCC (g++) and CMake**. These must be available on PATH (e.g. inside a `toolbox` container on immutable distros). The MNN source is a git submodule pinned to the `3.6.1` release tag — after cloning, run:

```bash
git submodule update --init object-character-recognition/vendor/mnn
```

`MNNConvert` is built automatically on first run (takes ~15 minutes) if no binary is found; pass `--mnnconvert` to use a prebuilt binary instead.

## The pack
The pack groups every model in its own sub-folder (the tar stem without `_infer`), each carrying a self-contained `metadata.json`:

| Folder | Module | Contents |
| --- | --- | --- |
| `PP-OCRv6_tiny_det/` | detector | 3 fold variants: full (`priority` 2), `half` (priority 1, exact, live mode), `quarter` (priority 3, stills-only) |
| `PP-OCRv6_tiny_rec/` | recognizer | latin slot — 47 languages, **no Japanese, no Pali** (the tiny charset deliberately drops kana: ~4k han/kana chars would bloat its 1.1M-param output layer) + `PP-OCRv6_tiny_vocab.txt` |
| `PP-OCRv6_small_rec/` | recognizer | cj slot — zh/zh_hant/ja + full latin + `PP-OCRv6_small_vocab.txt` |
| `latin_PP-OCRv5_mobile_rec/` | recognizer | latin_v5 lane — v5 latin fallback incl. **pi** (dropped by v6) + vocab |
| `korean_PP-OCRv5_mobile_rec/` | recognizer | ko + vocab |
| `cyrillic_PP-OCRv5_mobile_rec/` | recognizer | ru, uk, be, bg, sr, mk, mn, kk, ky, tg, tt, cv, ba, ce, kv, os, ab, av, mo + vocab |
| `arabic_PP-OCRv5_mobile_rec/` | recognizer | ar, fa, ug, ur, ps, ku, sd + vocab |
| `devanagari_PP-OCRv5_mobile_rec/` | recognizer | hi, mr, ne, sa + vocab |
| `ta_PP-OCRv5_mobile_rec/`, `te_PP-OCRv5_mobile_rec/`, `th_PP-OCRv5_mobile_rec/` | recognizer | ta / te / th + vocab |
| `language_classification/` | scriptClassifier | PULC language/script classifier (`PULC_int8.mnn`) |
| `PP-LCNet_x0_25_textline_ori/` | textlineOrientation | PP-LCNet x0.25 (`textline_ori_x0_25_wq8.mnn`) |
| `docaligner_lcnet050/` | aligner | DocAligner lcnet050 point-regression model: finds the 4 document corners in a photo; the app dewarps before OCR. Input RGB 256x256; outputs `points` (normalized 4x (x,y)) and `has_obj` |
| `glyphmatte/` | glyphmatte | Versta glyph mattes (strip head matting, 48px rows) |

The `half`/`quarter` detector variants are ONNX graph edits: the DBNet head's 2x2 stride-2 deconvs are folded into 1x1 convolutions with spatially averaged weights, producing the probability map at 1/2 (resp. 1/4) input resolution.

## Language coverage (83 languages)
| Engine / model | Slot | Languages |
| --- | --- | --- |
| PP-OCRv6 small rec (cj) | cj | zh (Simplified Chinese), zh_hant (Traditional Chinese), ja (Japanese) |
| PP-OCRv5 latin rec (latin_v5) | latin_v5 | the full v5 latin list, incl. **pi** |
| PP-OCRv6 tiny rec (latin) | latin | en + 46 more Latin-script languages: af az bs ca cs cy da de es et eu fi fr ga gl hr hu id is it ku la lb lt lv mi ms mt nl no oc pl pt qu rm ro sr sk sl sq sv sw tl tr uz vi |
| PP-OCRv5 korean rec | korean | ko |
| PP-OCRv5 cyrillic rec | cyrillic | ab av ba be bg ce cv kk kv ky mk mn mo os ru sr tg tt uk |
| PP-OCRv5 arabic rec | arabic | ar fa ku ps sd ug ur |
| PP-OCRv5 devanagari rec | devanagari | hi mr ne sa |
| PP-OCRv5 tamil / telugu / thai recs | ta / te / th | ta, te, th |

A folder's own `metadata.json` carries its `module`, `languages` and `files` (each with `inference`, `priority` and — for recognizers — `vocab`). The bundle-level `metadata.json` at the tar root aggregates per-folder root entries (`{directory, module, languages}`) and the deduped `modules`/`languages` lists; the advertised `languages` array in `models.json` is the sorted, deduplicated union of all lanes — rebuilt automatically on every bundle.

## Producing the pack
```bash
uv sync
uv run python -m versta.export --output_dir ./output
```

## Bundling the pack
Packs the export output into a deployable tarball (each model stays in its own sub-folder, bundle-level `metadata.json` at the archive root). All models must be exported: bundling refuses an incomplete pack, and every file listed in the pack metadata must exist. It then refreshes the checked-in `models.json` catalog entry (version, size, `models.versta.app` URLs):

```bash
uv run python -m versta.bundle
```

Produces `output/paddle-ocr-bundle.tar.gz` (rename before publishing if hosting multiple packs) and `output/paddle-ocr-bundle.tar.sha256`.

## Validating the DocAligner export
`uv sync --group dev` installs onnxruntime + PyMNN, then:

```bash
uv run python -m versta.export.check_docaligner
```

generates synthetic document photos, runs the reference ONNX (CPU ORT) and the exported int8 MNN on them, and asserts the corner points agree (mean < 3 px and max < 8 px on the 256x256 input grid). Note: the PyMNN wheel ships `_mnncengine*.so` with an executable-stack flag that hardened kernels reject (`ImportError: cannot enable executable stack`) — clear the X bit of the ELF `PT_GNU_STACK` header to fix it.
