# OCR Models (PP-OCRv6, MNN int8)
The Versta app runs on-device OCR with PaddleOCR PP-OCRv6 models in MNN int8 format. This module downloads the official upstream inference models, converts them to ONNX via `paddle2onnx`, converts them to MNN with int8 weight quantization via `MNNConvert`, and produces a pack in `output/paddle-ocr-v6/` with a `metadata.json` ready for bundling and upload to `models.versta.app`.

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

## Provenance
- Upstream models (all Apache-2.0): PP-OCRv6 tiny detector (with folded `half`/`quarter` variants), PP-OCRv6 tiny recognizer (latin script slot), PP-OCRv6 small recognizer (CJ script slot) and the PP-LCNet textline orientation model from the [PaddleX/PaddleOCR model zoo](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/); PP-OCRv5 mobile per-script recognizers (korean, cyrillic, arabic, devanagari, tamil, telugu, thai) from the same zoo; the PULC language classifier from [PaddleClas](https://paddleclas.bj.bcebos.com/models/PULC/); the DocAligner `lcnet050` document-corner model from [DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner) (downloaded as ready ONNX from the [offline-translator mirror](https://offline-translator.davidv.dev/support/1/docaligner_lcnet050.onnx), a byte-stable copy of the Google Drive original).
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
The pack consists of (roles refer to `metadata.json`):

| File | Role | Notes |
| --- | --- | --- |
| `PP-OCRv6_tiny_det_int8.mnn` | detector | full-resolution probability map |
| `PP-OCRv6_tiny_det_half_int8.mnn` | detector | 1/2-resolution map, exact — shipped for live mode (priority 1) |
| `PP-OCRv6_tiny_det_quarter_int8.mnn` | detector | 1/4-resolution map, approximate — stills-only |
| `PP-OCRv6_tiny_rec_int8.mnn` + `PP-OCRv6_tiny_vocab.txt` | recognizer + vocab | latin slot — 47 languages, **no Japanese, no Pali** (the tiny charset deliberately drops kana: ~4k han/kana chars would bloat its 1.1M-param output layer) |
| `PP-OCRv5_latin_v5_rec_int8.mnn` + `PP-OCRv5_latin_v5_vocab.txt` | recognizer + vocab | latin_v5 slot — v5 latin fallback; supplies **pi**, which v6 dropped from the latin slot |
| `PP-OCRv6_small_rec_int8.mnn` + `PP-OCRv6_small_vocab.txt` | recognizer + vocab | CJ script slot — 50 languages, incl. Simplified Chinese, Traditional Chinese and **Japanese** (kana present in charset) |
| `PP-OCRv5_korean_rec_int8.mnn` + `PP-OCRv5_korean_vocab.txt` | recognizer + vocab | korean slot — ko (v5 mobile fallback; v6 has no hangul) |
| `PP-OCRv5_cyrillic_rec_int8.mnn` + `PP-OCRv5_cyrillic_vocab.txt` | recognizer + vocab | cyrillic slot — ru, uk, be, bg, sr, mk, mn, kk, tg, tt, cv, ba, ce, kv, os, ab, … |
| `PP-OCRv5_arabic_rec_int8.mnn` + `PP-OCRv5_arabic_vocab.txt` | recognizer + vocab | arabic slot — ar, fa, ur, sd, … |
| `PP-OCRv5_devanagari_rec_int8.mnn` + `PP-OCRv5_devanagari_vocab.txt` | recognizer + vocab | devanagari slot — hi, mr, ne, sa |
| `PP-OCRv5_tamil_rec_int8.mnn` + `PP-OCRv5_tamil_vocab.txt` | recognizer + vocab | ta slot |
| `PP-OCRv5_telugu_rec_int8.mnn` + `PP-OCRv5_telugu_vocab.txt` | recognizer + vocab | te slot |
| `PP-OCRv5_thai_rec_int8.mnn` + `PP-OCRv5_thai_vocab.txt` | recognizer + vocab | th slot |
| `PULC_int8.mnn` | scriptClassifier | PaddleClas language/script classifier |
| `textline_ori_x0_25_wq8.mnn` | textlineOrientation | PP-LCNet x0.25 |
| `docaligner_lcnet050_int8.mnn` | aligner | DocAligner lcnet050 point-regression model: finds the 4 document corners in a photo; the app dewarps before OCR. Input RGB 256x256; outputs `points` (normalized 4x (x,y)) and `has_obj` |

The `half`/`quarter` detector variants are ONNX graph edits: the DBNet head's 2x2 stride-2 deconvs are folded into 1x1 convolutions with spatially averaged weights, producing the probability map at 1/2 (resp. 1/4) input resolution.

## Language coverage (82 languages)
| Engine / model | Slot | Languages |
| --- | --- | --- |
| PP-OCRv6 small rec (cj) | cj | zh (Simplified Chinese), zt (Traditional Chinese), ja (Japanese) |
| PP-OCRv5 latin rec (latin_v5) | latin_v5 | the full v5 latin list, incl. **pi** |
| PP-OCRv6 tiny rec (latin) | latin | en + 46 more Latin-script languages: af az bs ca cs cy da de es et eu fi fr ga gl hr hu id is it ku la lb lt lv mi ms mt nl no oc pl pt qu rm ro sr sk sl sq sv sw tl tr uz vi |
| PP-OCRv5 korean rec | korean | ko |
| PP-OCRv5 cyrillic rec | cyrillic | ab ba be bg ce cv kk kv ky mk mn mo os ru tg tt uk |
| PP-OCRv5 arabic rec | arabic | ar fa ku ps sd ug ur |
| PP-OCRv5 devanagari rec | devanagari | hi mr ne sa |
| PP-OCRv5 tamil / telugu / thai recs | ta / te / th | ta, te, th |

Each recognizer's `metadata.json` entry carries its lane's `languages` and the `vocab` file name; the advertised `languages` array in `models.json` is the sorted, deduplicated union of all lanes — rebuilt automatically on every bundle.

## Producing the pack
```bash
uv sync
uv run python -m versta.export --output_dir ./output
```

## Bundling the pack
Packs the export output into a deployable tarball (files flat at the archive root, bundle-level `metadata.json` included) after checking every file listed in the pack metadata exists, and refreshes the checked-in `models.json` catalog entry (version, size, `models.versta.app` URLs):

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
