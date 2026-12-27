from typing import List

from .typing import FoldVariants, ModelSpec

# Folded det variants: folding the final DBNet deconv (ConvTranspose.2) is
# exact (2x2 stride-2 deconv -> 1x1 conv with spatially averaged weights) and
# preserves box scores; it is the variant shipped for live mode. The quarter
# variant additionally folds ConvTranspose.0 through an intervening BN+ReLU,
# which lowers box scores by ~0.11 — kept available for stills-only use.
FOLD_VARIANTS: FoldVariants = {
    "half": ["ConvTranspose.2"],
    "quarter": ["ConvTranspose.2", "ConvTranspose.0"],
}

PACK_NAME = "paddle-ocr-v6"

ARCHITECTURE = "PaddleOCR"
BASE_MODEL = "PaddlePaddle/PP-OCRv6"

# Native PP-OCRv6 script slots: `latin` (tiny rec, 49 languages — no
# Japanese, the tiny charset drops kana) and `cj` (small rec, adds Simplified
# Chinese / Traditional Chinese / Japanese). Every script slot v6 does not
# cover falls back to a PP-OCRv5 mobile rec model (slot -> official
# inference-model stem); `latin_v5` additionally supplies Pali, which v6
# dropped from the latin slot.
V5_SCRIPT_STEMS = {
    "latin_v5": "latin_PP-OCRv5_mobile_rec_infer",
    "korean": "korean_PP-OCRv5_mobile_rec_infer",
    "cyrillic": "cyrillic_PP-OCRv5_mobile_rec_infer",
    "arabic": "arabic_PP-OCRv5_mobile_rec_infer",
    "devanagari": "devanagari_PP-OCRv5_mobile_rec_infer",
    "tamil": "ta_PP-OCRv5_mobile_rec_infer",
    "telugu": "te_PP-OCRv5_mobile_rec_infer",
    "thai": "th_PP-OCRv5_mobile_rec_infer",
}

# Languages each recognition lane can read — Paddle-documented coverage,
# using the project's language codes (ISO 639-1, plus `zh_hant` for
# Traditional Chinese). `models.json` is the sorted union of this table, so
# lanes and catalog can never drift apart.
SLOT_LANGUAGES = {
    # PP-OCRv6 latin (tiny): English + 46 Latin-script languages. Pali (pi)
    # is explicitly unsupported in v6 and covered by the v5 latin lane
    # instead.
    "latin": [
        "en",
        "af",
        "az",
        "bs",
        "ca",
        "cs",
        "cy",
        "da",
        "de",
        "es",
        "et",
        "eu",
        "fi",
        "fr",
        "ga",
        "gl",
        "hr",
        "hu",
        "id",
        "is",
        "it",
        "ku",
        "la",
        "lb",
        "lt",
        "lv",
        "mi",
        "ms",
        "mt",
        "nl",
        "no",
        "oc",
        "pl",
        "pt",
        "qu",
        "rm",
        "ro",
        "sr",
        "sk",
        "sl",
        "sq",
        "sv",
        "sw",
        "tl",
        "tr",
        "uz",
        "vi",
    ],
    # PP-OCRv6 cj (small): simplified + traditional Chinese, Japanese.
    "cj": ["zh", "zh_hant", "ja"],
    # PP-OCRv5 latin (mobile fallback): the v5 latin list; supplies pi, which
    # v6 dropped.
    "latin_v5": [
        "en",
        "af",
        "az",
        "de",
        "es",
        "fi",
        "fr",
        "ga",
        "gl",
        "id",
        "it",
        "lt",
        "lv",
        "mi",
        "ms",
        "nl",
        "no",
        "oc",
        "pl",
        "pt",
        "qu",
        "ro",
        "rm",
        "sq",
        "sw",
        "tl",
        "tr",
        "uz",
        "vi",
        "bs",
        "ca",
        "cs",
        "cy",
        "da",
        "et",
        "eu",
        "hr",
        "hu",
        "is",
        "ku",
        "la",
        "lb",
        "pi",
        "sk",
        "sl",
        "sv",
        "mt",
    ],
    # PP-OCRv5 korean.
    "korean": ["ko", "en"],
    # PP-OCRv5 cyrillic (drops the Paddle-listed ISO 639-3-only languages:
    # ady, kbd, dar, inh, lak, lez, tab, udm, bua, xal, tyv, sah, kaa).
    "cyrillic": [
        "ru",
        "uk",
        "be",
        "bg",
        "sr",
        "mk",
        "mn",
        "kk",
        "ky",
        "tg",
        "tt",
        "cv",
        "ba",
        "ce",
        "kv",
        "os",
        "ab",
        "av",
        "mo",
        "en",
    ],
    # PP-OCRv5 arabic (Balochi=bal is 639-3-only, dropped).
    "arabic": ["ar", "fa", "ug", "ur", "ps", "ku", "sd", "en"],
    # PP-OCRv5 devanagari (drops mai, anp, bho, mag, sat, new, kok, bgc).
    "devanagari": ["hi", "mr", "ne", "sa", "en"],
    # PP-OCRv5 tamil / telugu / thai.
    "tamil": ["ta", "en"],
    "telugu": ["te", "en"],
    "thai": ["th", "en"],
}

MODELS: List[ModelSpec] = (
    [
        {
            "stem": "PP-OCRv6_tiny_det_infer",
            "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_tiny_det_infer.tar",
            "kind": "detector",
            "opset": 14,
            "pir": True,
            "tier": "tiny",
            "script": "",
        },
        {
            "stem": "PP-OCRv6_tiny_rec_infer",
            "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_tiny_rec_infer.tar",
            "kind": "recognizer",
            "opset": 14,
            "pir": True,
            "tier": "tiny",
            "script": "latin",
        },
        {
            "stem": "PP-OCRv6_small_rec_infer",
            "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv6_small_rec_infer.tar",
            "kind": "recognizer",
            "opset": 14,
            "pir": True,
            "tier": "small",
            "script": "cj",
        },
    ]
    + [
        {
            "stem": stem,
            "url": f"https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/{stem}.tar",
            "kind": "recognizer",
            "opset": 14,
            "pir": True,
            "tier": "",
            "script": script,
        }
        for script, stem in V5_SCRIPT_STEMS.items()
    ]
    + [
        {
            "stem": "language_classification_infer",
            "url": "https://paddleclas.bj.bcebos.com/models/PULC/inference/language_classification_infer.tar",
            "kind": "scriptClassifier",
            "opset": 11,
            "pir": False,
            "tier": "",
            "script": "",
        },
        {
            "stem": "PP-LCNet_x0_25_textline_ori_infer",
            "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-LCNet_x0_25_textline_ori_infer.tar",
            "kind": "textlineOrientation",
            "opset": 14,
            "pir": True,
            "tier": "",
            "script": "",
        },
        {
            # DocAligner (DocsaidLab, Apache-2.0): lcnet050 heatmap-regression model that
            # finds the 4 document corners in a photo; the app dewarps before OCR. Not a
            # Paddle model — the URL points at the ready ONNX, so no download tar or
            # paddle2onnx step (opset/pir are unused for the ready-ONNX kinds:
            # aligner and glyphmatte).
            "stem": "docaligner_lcnet050",
            "url": "https://offline-translator.davidv.dev/support/1/docaligner_lcnet050.onnx",
            "kind": "aligner",
            "opset": 0,
            "pir": False,
            "tier": "",
            "script": "",
        },
        {
            # Glyph-matte U-Net trained by versta.train.glyphmatte (synthetic
            # strips + word lists, MIT-ported from translator-rs). The fp32 ONNX
            # is uploaded to HF by hand after each pipeline run; MNN int8
            # conversion happens here like every other model. Fetched through
            # huggingface_hub, never a huggingface.com resolve URL.
            "stem": "glyphmatte",
            "hf": {
                "repo_id": "Neurora/versta-glyphmatte",
                "filename": "onnx/glyphmatte.onnx",
            },
            "kind": "glyphmatte",
            "opset": 0,
            "pir": False,
            "tier": "",
            "script": "",
        },
    ]
)


def folder_name(spec: ModelSpec) -> str:
    """
    Resolves the model's pack sub-folder name: the tar stem without the
    `_infer` suffix.

    Args:
        spec (ModelSpec): The model catalog entry.

    Returns:
        str: The folder name, e.g. "PP-OCRv6_tiny_det" or
        "korean_PP-OCRv5_mobile_rec".
    """
    return spec["stem"].removesuffix("_infer")


def mnn_filename(spec: ModelSpec, variant: str = "") -> str:
    """
    Resolves the output MNN file name for a model spec, matching the names the
    app's OCR catalog expects.

    Args:
        spec (ModelSpec): The model catalog entry.
        variant (str): Folded detector variant ("half"/"quarter") or empty.

    Returns:
        str: The output file name, e.g. "PP-OCRv6_tiny_det_half_int8.mnn".

    Raises:
        ValueError: If the model kind has no naming rule.
    """
    kind = spec["kind"]
    if kind == "detector":
        suffix = f"_{variant}" if variant else ""
        return f"PP-OCRv6_{spec['tier']}_det{suffix}_int8.mnn"
    if kind == "recognizer":
        if spec["tier"]:
            return f"PP-OCRv6_{spec['tier']}_rec_int8.mnn"
        return f"PP-OCRv5_{spec['script']}_rec_int8.mnn"
    if kind == "scriptClassifier":
        return "PULC_int8.mnn"
    if kind == "textlineOrientation":
        return "textline_ori_x0_25_wq8.mnn"
    if kind in ("aligner", "glyphmatte"):
        return f"{spec['stem']}_int8.mnn"
    raise ValueError(f"Unknown model kind: {kind}")


def vocab_filename(spec: ModelSpec) -> str:
    """
    Resolves the vocab (character dictionary) file name for a recognizer.
    Each lane ships its own charset — the v6 tiny lane drops Japanese kana.

    Args:
        spec (ModelSpec): A recognizer model catalog entry.

    Returns:
        str: The vocab file name, e.g. "PP-OCRv6_tiny_vocab.txt" or
        "PP-OCRv5_korean_vocab.txt".
    """
    if spec["kind"] != "recognizer":
        raise ValueError("Vocab files only exist for recognizer models")
    if spec["tier"]:
        return f"PP-OCRv6_{spec['tier']}_vocab.txt"
    return f"PP-OCRv5_{spec['script']}_vocab.txt"
