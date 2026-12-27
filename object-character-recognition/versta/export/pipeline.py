from pathlib import Path
from typing import List

from huggingface_hub import hf_hub_download

from .convert_mnn import convert_to_mnn
from .convert_paddle import convert_to_onnx
from .definitions import (
    FOLD_VARIANTS,
    SLOT_LANGUAGES,
    folder_name,
    mnn_filename,
    vocab_filename,
)
from .download import download_file, extract_tar
from .fold_deconv import fold_variant_graph
from .metadata import write_folder_metadata
from .typing import FolderFile, FolderMetadata, HfSource, ModelSpec
from .vocab import write_vocab

DET_PRIORITIES = {"": 2, "half": 1, "quarter": 3}


def fetch_hf_onnx(source: HfSource, dest_dir: Path) -> Path:
    """Fetches a ready ONNX from the HF hub (etag-cached downloads).

    Args:
        source (HfSource): The HF repo + filename pair.
        dest_dir (Path): Local dir mirroring the repo layout.

    Returns:
        Path: The downloaded ONNX path.
    """
    return Path(
        hf_hub_download(
            repo_id=source["repo_id"],
            filename=source["filename"],
            local_dir=dest_dir / "hf" / source["repo_id"].replace("/", "--"),
        )
    )


def spec_languages(spec: ModelSpec) -> List[str]:
    """
    Resolves the languages a model can read. Recognizers carry their lane's
    documented list; all other modules are language-agnostic ("*").

    Args:
        spec (ModelSpec): The model catalog entry.

    Returns:
        List[str]: Lane language codes, or ["*"].
    """
    if spec["kind"] == "recognizer":
        return SLOT_LANGUAGES[spec["script"]]
    return ["*"]


def convert_model(
    spec: ModelSpec,
    work_dir: Path,
    pack_dir: Path,
    mnnconvert: Path,
) -> Path:
    """
    Runs the full conversion chain for a single model: download, extract,
    paddle2onnx, MNNConvert — plus detector fold variants and recognizer
    vocab. Outputs land in the model's own pack sub-folder together with its
    self-contained metadata.json.

    Args:
        spec (ModelSpec): The model catalog entry.
        work_dir (Path): Scratch directory for tars, extracted models and ONNX.
        pack_dir (Path): The pack output directory.
        mnnconvert (Path): The MNNConvert binary.

    Returns:
        Path: The model's pack sub-folder.
    """
    downloads = work_dir / "downloads"
    folder = pack_dir / folder_name(spec)
    folder.mkdir(parents=True, exist_ok=True)

    # Drop any previous metadata first: a failed re-run must not leave valid
    # metadata beside a possibly half-written model.
    stale_metadata = folder / "metadata.json"
    if stale_metadata.exists():
        stale_metadata.unlink()

    files: List[FolderFile] = []

    if spec["kind"] in ("aligner", "glyphmatte"):
        # Non-Paddle models ship as ready ONNX: no tar extraction or
        # paddle2onnx step. Glyphmatte is fetched via huggingface_hub from the
        # published HF repo; the docaligner comes from a plain HTTP mirror.
        if "hf" in spec:
            onnx_path = fetch_hf_onnx(spec["hf"], downloads)
        elif "url" in spec:
            onnx_path = download_file(spec["url"], downloads / f"{spec['stem']}.onnx")
        else:  # pragma: no cover - catalogue invariant
            raise ValueError(f"{spec['stem']}: spec needs a url or hf source")
        mnn_path = convert_to_mnn(mnnconvert, onnx_path, folder / mnn_filename(spec))
        print(mnn_path)
        files.append(FolderFile(inference=mnn_path.name, priority=1))
    else:
        extracted = work_dir / "extracted"

        tar_path = download_file(spec["url"], downloads / f"{spec['stem']}.tar")
        extract_tar(tar_path, extracted)
        model_dir = extracted / spec["stem"]
        onnx_path = work_dir / "onnx" / f"{spec['stem']}.onnx"
        convert_to_onnx(spec, model_dir, onnx_path)

        mnn_path = convert_to_mnn(mnnconvert, onnx_path, folder / mnn_filename(spec))
        print(mnn_path)
        files.append(
            FolderFile(
                inference=mnn_path.name,
                priority=DET_PRIORITIES[""] if spec["kind"] == "detector" else 1,
            )
        )

        if spec["kind"] == "detector":
            for variant, deconvs in FOLD_VARIANTS.items():
                folded_onnx = work_dir / "onnx" / f"{spec['stem']}_{variant}.onnx"
                fold_variant_graph(onnx_path, deconvs, folded_onnx)
                folded_mnn = convert_to_mnn(
                    mnnconvert, folded_onnx, folder / mnn_filename(spec, variant)
                )
                files.append(
                    FolderFile(
                        inference=folded_mnn.name, priority=DET_PRIORITIES[variant]
                    )
                )
                print(folded_mnn)

        if spec["kind"] == "recognizer":
            vocab_path = folder / vocab_filename(spec)
            count = write_vocab(model_dir / "inference.yml", vocab_path)
            files[0]["vocab"] = vocab_path.name
            print(f"{vocab_path} ({count} entries)")

    metadata_path = write_folder_metadata(
        folder,
        FolderMetadata(
            module=spec["kind"],
            languages=spec_languages(spec),
            files=files,
        ),
    )
    print(metadata_path)
    return folder
