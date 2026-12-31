import gzip
import shutil
import tempfile

from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

from .config import UPSTREAM
from .metadata import generate_metadata
from ..version import VERSION

_ASSET_DIR = Path(__file__).resolve().parent


def _download_file(filename: str, local_dir: Path) -> Path:
    """
    Downloads one repository file at the pinned revision into ``local_dir``.

    Args:
        filename (str): Repository path of the file to download.
        local_dir (Path): Directory where the file will be written.

    Returns:
        Path: The local path of the downloaded file.
    """
    print(f"Downloading {UPSTREAM.repo_id}/{filename}")
    return Path(
        hf_hub_download(
            repo_id=UPSTREAM.repo_id,
            filename=filename,
            local_dir=str(local_dir),
            revision=UPSTREAM.revision,
        )
    )


def _gunzip(source: Path, destination: Path) -> None:
    """
    Streams a gzipped file into its uncompressed destination.

    Args:
        source (Path): The gzipped file to read.
        destination (Path): The uncompressed file to write.

    Raises:
        EOFError: When the gzip stream is truncated.
        OSError: When the gzip stream is corrupt.
    """
    with gzip.open(source, "rb") as compressed, destination.open("wb") as output:
        shutil.copyfileobj(compressed, output)


def download_model(model: str, output_dir: Path, version: str = VERSION) -> Path:
    """
    Downloads one TinyASR speech model and its Silero VAD model from the pinned
    upstream revision, unpacks both to their runtime form and writes a metadata.json
    describing the model in the format expected by the Versta speech-recognition
    module.

    Upstream already publishes INT4 models in the runtime format, so nothing is
    converted or re-quantised.

    Args:
        model (str): Speech model id, e.g. ``fr-de``.
        output_dir (Path): Directory where the model directory will be written.
        version (str): Version stamped into the model metadata. Defaults to the module
            ``version.txt`` value; the deploy batch injects the release tag.

    Returns:
        Path: The output directory containing the unpacked models and metadata.

    Raises:
        ValueError: When the model or VAD file is missing at the pinned revision.
        EOFError: When a downloaded gzip stream is truncated.
        OSError: When a downloaded gzip stream is corrupt.
    """
    model_file = UPSTREAM.model_path(model)
    vad_file = UPSTREAM.vad_path()

    available = list_repo_files(UPSTREAM.repo_id, revision=UPSTREAM.revision)
    missing = [name for name in (model_file, vad_file) if name not in available]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} not found in {UPSTREAM.repo_id} "
            f"at revision {UPSTREAM.revision}"
        )

    model_dir = Path(output_dir) / model

    with tempfile.TemporaryDirectory(prefix=f"versta-{model}-") as temporary:
        temp_dir = Path(temporary)
        model_source = _download_file(model_file, temp_dir)
        vad_source = _download_file(vad_file, temp_dir)

        model_target = temp_dir / f"{model}.tzf"
        vad_target = temp_dir / UPSTREAM.vad_filename
        _gunzip(model_source, model_target)
        _gunzip(vad_source, vad_target)

        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(model_target), str(model_dir / model_target.name))
        shutil.move(str(vad_target), str(model_dir / vad_target.name))

    shutil.copyfile(_ASSET_DIR / "LICENSE", model_dir / "LICENSE")
    shutil.copyfile(_ASSET_DIR / "NOTICE", model_dir / "NOTICE")
    generate_metadata(model_dir, model, version)

    print(f"Prepared TinyASR model '{model}' in {model_dir}.")
    return model_dir
