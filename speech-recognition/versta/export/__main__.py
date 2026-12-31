import os

from argparse import ArgumentParser, Namespace
from pathlib import Path

from .download import download_model


def parse_args() -> Namespace:
    parser = ArgumentParser(
        os.path.basename(__file__),
        description="""Download a TinyASR speech model and the Silero VAD model from the
        pinned Hugging Face revision and prepare them for bundling. Upstream already
        publishes the INT4 model in the runtime format, so no conversion is needed.
        """,
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="TinyASR speech model id, e.g. 'fr-de'. The model and the VAD model are "
        "verified against the pinned repository listing before downloading.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory where the downloaded model will be written.",
    )

    return parser.parse_args()


def main(model: str, output_dir: Path) -> Path:
    """
    Downloads a single TinyASR model (and its VAD model) and writes it to ``output_dir``.

    Args:
        model (str): TinyASR speech model id, e.g. ``fr-de``.
        output_dir (Path): Directory where the model will be written.

    Returns:
        Path: The directory containing the unpacked models and metadata.
    """
    return download_model(model=model, output_dir=output_dir)


if __name__ == "__main__":
    args = parse_args()
    main(model=args.model, output_dir=args.output_dir)
