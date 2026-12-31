from dataclasses import dataclass


@dataclass(frozen=True)
class Upstream:
    """Pinned upstream TinyASR repository the runtime models are downloaded from.

    The revision is a full commit SHA, so every published bundle stays matched to
    the runtime revision the app vendors. Look for the models under ``models/`` in
    the repository: one ``<model>.tzf.gz`` per speech model plus
    ``silero_vad.onnx.gz``.
    """

    repo_id: str = "TelegramMessenger/TinyASR"
    revision: str = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
    models_dir: str = "models"
    vad_filename: str = "silero_vad.onnx"

    def model_path(self, model: str) -> str:
        """
        Returns the repository path of a model's gzipped runtime weights.

        Args:
            model (str): Speech model id, e.g. ``fr-de``.

        Returns:
            str: The path relative to the repository root.
        """
        return f"{self.models_dir}/{model}.tzf.gz"

    def vad_path(self) -> str:
        """
        Returns the repository path of the gzipped Silero VAD model.

        Returns:
            str: The path relative to the repository root.
        """
        return f"{self.models_dir}/{self.vad_filename}.gz"


UPSTREAM = Upstream()
