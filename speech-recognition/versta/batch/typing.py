from typing import List, TypedDict


class CatalogEntry(TypedDict):
    """One speech-recognition entry in the app-facing catalog."""

    id: str
    name: str
    base_model: str
    architectures: List[str]
    size: int
    version: str
    bundle: str
    checksum: str
    languages: List[str]
