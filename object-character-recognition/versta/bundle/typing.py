from typing import List, TypedDict


class RootEntry(TypedDict):
    directory: str
    module: str
    languages: List[str]


class BundleMetadata(TypedDict):
    version: str
    id: str
    architecture: str
    base_model: str
    modules: List[str]
    languages: List[str]
    metadata: List[RootEntry]
