from typing import List, TypedDict

from versta.export.typing import FileMetadata


class BundleMetadata(TypedDict):
    version: str
    id: str
    architecture: str
    base_model: str
    metadata: List[FileMetadata]
