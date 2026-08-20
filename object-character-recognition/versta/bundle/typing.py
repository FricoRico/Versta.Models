from typing import List, TypedDict

from versta.export.typing import FileMetadata


class BundleMetadata(TypedDict):
    version: str
    id: str
    pack: str
    metadata: List[FileMetadata]
