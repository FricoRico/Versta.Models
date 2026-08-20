from typing import NotRequired, Dict, List, Literal, TypedDict

ModelKind = Literal[
    "detector",
    "recognizer",
    "scriptClassifier",
    "textlineOrientation",
    "aligner",
    "glyphmatte",
]

FileRole = Literal[
    "detector",
    "recognizer",
    "scriptClassifier",
    "textlineOrientation",
    "keys",
    "aligner",
    "glyphmatte",
]


class HfSource(TypedDict):
    repo_id: str
    filename: str


class ModelSpec(TypedDict):
    stem: str
    url: NotRequired[str]
    hf: NotRequired[HfSource]
    kind: ModelKind
    opset: int
    pir: bool
    tier: str
    script: str


class FileMetadata(TypedDict, total=False):
    name: str
    role: FileRole
    script: str
    priority: int


class PackMetadata(TypedDict):
    version: str
    architecture: str
    base_model: str
    metadata: List[FileMetadata]


FoldVariants = Dict[str, List[str]]
