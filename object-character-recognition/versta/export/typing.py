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
    script: str  # recognition lane: "latin"/"cj" for v6, V5_SCRIPT_STEMS key for v5


class FileMetadata(TypedDict, total=False):
    name: str
    role: FileRole
    vocab: str
    languages: List[str]
    priority: int


class PackMetadata(TypedDict):
    version: str
    architecture: str
    base_model: str
    metadata: List[FileMetadata]


FoldVariants = Dict[str, List[str]]
