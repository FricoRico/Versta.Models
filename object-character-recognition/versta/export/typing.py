from typing import NotRequired, Dict, List, Literal, TypedDict

ModelKind = Literal[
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


class FolderFile(TypedDict):
    inference: str
    vocab: NotRequired[str]
    priority: int


class FolderMetadata(TypedDict):
    module: ModelKind
    languages: List[str]
    files: List[FolderFile]


FoldVariants = Dict[str, List[str]]
