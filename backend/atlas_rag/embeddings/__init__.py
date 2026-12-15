"""Local embedding model execution and evidence-vector persistence."""

from atlas_rag.embeddings.engine import (
    EmbeddingEngineError,
    LocalEmbeddingEngine,
    select_embedding_device,
)
from atlas_rag.embeddings.service import EmbeddingRunResult, embed_missing_evidence, get_embedding_engine

__all__ = [
    "EmbeddingEngineError",
    "EmbeddingRunResult",
    "LocalEmbeddingEngine",
    "embed_missing_evidence",
    "get_embedding_engine",
    "select_embedding_device",
]
