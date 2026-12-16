"""Independent dense and lexical retrieval services."""

from atlas_rag.retrieval.bm25 import (
    BM25IndexBuildError,
    BM25QueryTooBroadError,
    BM25RefreshResult,
    build_bm25_index,
    cleanup_obsolete_bm25_versions,
    search_bm25,
    tokenize_text,
)
from atlas_rag.retrieval.contracts import EvidenceHit
from atlas_rag.retrieval.dense import DenseRetrievalError, search_dense
from atlas_rag.retrieval.hybrid import (
    HybridRetrievalError,
    fuse_rrf,
    rrf_fuse,
    search_hybrid,
)
from atlas_rag.retrieval.contracts import (
    HybridChannelFailure,
    HybridEvidenceHit,
    HybridRetrievalResult,
)

__all__ = [
    "BM25IndexBuildError",
    "BM25QueryTooBroadError",
    "BM25RefreshResult",
    "DenseRetrievalError",
    "EvidenceHit",
    "HybridChannelFailure",
    "HybridEvidenceHit",
    "HybridRetrievalError",
    "HybridRetrievalResult",
    "build_bm25_index",
    "cleanup_obsolete_bm25_versions",
    "fuse_rrf",
    "rrf_fuse",
    "search_bm25",
    "search_dense",
    "search_hybrid",
    "tokenize_text",
]
