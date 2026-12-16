"""Evidence-preserving ranked retrieval results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID


@dataclass(frozen=True)
class EvidenceHit:
    evidence_id: UUID
    workspace_id: UUID
    score: float
    channel: Literal["dense", "bm25"]
    source_id: UUID
    document_id: UUID | None
    content: str
    provenance: dict[str, Any]
    index_version_id: UUID | None = None


@dataclass(frozen=True)
class HybridEvidenceHit:
    """One evidence item fused from Dense and/or BM25 rankings."""

    evidence_id: UUID
    workspace_id: UUID
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None
    dense_score: float | None
    bm25_score: float | None
    channels: tuple[Literal["dense", "bm25"], ...]
    source_id: UUID
    document_id: UUID | None
    content: str
    provenance: dict[str, Any]
    bm25_index_version_id: UUID | None = None


@dataclass(frozen=True)
class HybridChannelFailure:
    channel: Literal["dense", "bm25"]
    error_type: str
    message: str


@dataclass(frozen=True)
class HybridRetrievalResult:
    """Hybrid result plus explicit channel availability."""

    hits: tuple[HybridEvidenceHit, ...]
    failures: tuple[HybridChannelFailure, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.failures
