"""Evidence-preserving ranked retrieval results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID


@dataclass(frozen=True)
class EvidenceHit:
    evidence_id: UUID
    score: float
    channel: Literal["dense", "bm25"]
    source_id: UUID
    document_id: UUID | None
    content: str
    provenance: dict[str, Any]
    index_version_id: UUID | None = None
