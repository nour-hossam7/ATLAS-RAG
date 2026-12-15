"""Bounded, idempotent vector generation for persisted evidence records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from atlas_rag.core.config import get_settings
from atlas_rag.db.models import Embedding, EvidenceItem
from atlas_rag.embeddings.engine import EMBEDDING_DIMENSION, LocalEmbeddingEngine

MAX_EVIDENCE_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbeddingRunResult:
    processed: int
    batches: int
    model_id: str
    model_revision: str
    dimension: int = EMBEDDING_DIMENSION


@lru_cache(maxsize=1)
def get_embedding_engine() -> LocalEmbeddingEngine:
    """Return the one process-wide lazy model wrapper; weights load on first inference only."""
    return LocalEmbeddingEngine(get_settings())


def _pending_evidence(
    session: Session,
    engine: LocalEmbeddingEngine,
    limit: int,
    evidence_ids: Sequence[UUID] | None,
) -> list[EvidenceItem]:
    current_vector = (
        select(Embedding.id)
        .where(
            Embedding.evidence_id == EvidenceItem.id,
            Embedding.model_id == engine.model_id,
            Embedding.model_revision == engine.model_revision,
            Embedding.dimension == EMBEDDING_DIMENSION,
            Embedding.normalized.is_(True),
        )
        .exists()
    )
    statement = select(EvidenceItem).where(~current_vector)
    if evidence_ids is not None:
        if not evidence_ids:
            return []
        statement = statement.where(EvidenceItem.id.in_(evidence_ids))
    statement = statement.order_by(EvidenceItem.created_at, EvidenceItem.id).limit(limit)
    return list(session.scalars(statement).all())


def _persist_batch(
    session: Session,
    evidence: Sequence[EvidenceItem],
    vectors: Sequence[Sequence[float]],
    engine: LocalEmbeddingEngine,
) -> None:
    if len(evidence) != len(vectors):
        raise ValueError("Embedding count must match evidence count before persistence.")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"Embedding dimension must be {EMBEDDING_DIMENSION} before persistence.")
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Embedding values must all be finite before persistence.")
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError("Embedding vectors must be L2-normalized before persistence.")
    statement = insert(Embedding).values(
        [
            {
                "evidence_id": item.id,
                "model_id": engine.model_id,
                "model_revision": engine.model_revision,
                "dimension": EMBEDDING_DIMENSION,
                "normalized": True,
                "vector": list(vector),
            }
            for item, vector in zip(evidence, vectors, strict=True)
        ]
    )
    statement = statement.on_conflict_do_update(
        index_elements=[Embedding.evidence_id, Embedding.model_id, Embedding.model_revision],
        set_={
            "dimension": statement.excluded.dimension,
            "normalized": statement.excluded.normalized,
            "vector": statement.excluded.vector,
        },
    )
    session.execute(statement)
    session.commit()


def embed_missing_evidence(
    session: Session,
    *,
    engine: LocalEmbeddingEngine | None = None,
    batch_size: int | None = None,
    max_batches: int | None = None,
    evidence_ids: Sequence[UUID] | None = None,
) -> EmbeddingRunResult:
    """Embed evidence lacking the active model/config revision in atomic bounded batches.

    Each successful batch commits independently. If a later inference or persistence step
    fails, committed batches remain valid and the next invocation resumes at missing rows.
    """
    engine = engine or get_embedding_engine()
    limit = batch_size if batch_size is not None else engine.settings.embedding_batch_size
    if not 1 <= limit <= MAX_EVIDENCE_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {MAX_EVIDENCE_BATCH_SIZE}.")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be a positive integer when provided.")

    processed = 0
    batches = 0
    while max_batches is None or batches < max_batches:
        evidence = _pending_evidence(session, engine, limit, evidence_ids)
        if not evidence:
            break
        try:
            vectors = engine.embed_passages([item.content for item in evidence], batch_size=limit)
            _persist_batch(session, evidence, vectors, engine)
        except Exception:
            session.rollback()
            raise
        processed += len(evidence)
        batches += 1
    return EmbeddingRunResult(
        processed=processed,
        batches=batches,
        model_id=engine.model_id,
        model_revision=engine.model_revision,
    )
