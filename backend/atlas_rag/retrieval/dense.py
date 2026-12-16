"""Database-side pgvector cosine retrieval for current E5 embeddings."""

from __future__ import annotations

import math
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.db.models import Embedding, EvidenceItem
from atlas_rag.embeddings.engine import EMBEDDING_DIMENSION, EmbeddingEngineError, LocalEmbeddingEngine
from atlas_rag.embeddings.service import get_embedding_engine
from atlas_rag.retrieval.contracts import EvidenceHit

MAX_TOP_K = 100


class DenseRetrievalError(RuntimeError):
    """A query embedding or pgvector retrieval failure."""


def _validate_query_vector(vector: list[float]) -> None:
    if len(vector) != EMBEDDING_DIMENSION:
        raise DenseRetrievalError(
            f"Query embedding dimension was {len(vector)}; expected {EMBEDDING_DIMENSION}."
        )
    if any(not math.isfinite(value) for value in vector):
        raise DenseRetrievalError("Query embedding contains a non-finite value.")
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise DenseRetrievalError(f"Query embedding norm was {norm:.7f}; expected an L2-normalized vector.")


def search_dense(
    session: Session,
    workspace_id: UUID,
    query: str,
    *,
    top_k: int | None = None,
    source_id: UUID | None = None,
    document_id: UUID | None = None,
    engine: LocalEmbeddingEngine | None = None,
    settings: Settings | None = None,
) -> list[EvidenceHit]:
    """Embed a query with E5's query prefix and rank eligible evidence in pgvector."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if not query.strip():
        return []

    config = settings or get_settings()
    limit = config.retrieval_top_k if top_k is None else top_k
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}.")

    embedder = engine or get_embedding_engine()
    try:
        vector = embedder.embed_queries([query])[0]
    except EmbeddingEngineError as error:
        raise DenseRetrievalError(f"The configured E5 query embedding is unavailable: {error}") from error
    _validate_query_vector(vector)

    distance = Embedding.vector.cosine_distance(vector).label("cosine_distance")
    statement = (
        select(EvidenceItem, distance)
        .join(Embedding, Embedding.evidence_id == EvidenceItem.id)
        .where(
            EvidenceItem.workspace_id == workspace_id,
            Embedding.model_id == embedder.model_id,
            Embedding.model_revision == embedder.model_revision,
            Embedding.dimension == EMBEDDING_DIMENSION,
            Embedding.normalized.is_(True),
        )
    )
    if source_id is not None:
        statement = statement.where(EvidenceItem.source_id == source_id)
    if document_id is not None:
        statement = statement.where(EvidenceItem.document_id == document_id)
    try:
        rows = session.execute(
            statement.order_by(distance.asc(), EvidenceItem.id.asc()).limit(limit)
        ).all()
    except (OperationalError, InterfaceError) as error:
        raise DenseRetrievalError("Database retrieval could not be completed.") from error

    hits: list[EvidenceHit] = []
    for evidence, cosine_distance in rows:
        score = max(-1.0, min(1.0, 1.0 - float(cosine_distance)))
        hits.append(
            EvidenceHit(
                evidence_id=evidence.id,
                workspace_id=evidence.workspace_id,
                score=score,
                channel="dense",
                source_id=evidence.source_id,
                document_id=evidence.document_id,
                content=evidence.content,
                provenance=evidence.provenance,
            )
        )
    return hits
