"""Hybrid Dense/BM25 retrieval using Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.retrieval.bm25 import search_bm25
from atlas_rag.retrieval.contracts import (
    EvidenceHit,
    HybridChannelFailure,
    HybridEvidenceHit,
    HybridRetrievalResult,
)
from atlas_rag.retrieval.dense import search_dense

MAX_CANDIDATE_COUNT = 100
MAX_TOP_K = 100


class HybridRetrievalError(RuntimeError):
    """One or both retrieval channels failed in strict hybrid retrieval."""


def _validate_hybrid_bounds(*, top_k: int, candidate_count: int, rrf_k: float) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}.")
    if (
        isinstance(candidate_count, bool)
        or not isinstance(candidate_count, int)
        or not 1 <= candidate_count <= MAX_CANDIDATE_COUNT
    ):
        raise ValueError(
            f"candidate_count must be an integer between 1 and {MAX_CANDIDATE_COUNT}."
        )
    if not isinstance(rrf_k, (int, float)) or isinstance(rrf_k, bool) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive number.")


def fuse_rrf(
    dense_hits: Sequence[EvidenceHit],
    bm25_hits: Sequence[EvidenceHit],
    *,
    rrf_k: float = 60.0,
    candidate_count: int = 100,
    top_k: int = 10,
) -> tuple[HybridEvidenceHit, ...]:
    """Fuse pre-ranked Dense/BM25 hits by rank only."""
    _validate_hybrid_bounds(top_k=top_k, candidate_count=candidate_count, rrf_k=rrf_k)
    if any(hit.channel != "dense" for hit in dense_hits):
        raise ValueError("dense_hits must contain only Dense EvidenceHit results.")
    if any(hit.channel != "bm25" for hit in bm25_hits):
        raise ValueError("bm25_hits must contain only BM25 EvidenceHit results.")
    dense_workspaces = {hit.workspace_id for hit in dense_hits}
    bm25_workspaces = {hit.workspace_id for hit in bm25_hits}
    if len(dense_workspaces) > 1 or len(bm25_workspaces) > 1:
        raise ValueError("ranked hits must belong to a single workspace.")
    if dense_workspaces and bm25_workspaces and dense_workspaces != bm25_workspaces:
        raise ValueError("Dense and BM25 hits must belong to the same workspace.")

    dense_ranked = dense_hits[:candidate_count]
    bm25_ranked = bm25_hits[:candidate_count]
    dense_by_id: dict[UUID, tuple[int, EvidenceHit]] = {}
    for rank, hit in enumerate(dense_ranked, start=1):
        dense_by_id.setdefault(hit.evidence_id, (rank, hit))
    bm25_by_id: dict[UUID, tuple[int, EvidenceHit]] = {}
    for rank, hit in enumerate(bm25_ranked, start=1):
        bm25_by_id.setdefault(hit.evidence_id, (rank, hit))

    evidence_ids = set(dense_by_id) | set(bm25_by_id)
    fused: list[HybridEvidenceHit] = []
    for evidence_id in evidence_ids:
        dense = dense_by_id.get(evidence_id)
        bm25 = bm25_by_id.get(evidence_id)
        dense_rank = dense[0] if dense is not None else None
        bm25_rank = bm25[0] if bm25 is not None else None
        rrf_score = 0.0
        channels: list[object] = []
        if dense_rank is not None:
            rrf_score += 1.0 / (rrf_k + dense_rank)
            channels.append("dense")
        if bm25_rank is not None:
            rrf_score += 1.0 / (rrf_k + bm25_rank)
            channels.append("bm25")

        representative = dense[1] if dense is not None else bm25[1]
        fused.append(
            HybridEvidenceHit(
                evidence_id=evidence_id,
                workspace_id=representative.workspace_id,
                rrf_score=rrf_score,
                dense_rank=dense_rank,
                bm25_rank=bm25_rank,
                dense_score=dense[1].score if dense is not None else None,
                bm25_score=bm25[1].score if bm25 is not None else None,
                channels=tuple(channels),
                source_id=representative.source_id,
                document_id=representative.document_id,
                content=representative.content,
                provenance=representative.provenance,
                bm25_index_version_id=bm25[1].index_version_id if bm25 is not None else None,
            )
        )

    fused.sort(
        key=lambda hit: (
            -hit.rrf_score,
            hit.dense_rank if hit.dense_rank is not None else MAX_CANDIDATE_COUNT + 1,
            hit.bm25_rank if hit.bm25_rank is not None else MAX_CANDIDATE_COUNT + 1,
            hit.evidence_id.int,
        )
    )
    return tuple(fused[:top_k])


# Concise alias for callers that prefer a verb-first API name.
rrf_fuse = fuse_rrf


def search_hybrid(
    session: Session,
    workspace_id: UUID,
    query: str,
    *,
    top_k: int | None = None,
    source_id: UUID | None = None,
    document_id: UUID | None = None,
    candidate_count: int | None = None,
    rrf_k: float | None = None,
    allow_partial: bool = False,
    engine=None,
    settings: Settings | None = None,
) -> HybridRetrievalResult:
    """Run both channels and fuse them with an explicit, observable failure policy."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")

    config = settings or get_settings()
    final_top_k = config.retrieval_top_k if top_k is None else top_k
    candidates = config.hybrid_candidate_count if candidate_count is None else candidate_count
    constant = config.rrf_k if rrf_k is None else rrf_k
    _validate_hybrid_bounds(top_k=final_top_k, candidate_count=candidates, rrf_k=constant)

    dense_hits: list[EvidenceHit] = []
    bm25_hits: list[EvidenceHit] = []
    failures: list[HybridChannelFailure] = []

    try:
        dense_hits = search_dense(
            session,
            workspace_id,
            query,
            top_k=candidates,
            source_id=source_id,
            document_id=document_id,
            engine=engine,
            settings=config,
        )
    except Exception as error:
        failures.append(
            HybridChannelFailure(
                channel="dense",
                error_type=type(error).__name__,
                message=str(error),
            )
        )

    try:
        bm25_hits = search_bm25(
            session,
            workspace_id,
            query,
            top_k=candidates,
            source_id=source_id,
            document_id=document_id,
            settings=config,
        )
    except Exception as error:
        failures.append(
            HybridChannelFailure(
                channel="bm25",
                error_type=type(error).__name__,
                message=str(error),
            )
        )

    if failures and not allow_partial:
        details = "; ".join(
            f"{failure.channel} ({failure.error_type}: {failure.message})"
            for failure in failures
        )
        raise HybridRetrievalError(f"Hybrid retrieval failed: {details}")

    hits = fuse_rrf(
        dense_hits,
        bm25_hits,
        rrf_k=constant,
        candidate_count=candidates,
        top_k=final_top_k,
    )
    return HybridRetrievalResult(hits=hits, failures=tuple(failures))
