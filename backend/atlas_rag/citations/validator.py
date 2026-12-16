"""Validate generated citations against exact evidence supplied to generation."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.db.models import EvidenceItem
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.reasoning.contracts import EvidenceRef


class CitationValidationError(RuntimeError):
    pass


def validate_citations(
    session: Session,
    *,
    workspace_id: UUID,
    supplied_evidence: tuple[EvidenceRef, ...],
    answer: GroundedAnswer,
) -> tuple[Citation, ...]:
    supplied_ids = {item.evidence_id for item in supplied_evidence}
    seen: set[UUID] = set()
    validated: list[Citation] = []

    if answer.status == "supported" and not answer.citations:
        raise CitationValidationError("Supported answers require at least one citation.")
    if answer.status in {"insufficient", "conflicting"} and answer.citations:
        raise CitationValidationError("Insufficient/conflicting answers must not cite evidence.")

    for citation in answer.citations:
        if citation.evidence_id not in supplied_ids:
            raise CitationValidationError("Citation references evidence outside the supplied context.")
        if citation.evidence_id in seen:
            continue
        evidence = session.scalar(
            select(EvidenceItem).where(
                EvidenceItem.id == citation.evidence_id,
                EvidenceItem.workspace_id == workspace_id,
            )
        )
        if evidence is None:
            raise CitationValidationError("Citation evidence is missing or belongs to another workspace.")
        seen.add(citation.evidence_id)
        validated.append(citation)
    return tuple(validated)
