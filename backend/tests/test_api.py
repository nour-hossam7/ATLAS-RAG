"""FastAPI Ask and citation validation coverage."""

from __future__ import annotations

from uuid import uuid4

import pytest

from atlas_rag.citations.validator import CitationValidationError, validate_citations
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.reasoning.contracts import EvidenceRef


def _evidence(workspace_id):
    evidence_id = uuid4()
    return evidence_id, EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        source_id=uuid4(),
        kind="retrieval_text",
        text="A valid evidence fact.",
        provenance={"kind": "pdf", "page": 1},
    )


def test_citation_validator_accepts_exact_supplied_evidence() -> None:
    workspace_id = uuid4()
    evidence_id, evidence = _evidence(workspace_id)
    answer = GroundedAnswer(
        status="supported",
        answer="Supported.",
        citations=(Citation(evidence_id=evidence_id, label="page 1"),),
        language="en",
    )
    class Session:
        def scalar(self, statement):
            return object()
    session = Session()
    validated = validate_citations(
        session,
        workspace_id=workspace_id,
        supplied_evidence=(evidence,),
        answer=answer,
    )
    assert len(validated) == 1
    assert validated[0].evidence_id == evidence_id


def test_citation_validator_rejects_cross_supplied_and_unknown() -> None:
    workspace_id = uuid4()
    evidence_id, evidence = _evidence(workspace_id)

    class MissingSession:
        def scalar(self, statement):
            return None

    answer = GroundedAnswer(
        status="supported",
        answer="Supported.",
        citations=(Citation(evidence_id=evidence_id, label="page 1"),),
        language="en",
    )
    with pytest.raises(CitationValidationError, match="outside"):
        validate_citations(
            MissingSession(),
            workspace_id=workspace_id,
            supplied_evidence=(),
            answer=answer,
        )

    class PresentSession:
        def scalar(self, statement):
            return object()

    unknown = uuid4()
    unknown_answer = GroundedAnswer(
        status="supported",
        answer="Supported.",
        citations=(Citation(evidence_id=unknown, label="unknown"),),
        language="en",
    )
    with pytest.raises(CitationValidationError, match="outside"):
        validate_citations(
            PresentSession(),
            workspace_id=workspace_id,
            supplied_evidence=(evidence,),
            answer=unknown_answer,
        )
