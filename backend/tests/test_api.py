"""Citation and request validation coverage for the API boundary."""

from __future__ import annotations

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from atlas_rag.citations.validator import (
    CitationValidationError,
    validate_citations,
    validate_citations_detailed,
)
from atlas_rag.db.models import (
    Citation as CitationRecord,
    Conversation,
    Document,
    EvidenceItem,
    Message,
    QueryRun,
    Source,
    Workspace,
)
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.orchestration.events import QueryEventHub


def _evidence(workspace_id):
    evidence_id, source_id, document_id = uuid4(), uuid4(), uuid4()
    provenance = {
        "kind": "pdf",
        "page": 1,
        "page_text_sha256": "a" * 64,
        "start_char": 0,
        "end_char": 22,
    }
    reference = EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        source_id=source_id,
        document_id=document_id,
        kind="retrieval_text",
        text="A valid evidence fact.",
        provenance=provenance,
    )
    row = SimpleNamespace(
        id=evidence_id,
        workspace_id=workspace_id,
        source_id=source_id,
        document_id=document_id,
        kind="pdf_chunk",
        content=reference.text,
        structured_payload={"original_content": reference.text},
        provenance=provenance,
    )
    source = SimpleNamespace(id=source_id, workspace_id=workspace_id, source_type="pdf")
    document = SimpleNamespace(
        id=document_id,
        source_id=source_id,
        parsed_metadata={
            "pages": [{"page_number": 1, "text_sha256": "a" * 64, "character_count": 22, "text": reference.text}]
        },
    )
    return evidence_id, reference, {EvidenceItem: row, Source: source, Document: document}


class FakeSession:
    def __init__(self, entities):
        self.entities = entities

    def scalar(self, statement):
        entity = statement.column_descriptions[0]["entity"]
        return self.entities.get(entity)


def test_citation_validator_accepts_exact_supplied_evidence_and_canonicalizes_location() -> None:
    workspace_id = uuid4()
    evidence_id, evidence, entities = _evidence(workspace_id)
    answer = GroundedAnswer(
        status="supported",
        answer="Supported.",
        citations=(Citation(evidence_id=evidence_id, label="invented page label"),),
        language="en",
    )
    validated = validate_citations(
        FakeSession(entities),
        workspace_id=workspace_id,
        supplied_evidence=(evidence,),
        answer=answer,
    )
    assert len(validated) == 1
    assert validated[0].evidence_id == evidence_id
    assert validated[0].label == "Page 1"


def test_citation_validator_rejects_unknown_and_forged_provenance() -> None:
    workspace_id = uuid4()
    evidence_id, evidence, entities = _evidence(workspace_id)
    answer = GroundedAnswer(
        status="supported",
        answer="Supported.",
        citations=(Citation(evidence_id=evidence_id, label="page 1"),),
        language="en",
    )
    with pytest.raises(CitationValidationError, match="citation_not_in_supplied_context"):
        validate_citations(FakeSession({}), workspace_id=workspace_id, supplied_evidence=(), answer=answer)

    forged = evidence.model_copy(update={"provenance": {"kind": "pdf", "page": 999}})
    with pytest.raises(CitationValidationError, match="context_does_not_match_canonical_evidence"):
        validate_citations(FakeSession(entities), workspace_id=workspace_id, supplied_evidence=(forged,), answer=answer)


def test_conflicting_answer_requires_two_distinct_evidence_ids() -> None:
    with pytest.raises(CitationValidationError, match="conflict_requires_two_citations"):
        validate_citations_detailed(
            FakeSession({}),
            workspace_id=uuid4(),
            supplied_evidence=(),
            answer=GroundedAnswer(status="conflicting", answer="Conflicting.", language="en"),
        )


def test_insufficient_answer_cannot_return_citations() -> None:
    evidence_id = uuid4()
    with pytest.raises(CitationValidationError, match="insufficient_answer_must_not_cite"):
        validate_citations_detailed(
            FakeSession({}),
            workspace_id=uuid4(),
            supplied_evidence=(),
            answer=GroundedAnswer(
                status="insufficient",
                answer="Insufficient.",
                citations=(Citation(evidence_id=evidence_id, label="unknown"),),
            ),
        )


def test_conflicting_answer_must_cite_both_distinct_evidence_items() -> None:
    workspace_id = uuid4()
    with pytest.raises(CitationValidationError, match="conflict_requires_two_citations"):
        validate_citations_detailed(
            FakeSession({}),
            workspace_id=workspace_id,
            supplied_evidence=(),
            answer=GroundedAnswer(
                status="conflicting",
                answer="The sources disagree.",
                citations=(Citation(evidence_id=uuid4(), label="item"),),
            ),
        )


@pytest.mark.parametrize("kind", ["excel", "sql"])
def test_citation_validator_checks_structured_source_locations(kind: str) -> None:
    workspace_id, source_id, evidence_id = uuid4(), uuid4(), uuid4()
    if kind == "excel":
        document_id = uuid4()
        original = "Workbook stock.xlsx | Sheet Inventory | Row 2 | product_id [A2] (text) = PROD-0001"
        provenance = {
            "kind": "excel", "workbook": "stock.xlsx", "sheet": "Inventory", "sheet_order": 1,
            "row_start": 2, "row_end": 2, "cell_references": ["A2"],
            "cell_spans": [{"coordinate": "A2", "start_char": 0, "end_char": 9}],
            "column_headers": ["product_id"],
        }
        row = SimpleNamespace(
            id=evidence_id, workspace_id=workspace_id, source_id=source_id, document_id=document_id,
            kind="excel_row", content=original, structured_payload={"original_content": original}, provenance=provenance,
        )
        source = SimpleNamespace(id=source_id, workspace_id=workspace_id, source_type="excel")
        document = SimpleNamespace(
            id=document_id, source_id=source_id,
            parsed_metadata={"sheets": [{"sheet_name": "Inventory", "sheet_order": 1, "row_count": 2,
                "rows": [{"cells": [{"coordinate": "A2", "value": "PROD-0001"}]}]}]},
        )
        reference = EvidenceRef(
            evidence_id=evidence_id, workspace_id=workspace_id, source_id=source_id, document_id=document_id,
            kind="retrieval_text", text=original, provenance=provenance,
        )
    else:
        document_id = None
        original = '{"order_id":"ORD-0001","status":"delivered"}'
        provenance = {
            "kind": "sql", "source_id": str(source_id), "source_database": "atlas_ecommerce_source",
            "schema": "ecommerce", "table": "orders", "query_run_id": str(uuid4()),
            "stable_record_key": "order_id=ORD-0001",
        }
        row = SimpleNamespace(
            id=evidence_id, workspace_id=workspace_id, source_id=source_id, document_id=None,
            kind="sql_record", content=original, structured_payload={"content_type": "structured_record"}, provenance=provenance,
        )
        source = SimpleNamespace(id=source_id, workspace_id=workspace_id, source_type="postgresql")
        document = None
        reference = EvidenceRef(
            evidence_id=evidence_id, workspace_id=workspace_id, source_id=source_id, document_id=None,
            kind="sql_record", text=original, provenance=provenance,
        )
    entities = {EvidenceItem: row, Source: source}
    if document is not None:
        entities[Document] = document
    result = validate_citations_detailed(
        FakeSession(entities),
        workspace_id=workspace_id,
        supplied_evidence=(reference,),
        answer=GroundedAnswer(
            status="supported", answer="This record supports the answer.",
            citations=(Citation(evidence_id=evidence_id, label="untrusted model location"),),
        ),
    )
    assert result.status == "valid"
    if kind == "excel":
        assert result.citations[0].location["cell_references"] == ["A2"]
    else:
        assert result.citations[0].location["stable_record_key"] == "order_id=ORD-0001"


def test_query_event_hub_sequences_and_rejects_events_after_terminal() -> None:
    hub = QueryEventHub(max_runs=2, max_events_per_run=2)
    run_id = uuid4()
    first = hub.publish(run_id, "request.accepted", {})
    terminal = hub.publish(run_id, "run.completed", {"status": "completed"})
    assert first and first["sequence"] == 1
    assert terminal and terminal["sequence"] == 2
    assert hub.publish(run_id, "run.failed", {}) is None
    assert hub.is_terminal(run_id)
    assert [item["sequence"] for item in hub.after(run_id)] == [1, 2]


@pytest.mark.skipif(not os.environ.get("ATLAS_DATABASE_URL"), reason="ATLAS_DATABASE_URL is required for PostgreSQL citation persistence")
def test_postgresql_citation_persistence_is_bound_to_assistant_query_run() -> None:
    engine = create_engine(os.environ["ATLAS_DATABASE_URL"], pool_pre_ping=True)
    with engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False)
        workspace_id, source_id, document_id = uuid4(), uuid4(), uuid4()
        run_id, message_id = uuid4(), uuid4()
        try:
            workspace = Workspace(id=workspace_id, name="Citation test", slug=f"citation-{uuid4()}")
            session.add(workspace)
            session.flush()
            source = Source(id=source_id, workspace_id=workspace_id, source_type="pdf", name="citation.pdf")
            session.add(source)
            session.flush()
            original = "The policy allows returns within fourteen days."
            checksum = "b" * 64
            document = Document(
                id=document_id,
                source_id=source_id,
                filename="citation.pdf",
                checksum=checksum,
                parsed_metadata={"pages": [{"page_number": 1, "text_sha256": checksum, "character_count": len(original), "text": original}]},
            )
            evidence_id = uuid4()
            provenance = {"kind": "pdf", "page": 1, "page_text_sha256": checksum, "start_char": 0, "end_char": len(original)}
            evidence_row = EvidenceItem(
                id=evidence_id,
                workspace_id=workspace_id,
                source_id=source_id,
                document_id=document_id,
                stable_key=f"citation-{evidence_id}",
                kind="pdf_chunk",
                content=original,
                structured_payload={"original_content": original},
                provenance=provenance,
                content_hash=checksum,
            )
            conversation = Conversation(id=uuid4(), workspace_id=workspace_id, title="Citation test")
            run = QueryRun(id=run_id, workspace_id=workspace_id, conversation_id=conversation.id, trace_id=str(run_id), question="When can I return it?", status="running")
            message = Message(id=message_id, conversation_id=conversation.id, query_run_id=run_id, role="assistant", content="Within fourteen days.")
            session.add_all([document, evidence_row, conversation, run, message])
            session.flush()
            supplied = EvidenceRef(
                evidence_id=evidence_id,
                workspace_id=workspace_id,
                source_id=source_id,
                document_id=document_id,
                kind="retrieval_text",
                text=original,
                provenance=provenance,
            )
            answer = GroundedAnswer(
                status="supported",
                answer="Within fourteen days.",
                citations=(Citation(evidence_id=evidence_id, label="fabricated label"),),
            )
            result = validate_citations_detailed(
                session,
                workspace_id=workspace_id,
                supplied_evidence=(supplied,),
                answer=answer,
                query_run_id=run_id,
                answer_message_id=message_id,
            )
            citation = result.citations[0]
            session.add(CitationRecord(message_id=message_id, evidence_id=citation.evidence_id, label=citation.label, location=citation.location))
            session.flush()
            stored = session.scalar(select(CitationRecord).where(CitationRecord.message_id == message_id))
            assert stored is not None
            assert stored.label == "Page 1"
            assert stored.location["page"] == 1
            assert session.scalar(select(Message.query_run_id).where(Message.id == message_id)) == run_id
            unrelated_run_id = uuid4()
            unrelated_message_id = uuid4()
            session.add(QueryRun(
                id=unrelated_run_id,
                workspace_id=workspace_id,
                conversation_id=conversation.id,
                trace_id=str(unrelated_run_id),
                question="Different run",
                status="running",
            ))
            session.flush()
            session.add(Message(
                id=unrelated_message_id,
                conversation_id=conversation.id,
                query_run_id=unrelated_run_id,
                role="assistant",
                content="Different answer",
            ))
            session.flush()
            with pytest.raises(CitationValidationError, match="query_run_association_mismatch"):
                validate_citations_detailed(
                    session,
                    workspace_id=workspace_id,
                    supplied_evidence=(supplied,),
                    answer=answer,
                    query_run_id=run_id,
                    answer_message_id=unrelated_message_id,
                )
        finally:
            session.close()
            transaction.rollback()
    engine.dispose()
