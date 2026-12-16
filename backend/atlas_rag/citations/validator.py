"""Validate citations against the exact context and canonical persisted evidence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.contracts.evidence import ExcelProvenance, PDFProvenance, SQLProvenance
from atlas_rag.db.models import (
    Conversation,
    Document,
    EvidenceItem,
    Message,
    QueryRun,
    Source,
)
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.sql_gateway.allowlist import ALLOWED_SCHEMAS, PRIMARY_KEYS, TABLE_ALLOWLIST


class CitationValidationError(RuntimeError):
    """A sanitized validation failure suitable for API error codes."""

    def __init__(self, code: str, evidence_id: UUID | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.evidence_id = evidence_id


@dataclass(frozen=True)
class ValidatedCitation:
    evidence_id: UUID
    source_id: UUID
    document_id: UUID | None
    label: str
    location: dict[str, Any]

    def response(self) -> Citation:
        return Citation(evidence_id=self.evidence_id, label=self.label)


@dataclass(frozen=True)
class CitationValidationResult:
    status: str
    citations: tuple[ValidatedCitation, ...]


def _canonical_location(row: EvidenceItem) -> tuple[str, dict[str, Any]]:
    try:
        if row.kind == "pdf_chunk":
            provenance = PDFProvenance.model_validate(row.provenance)
            location = provenance.model_dump(mode="json")
            return f"Page {provenance.page}", location
        if row.kind == "excel_row":
            provenance = ExcelProvenance.model_validate(row.provenance)
            location = provenance.model_dump(mode="json")
            cells = ", ".join(provenance.cell_references)
            return f"{provenance.workbook} · {provenance.sheet}, row {provenance.row_start} · {cells}", location
        if row.kind == "sql_record":
            provenance = SQLProvenance.model_validate(row.provenance)
            location = provenance.model_dump(mode="json", by_alias=True)
            return f"{provenance.schema_name}.{provenance.table} · {provenance.stable_record_key}", location
    except ValidationError as error:
        raise CitationValidationError("invalid_stored_provenance", row.id) from error
    raise CitationValidationError("unsupported_evidence_kind", row.id)


def validate_citations_detailed(
    session: Session,
    *,
    workspace_id: UUID,
    supplied_evidence: tuple[EvidenceRef, ...],
    answer: GroundedAnswer,
    query_run_id: UUID | None = None,
    answer_message_id: UUID | None = None,
) -> CitationValidationResult:
    """Validate ids, workspace/source identity, full provenance, and run association.

    Model-provided citation labels are never displayed or persisted; labels and locations
    are derived from the canonical evidence row after exact context matching.
    """
    supplied_by_id: dict[UUID, EvidenceRef] = {}
    for reference in supplied_evidence:
        if reference.workspace_id != workspace_id:
            raise CitationValidationError("cross_workspace_context", reference.evidence_id)
        previous = supplied_by_id.get(reference.evidence_id)
        if previous is not None and (
            previous.source_id != reference.source_id
            or previous.document_id != reference.document_id
            or previous.text != reference.text
            or previous.provenance != reference.provenance
        ):
            raise CitationValidationError("ambiguous_context_evidence", reference.evidence_id)
        supplied_by_id[reference.evidence_id] = reference

    if answer.status in {"supported", "partially_supported"} and not answer.citations:
        raise CitationValidationError("supported_answer_requires_citation")
    if answer.status == "insufficient" and answer.citations:
        raise CitationValidationError("insufficient_answer_must_not_cite")
    if answer.status == "conflicting" and len({c.evidence_id for c in answer.citations}) < 2:
        raise CitationValidationError("conflict_requires_two_citations")

    if (query_run_id is None) != (answer_message_id is None):
        raise CitationValidationError("incomplete_run_association")
    if query_run_id is not None and answer_message_id is not None:
        run = session.scalar(
            select(QueryRun).where(
                QueryRun.id == query_run_id,
                QueryRun.workspace_id == workspace_id,
            )
        )
        message = session.scalar(
            select(Message).where(
                Message.id == answer_message_id,
                Message.query_run_id == query_run_id,
                Message.role == "assistant",
            )
        )
        conversation = (
            session.get(Conversation, message.conversation_id)
            if message is not None else None
        )
        if (
            run is None
            or message is None
            or message.conversation_id != run.conversation_id
            or conversation is None
            or conversation.workspace_id != workspace_id
        ):
            raise CitationValidationError("query_run_association_mismatch")

    validated: list[ValidatedCitation] = []
    seen: set[UUID] = set()
    for citation in answer.citations:
        if citation.evidence_id in seen:
            continue
        reference = supplied_by_id.get(citation.evidence_id)
        if reference is None:
            raise CitationValidationError("citation_not_in_supplied_context", citation.evidence_id)
        row = session.scalar(
            select(EvidenceItem).where(
                EvidenceItem.id == citation.evidence_id,
                EvidenceItem.workspace_id == workspace_id,
            )
        )
        if row is None:
            raise CitationValidationError("citation_evidence_missing", citation.evidence_id)
        if (
            row.source_id != reference.source_id
            or row.document_id != reference.document_id
            or row.content != reference.text
            or row.provenance != reference.provenance
        ):
            raise CitationValidationError("context_does_not_match_canonical_evidence", citation.evidence_id)
        source = session.scalar(
            select(Source).where(
                Source.id == row.source_id,
                Source.workspace_id == workspace_id,
            )
        )
        if source is None:
            raise CitationValidationError("citation_source_inaccessible", citation.evidence_id)
        if row.kind == "pdf_chunk":
            expected_type = "pdf"
        elif row.kind == "excel_row":
            expected_type = "excel"
        elif row.kind == "sql_record":
            expected_type = "postgresql"
        else:
            raise CitationValidationError("unsupported_evidence_kind", citation.evidence_id)
        if source.source_type != expected_type:
            raise CitationValidationError("citation_source_type_mismatch", citation.evidence_id)
        document = None
        if row.document_id is not None:
            document = session.scalar(
                select(Document).where(
                    Document.id == row.document_id,
                    Document.source_id == row.source_id,
                )
            )
            if document is None:
                raise CitationValidationError("citation_document_inaccessible", citation.evidence_id)
        if row.kind == "pdf_chunk":
            provenance = PDFProvenance.model_validate(row.provenance)
            pages = document.parsed_metadata.get("pages", []) if document else []
            page = next((item for item in pages if item.get("page_number") == provenance.page), None)
            if (
                page is None
                or page.get("text_sha256") != provenance.page_text_sha256
                or provenance.end_char > page.get("character_count", -1)
            ):
                raise CitationValidationError("pdf_location_not_in_document", citation.evidence_id)
            original = (row.structured_payload or {}).get("original_content")
            page_text = page.get("text")
            if (
                not isinstance(original, str)
                or not isinstance(page_text, str)
                or page_text[provenance.start_char:provenance.end_char] != original
            ):
                raise CitationValidationError("pdf_span_not_in_document", citation.evidence_id)
        elif row.kind == "excel_row":
            provenance = ExcelProvenance.model_validate(row.provenance)
            sheets = document.parsed_metadata.get("sheets", []) if document else []
            sheet = next(
                (
                    item for item in sheets
                    if item.get("sheet_name") == provenance.sheet
                    and item.get("sheet_order") == provenance.sheet_order
                ),
                None,
            )
            if sheet is None or provenance.row_end > sheet.get("row_count", 0):
                raise CitationValidationError("excel_location_not_in_document", citation.evidence_id)
            cell_map = {
                cell.get("coordinate"): cell
                for row_data in sheet.get("rows", [])
                for cell in row_data.get("cells", [])
            }
            if any(coordinate not in cell_map for coordinate in provenance.cell_references):
                raise CitationValidationError("excel_cell_not_in_document", citation.evidence_id)
            original = (row.structured_payload or {}).get("original_content")
            spans = {span.coordinate: span for span in provenance.cell_spans}
            if not isinstance(original, str):
                raise CitationValidationError("excel_original_content_missing", citation.evidence_id)
            for coordinate in provenance.cell_references:
                cell = cell_map[coordinate]
                value = cell.get("value")
                value_text = ("true" if value else "false") if isinstance(value, bool) else "" if value is None else str(value)
                span = spans[coordinate]
                if span.end_char > len(value_text) or value_text[span.start_char:span.end_char] not in original:
                    raise CitationValidationError("excel_cell_span_not_in_document", citation.evidence_id)
        if row.kind == "sql_record":
            try:
                sql_provenance = SQLProvenance.model_validate(row.provenance)
            except ValidationError as error:
                raise CitationValidationError("invalid_stored_provenance", row.id) from error
            if (
                sql_provenance.source_id != row.source_id
                or sql_provenance.schema_name not in ALLOWED_SCHEMAS
                or sql_provenance.table not in TABLE_ALLOWLIST
            ):
                raise CitationValidationError("citation_source_identity_mismatch", citation.evidence_id)
            try:
                record = json.loads(row.content)
            except (TypeError, json.JSONDecodeError) as error:
                raise CitationValidationError("sql_record_content_invalid", citation.evidence_id) from error
            key_columns = PRIMARY_KEYS[sql_provenance.table]
            if all(column in record for column in key_columns):
                stable_key = "|".join(f"{column}={record[column]}" for column in key_columns)
            else:
                stable_key = hashlib.sha256(row.content.encode("utf-8")).hexdigest()
            if stable_key != sql_provenance.stable_record_key:
                raise CitationValidationError("sql_record_key_mismatch", citation.evidence_id)
        label, location = _canonical_location(row)
        validated.append(
            ValidatedCitation(
                evidence_id=row.id,
                source_id=row.source_id,
                document_id=row.document_id,
                label=label,
                location=location,
            )
        )
        seen.add(citation.evidence_id)

    return CitationValidationResult(status="valid", citations=tuple(validated))


def validate_citations(
    session: Session,
    *,
    workspace_id: UUID,
    supplied_evidence: tuple[EvidenceRef, ...],
    answer: GroundedAnswer,
) -> tuple[Citation, ...]:
    """Backward-compatible compact result for callers that only need public citations."""
    result = validate_citations_detailed(
        session,
        workspace_id=workspace_id,
        supplied_evidence=supplied_evidence,
        answer=answer,
    )
    return tuple(item.response() for item in result.citations)
