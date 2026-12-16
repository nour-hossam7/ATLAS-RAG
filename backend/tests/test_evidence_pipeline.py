"""Normalization, chunking, evidence contract, and provenance checks."""

from __future__ import annotations

import hashlib
import json
from uuid import UUID, uuid4, uuid5

import pytest
from pydantic import ValidationError

from atlas_rag.contracts.evidence import EvidenceChunk, SQLProvenance
from atlas_rag.core.config import Settings
from atlas_rag.ingestion.evidence import excel_evidence_chunks, pdf_evidence_chunks
from atlas_rag.normalization.chunking import chunk_text
from atlas_rag.normalization.text import NORMALIZATION_VERSION, detect_language, normalize_text
from atlas_rag.parsers.excel import parse_excel
from atlas_rag.parsers.pdf import parse_pdf


def test_normalization_preserves_arabic_english_digits_diacritics_and_punctuation() -> None:
    source = "  Return\r\nwithin\t14 days: ١٤ يومًا، أَ؟  "
    normalized = normalize_text(source)

    assert normalized == "Return within 14 days: ١٤ يومًا، أَ؟"
    assert normalize_text("ﻻ") == "لا"
    assert normalize_text("A\u00a0B\u200bC\u00ad") == "A B C"
    assert detect_language("Return 14 days") == "en"
    assert detect_language("سياسة الإرجاع ١٤") == "ar"
    assert detect_language("Return سياسة") == "mixed"


def test_chunking_is_deterministic_bounded_overlapping_and_handles_edges() -> None:
    text = "First sentence has a fact. Second sentence has another fact. Third sentence closes. " * 8
    first = chunk_text(text, chunk_size=80, overlap=14)
    second = chunk_text(text, chunk_size=80, overlap=14)

    assert first == second
    assert len(first) > 1
    assert all(segment.normalized and len(segment.normalized) <= 80 for segment in first)
    assert first[0].start_char == 0
    assert first[-1].end_char == len(text)
    assert all(left.end_char > right.start_char for left, right in zip(first, first[1:]))
    assert chunk_text("Short text.", chunk_size=80, overlap=14)[0].normalized == "Short text."
    assert chunk_text(" \n\t ", chunk_size=80, overlap=14) == ()
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=10, overlap=10)


def test_pdf_evidence_preserves_original_normalized_text_and_page_provenance() -> None:
    source_id, document_id = uuid4(), uuid4()
    original = "  Returns Policy\r\nWithin ١٤ days.  "
    checksum = hashlib.sha256(original.encode("utf-8")).hexdigest()
    metadata = {
        "extraction_status": "completed",
        "pages": [{"page_number": 2, "language": "mixed", "text_sha256": checksum, "text": original}],
    }
    chunks = pdf_evidence_chunks(workspace_id=uuid4(), source_id=source_id, document_id=document_id, parsed_metadata=metadata)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.original_content == original
    assert chunk.normalized_content == "Returns Policy Within ١٤ days."
    assert chunk.content_hash == hashlib.sha256(chunk.normalized_content.encode("utf-8")).hexdigest()
    assert chunk.language == "mixed"
    assert chunk.provenance.kind == "pdf"
    assert chunk.provenance.page == 2
    assert chunk.provenance.page_text_sha256 == checksum
    assert chunk.provenance.start_char == 0 and chunk.provenance.end_char == len(original)


def test_actual_arabic_policy_pdf_evidence_keeps_fourteen_day_fact() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/policies/POL-RETURNS_v1.0_ar.pdf"
    parsed = parse_pdf(path.read_bytes())
    metadata = {
        "extraction_status": parsed.extraction_status,
        "pages": [{
            "page_number": page.page_number,
            "language": page.language,
            "text_sha256": page.checksum,
            "text": page.text,
        } for page in parsed.pages],
    }
    chunks = pdf_evidence_chunks(workspace_id=uuid4(), source_id=uuid4(), document_id=uuid4(), parsed_metadata=metadata)

    fact_chunks = [chunk for chunk in chunks if "\u0661\u0664" in chunk.original_content]
    assert fact_chunks
    assert all("\u0661\u0664" in chunk.normalized_content for chunk in fact_chunks)
    assert all("\u0664\u0661" not in chunk.normalized_content for chunk in fact_chunks)


def test_repeated_pdf_overlap_chunks_are_deduplicated_without_empty_evidence() -> None:
    source_id, document_id = uuid4(), uuid4()
    text = "Repeated fact with exact wording. " * 30
    chunks = pdf_evidence_chunks(
        workspace_id=uuid4(),
        source_id=source_id,
        document_id=document_id,
        parsed_metadata={
            "extraction_status": "completed",
            "pages": [{
                "page_number": 1,
                "language": "en",
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": text,
            }],
        },
        chunk_size=60,
        overlap=10,
    )
    assert chunks
    assert all(chunk.normalized_content for chunk in chunks)
    assert len({chunk.normalized_content for chunk in chunks}) == len(chunks)


def test_workspace_does_not_participate_in_evidence_uuid_identity() -> None:
    source_id, document_id = uuid4(), uuid4()
    workspace_a, workspace_b = uuid4(), uuid4()
    original = "Page one content."
    metadata = {
        "extraction_status": "completed",
        "pages": [{
            "page_number": 1,
            "language": "en",
            "text_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "text": original,
        }],
    }
    chunk_a = pdf_evidence_chunks(
        workspace_id=workspace_a,
        source_id=source_id,
        document_id=document_id,
        parsed_metadata=metadata,
    )[0]
    chunk_b = pdf_evidence_chunks(
        workspace_id=workspace_b,
        source_id=source_id,
        document_id=document_id,
        parsed_metadata=metadata,
    )[0]
    assert chunk_a.evidence_id == chunk_b.evidence_id


def test_evidence_ids_are_stable_for_identical_inputs_and_change_with_content_or_provenance() -> None:
    source_id, document_id = uuid4(), uuid4()
    workspace_id = uuid4()
    original = "Page one content."

    def build(text: str, page: int):
        return pdf_evidence_chunks(
            workspace_id=workspace_id,
            source_id=source_id,
            document_id=document_id,
            parsed_metadata={
                "extraction_status": "completed",
                "pages": [{
                    "page_number": page,
                    "language": "en",
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "text": text,
                }],
            },
        )[0]

    initial = build(original, 1)
    assert initial.evidence_id == build(original, 1).evidence_id
    assert initial.evidence_id != build("Page one changed.", 1).evidence_id
    assert initial.evidence_id != build(original, 2).evidence_id
    assert initial.stable_key == str(initial.evidence_id)


def test_evidence_identity_does_not_depend_on_other_chunks_ranks() -> None:
    source_id, document_id = uuid4(), uuid4()
    workspace_id = uuid4()
    stable_page = "Second page remains the same."

    def second_page_id(first_page: str):
        pages = []
        for number, text in enumerate((first_page, stable_page), start=1):
            pages.append({
                "page_number": number,
                "language": "en",
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": text,
            })
        return next(
            chunk.evidence_id
            for chunk in pdf_evidence_chunks(
                workspace_id=workspace_id,
                source_id=source_id,
                document_id=document_id,
                parsed_metadata={"extraction_status": "completed", "pages": pages},
                chunk_size=60,
                overlap=10,
            )
            if chunk.provenance.page == 2
        )

    assert second_page_id("Short first page.") == second_page_id("Long first page. " * 100)


def test_synthetic_excel_evidence_keeps_headers_typed_cells_and_exact_locations() -> None:
    from pathlib import Path

    workbook_path = Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/ecommerce_operations.xlsx"
    parsed = parse_excel(workbook_path.read_bytes())
    evidence = excel_evidence_chunks(
        workspace_id=uuid4(),
        source_id=uuid4(),
        document_id=uuid4(),
        filename=workbook_path.name,
        parsed_metadata=parsed,
    )

    assert evidence
    product_row = next(chunk for chunk in evidence if chunk.provenance.sheet == "Products" and chunk.provenance.row_start == 2)
    assert product_row.kind == "excel_row"
    assert product_row.provenance.workbook == "ecommerce_operations.xlsx"
    assert product_row.provenance.sheet_order == 1
    assert product_row.provenance.row_start == product_row.provenance.row_end == 2
    assert product_row.provenance.cell_spans[0].coordinate == "A2"
    assert product_row.provenance.cell_spans[0].start_char == 0
    assert "product_id" in product_row.normalized_content
    assert "PROD-0001" in product_row.original_content
    assert "A2" in product_row.provenance.cell_references
    assert product_row.metadata["original_cells"][0]["value"] == "PROD-0001"
    inventory_date = next(chunk for chunk in evidence if chunk.provenance.sheet == "Inventory" and chunk.provenance.row_start == 2)
    date_cell = next(cell for cell in inventory_date.metadata["original_cells"] if cell["coordinate"] == "B2")
    assert date_cell["type"] == "date" and date_cell["value"] == "2026-03-31"
    assert detect_language(product_row.normalized_content) in {"en", "mixed"}


def test_oversized_excel_cell_splits_without_losing_header_or_cell_provenance() -> None:
    source_id, document_id = uuid4(), uuid4()
    text = "This is a long cell value with words and punctuation. " * 8
    metadata = {
        "sheets": [{
            "sheet_name": "Notes",
            "sheet_order": 1,
            "header_row": 1,
            "headers": ["record_id", "description"],
            "rows": [
                {"row_number": 1, "cells": [
                    {"row": 1, "column": 1, "coordinate": "A1", "type": "text", "value": "record_id"},
                    {"row": 1, "column": 2, "coordinate": "B1", "type": "text", "value": "description"},
                ]},
                {"row_number": 2, "cells": [
                    {"row": 2, "column": 1, "coordinate": "A2", "type": "text", "value": "R-1"},
                    {"row": 2, "column": 2, "coordinate": "B2", "type": "text", "value": text},
                ]},
            ],
        }],
    }
    chunks = excel_evidence_chunks(
        workspace_id=uuid4(),
        source_id=source_id,
        document_id=document_id,
        filename="notes.xlsx",
        parsed_metadata=metadata,
        chunk_size=110,
        overlap=12,
    )

    long_cell_chunks = [chunk for chunk in chunks if "B2" in chunk.provenance.cell_references]
    assert len(long_cell_chunks) > 1
    assert all(chunk.normalized_content and len(chunk.normalized_content) <= 110 for chunk in long_cell_chunks)
    assert all(chunk.provenance.sheet == "Notes" and chunk.provenance.row_start == 2 for chunk in long_cell_chunks)
    assert all("description" in chunk.normalized_content for chunk in long_cell_chunks)
    assert len({chunk.evidence_id for chunk in chunks}) == len(chunks)
    assert all(chunk.normalized_content for chunk in chunks)
    assert len({(chunk.provenance.sheet, chunk.provenance.row_start, chunk.provenance.cell_references, chunk.normalized_content) for chunk in chunks}) == len(chunks)


def test_evidence_contract_rejects_invalid_content_hash() -> None:
    with pytest.raises(ValidationError):
        EvidenceChunk(
            evidence_id=uuid4(),
                workspace_id=uuid4(),
            stable_key="bad",
            source_id=uuid4(),
            document_id=uuid4(),
            kind="pdf_chunk",
            content_type="text",
            original_content="original",
            normalized_content="normalized",
            content_hash="not-a-sha256",
            language="en",
            chunk_index=0,
            provenance={
                "kind": "pdf",
                "page": 1,
                "page_text_sha256": "0" * 64,
                "start_char": 0,
                "end_char": 8,
            },
            metadata={"normalization_version": NORMALIZATION_VERSION},
        )


def test_evidence_contract_rejects_missing_workspace_id() -> None:
    with pytest.raises(ValidationError):
        EvidenceChunk(
            evidence_id=uuid4(),
            stable_key="missing-workspace",
            source_id=uuid4(),
            document_id=uuid4(),
            kind="pdf_chunk",
            content_type="text",
            original_content="original",
            normalized_content="normalized",
            content_hash=hashlib.sha256(b"normalized").hexdigest(),
            language="en",
            chunk_index=0,
            provenance={
                "kind": "pdf",
                "page": 1,
                "page_text_sha256": "0" * 64,
                "start_char": 0,
                "end_char": 8,
            },
        )


def test_chunk_settings_are_configurable_and_reject_invalid_overlap() -> None:
    configured = Settings(chunk_size_chars=640, chunk_overlap_chars=80)
    assert configured.chunk_size_chars == 640
    assert configured.chunk_overlap_chars == 80
    with pytest.raises(ValidationError):
        Settings(chunk_size_chars=120, chunk_overlap_chars=120)


def test_sql_provenance_requires_trusted_source_database() -> None:
    with pytest.raises(ValidationError):
        SQLProvenance(
            kind="sql",
            source_id=uuid4(),
            schema="ecommerce",
            table="suppliers",
            query_run_id=uuid4(),
            stable_record_key="SUP-0001",
        )


def test_evidence_contract_can_represent_sql_record_provenance() -> None:
    source_id = uuid4()
    record = EvidenceChunk(
        evidence_id=uuid4(),
        workspace_id=uuid4(),
        stable_key="sql-record-key",
        source_id=source_id,
        document_id=None,
        kind="sql_record",
        content_type="structured_record",
        original_content='{"order_id":"ORD-1"}',
        normalized_content="order_id: ORD-1",
        content_hash=hashlib.sha256(b"order_id: ORD-1").hexdigest(),
        language="en",
        chunk_index=0,
        provenance=SQLProvenance(
            kind="sql",
            source_id=source_id,
            source_database="atlas_ecommerce_source",
            schema="public",
            table="orders",
            query_run_id=uuid4(),
            stable_record_key="ORD-1",
        ),
    )
    assert record.kind == "sql_record"
    assert record.provenance.kind == "sql"


def test_evidence_serialization_preserves_workspace_id() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    record = EvidenceChunk(
        evidence_id=uuid4(),
        workspace_id=workspace_id,
        stable_key="serialized-record",
        source_id=source_id,
        document_id=None,
        kind="sql_record",
        content_type="structured_record",
        original_content='{"order_id":"ORD-1"}',
        normalized_content="order_id: ORD-1",
        content_hash=hashlib.sha256(b"order_id: ORD-1").hexdigest(),
        language="en",
        chunk_index=0,
        provenance={
            "kind": "sql",
            "source_id": str(source_id),
            "source_database": "atlas_ecommerce_source",
            "schema": "ecommerce",
            "table": "orders",
            "query_run_id": uuid4(),
            "stable_record_key": "ORD-1",
        },
    )
    payload = record.model_dump(mode="json")
    restored = EvidenceChunk.model_validate(payload)
    assert restored.workspace_id == workspace_id
