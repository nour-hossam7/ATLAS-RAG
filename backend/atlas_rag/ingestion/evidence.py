"""Build stable evidence contracts from persisted PDF/Excel parser metadata."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from datetime import date, datetime
from uuid import UUID, uuid5
from typing import Any, Iterable
from atlas_rag.sql_gateway.allowlist import PRIMARY_KEYS

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.contracts.evidence import (
    EvidenceChunk,
    ExcelCellSpan,
    ExcelProvenance,
    PDFProvenance,
    SQLProvenance,
)
from atlas_rag.core.config import get_settings
from atlas_rag.db.models import EvidenceItem
from atlas_rag.normalization.chunking import (
    CHUNKING_VERSION,
    chunk_text,
)
from atlas_rag.normalization.text import NORMALIZATION_VERSION, detect_language, normalize_text

EVIDENCE_NAMESPACE = UUID("2f3c80d8-9a08-5b3d-b4c4-14a973b4b1b1")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _contract(
    *,
    workspace_id: UUID,
    source_id: UUID,
    document_id: UUID,
    kind: str,
    content_type: str,
    original: str,
    normalized: str,
    language: str,
    chunk_index: int,
    provenance: PDFProvenance | ExcelProvenance,
    metadata: dict[str, Any],
) -> EvidenceChunk:
    identity = json.dumps(
        {
            "source_id": str(source_id),
            "document_id": str(document_id),
            "kind": kind,
            "original_sha256": _sha256(original),
            "normalized_sha256": _sha256(normalized),
            "provenance": provenance.model_dump(mode="json", by_alias=True),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    evidence_id = uuid5(EVIDENCE_NAMESPACE, identity)
    return EvidenceChunk(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        stable_key=str(evidence_id),
        source_id=source_id,
        document_id=document_id,
        kind=kind,  # type: ignore[arg-type]
        content_type=content_type,  # type: ignore[arg-type]
        original_content=original,
        normalized_content=normalized,
        content_hash=_sha256(normalized),
        language=language,  # type: ignore[arg-type]
        chunk_index=chunk_index,
        provenance=provenance,
        metadata=metadata,
    )


def pdf_evidence_chunks(
    *,
    workspace_id: UUID,
    source_id: UUID,
    document_id: UUID,
    parsed_metadata: dict[str, Any],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> tuple[EvidenceChunk, ...]:
    settings = get_settings()
    chunk_size = settings.chunk_size_chars if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap_chars if overlap is None else overlap
    if parsed_metadata.get("extraction_status") != "completed":
        return ()
    result: list[EvidenceChunk] = []
    for page in parsed_metadata.get("pages", []):
        page_text = page.get("text", "")
        seen_page_content: set[str] = set()
        for segment in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
            if segment.normalized in seen_page_content:
                continue
            seen_page_content.add(segment.normalized)
            provenance = PDFProvenance(
                kind="pdf",
                page=page["page_number"],
                page_text_sha256=page["text_sha256"],
                start_char=segment.start_char,
                end_char=segment.end_char,
            )
            result.append(
                _contract(
                    workspace_id=workspace_id,
                    source_id=source_id,
                    document_id=document_id,
                    kind="pdf_chunk",
                    content_type="text",
                    original=segment.original,
                    normalized=segment.normalized,
                    language=detect_language(segment.normalized),
                    chunk_index=len(result),
                    provenance=provenance,
                    metadata={
                        "normalization_version": NORMALIZATION_VERSION,
                        "chunking_version": CHUNKING_VERSION,
                        "page_language": page.get("language", "undetermined"),
                    },
                )
            )
    return tuple(result)


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _row_pieces(
    *,
    filename: str,
    sheet: dict[str, Any],
    row_number: int,
    cells: list[dict[str, Any]],
    headers: list[Any],
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    context = f"Workbook {filename} | Sheet {sheet['sheet_name']} | Row {row_number}"

    def label_for(cell: dict[str, Any]) -> str:
        column = cell["column"]
        header = headers[column - 1] if column <= len(headers) else None
        return str(header) if header not in (None, "") else f"Column {column}"

    meaningful = [cell for cell in cells if cell.get("type") != "empty"]
    if not meaningful:
        return []

    groups: list[tuple[str, list[dict[str, Any]]]] = []
    pending: list[dict[str, Any]] = []

    def with_value_span(cell: dict[str, Any], start: int, end: int) -> dict[str, Any]:
        return {**cell, "value_start_char": start, "value_end_char": end}

    def full_value_span(cell: dict[str, Any]) -> dict[str, Any]:
        return with_value_span(cell, 0, len(_cell_text(cell.get("value"))))

    def render(group: list[dict[str, Any]]) -> str:
        pairs = [
            f"{label_for(cell)} [{cell['coordinate']}] ({cell['type']}) = {_cell_text(cell.get('value'))}"
            for cell in group
        ]
        return f"{context} | " + " ; ".join(pairs)

    for cell in meaningful:
        candidate = pending + [cell]
        if len(normalize_text(render(candidate))) <= chunk_size:
            pending = candidate
            continue
        if pending:
            groups.append((render(pending), [full_value_span(cell) for cell in pending]))
            pending = []

        full_value = _cell_text(cell.get("value"))
        prefix = f"{context} | {label_for(cell)} [{cell['coordinate']}] ({cell['type']}) = "
        if len(normalize_text(prefix)) >= chunk_size:
            prefix = f"Row {row_number} | Column {cell['column']} [{cell['coordinate']}] ({cell['type']}) = "
        available = max(1, chunk_size - len(normalize_text(prefix)))
        if len(normalize_text(prefix + full_value)) <= chunk_size:
            groups.append((prefix + full_value, [full_value_span(cell)]))
            continue

        segment_overlap = min(overlap, max(0, available - 1))
        value_segments = chunk_text(full_value, chunk_size=available, overlap=segment_overlap)
        for value_segment in value_segments:
            groups.append((
                prefix + value_segment.original,
                [with_value_span(cell, value_segment.start_char, value_segment.end_char)],
            ))

    if pending:
        groups.append((render(pending), [full_value_span(cell) for cell in pending]))
    return groups


def excel_evidence_chunks(
    *,
    workspace_id: UUID,
    source_id: UUID,
    document_id: UUID,
    filename: str,
    parsed_metadata: dict[str, Any],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> tuple[EvidenceChunk, ...]:
    settings = get_settings()
    chunk_size = settings.chunk_size_chars if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap_chars if overlap is None else overlap
    result: list[EvidenceChunk] = []
    seen_row_chunks: set[tuple[str, str, int, tuple[str, ...], str]] = set()
    for sheet in parsed_metadata.get("sheets", []):
        headers = sheet.get("headers", [])
        rows = sheet.get("rows", [])
        data_rows = [
            row for row in rows
            if not (sheet.get("header_row") == 1 and row.get("row_number") == 1)
            and any(cell.get("type") != "empty" for cell in row.get("cells", []))
        ]
        if not data_rows and sheet.get("header_row") == 1 and any(value is not None for value in headers):
            header_cells = rows[0]["cells"] if rows else []
            data_rows = [{"row_number": 1, "cells": header_cells}]
            headers = [None] * len(headers)

        for row in data_rows:
            row_number = row["row_number"]
            for original, cells in _row_pieces(
                filename=filename,
                sheet=sheet,
                row_number=row_number,
                cells=row.get("cells", []),
                headers=headers,
                chunk_size=chunk_size,
                overlap=overlap,
            ):
                normalized = normalize_text(original)
                if not normalized:
                    continue
                cell_refs = tuple(cell["coordinate"] for cell in cells)
                cell_spans = tuple(
                    (cell["coordinate"], cell["value_start_char"], cell["value_end_char"])
                    for cell in cells
                )
                # Repeated windows from one workbook row/cell add no retrieval value. Keep
                # their first exact span; the complete original value remains in document metadata.
                deduplication_key = (sheet["sheet_name"], filename, row_number, cell_refs, normalized)
                if deduplication_key in seen_row_chunks:
                    continue
                seen_row_chunks.add(deduplication_key)
                column_headers = tuple(
                    str(sheet.get("headers", [])[cell["column"] - 1])
                    if cell["column"] <= len(sheet.get("headers", []))
                    and sheet.get("headers", [])[cell["column"] - 1] not in (None, "")
                    else f"Column {cell['column']}"
                    for cell in cells
                )
                provenance = ExcelProvenance(
                    kind="excel",
                    workbook=filename,
                    sheet=sheet["sheet_name"],
                    sheet_order=sheet["sheet_order"],
                    row_start=row_number,
                    row_end=row_number,
                    cell_references=cell_refs,
                    cell_spans=tuple(
                        ExcelCellSpan(coordinate=coordinate, start_char=start_char, end_char=end_char)
                        for coordinate, start_char, end_char in cell_spans
                    ),
                    column_headers=column_headers,
                )
                original_cells = []
                for cell in cells:
                    cell_data = {
                        key: cell[key]
                        for key in ("row", "column", "coordinate", "type", "value", "value_start_char", "value_end_char")
                    }
                    if isinstance(cell_data["value"], str) and len(cell_data["value"]) > chunk_size:
                        cell_data["value"] = None
                        cell_data["value_in_source_document"] = True
                    original_cells.append(cell_data)
                result.append(
                    _contract(
                        workspace_id=workspace_id,
                        source_id=source_id,
                        document_id=document_id,
                        kind="excel_row",
                        content_type="structured_row",
                        original=original,
                        normalized=normalized,
                        language=detect_language(normalized),
                        chunk_index=len(result),
                        provenance=provenance,
                        metadata={
                            "normalization_version": NORMALIZATION_VERSION,
                            "chunking_version": CHUNKING_VERSION,
                            "original_cells": original_cells,
                        },
                    )
                )
    return tuple(result)


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(key): _canonical_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def sql_evidence_chunks(
    *,
    workspace_id: UUID,
    source_id: UUID,
    query_run_id: UUID,
    table: str,
    rows: Iterable[dict[str, Any]],
    source_database: str = "atlas_ecommerce_source",
) -> tuple[EvidenceChunk, ...]:
    """Convert validated SQL rows into canonical structured evidence, never document chunks."""
    if table not in PRIMARY_KEYS:
        raise ValueError("SQL evidence table is not allowlisted.")
    if source_database != "atlas_ecommerce_source":
        raise ValueError("SQL evidence source database is not allowed.")

    chunks: list[EvidenceChunk] = []
    for row in rows:
        canonical_row = {
            str(key): _canonical_value(value)
            for key, value in sorted(row.items(), key=lambda pair: str(pair[0]))
        }
        original = json.dumps(canonical_row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        pk_columns = PRIMARY_KEYS[table]
        if all(column in canonical_row for column in pk_columns):
            stable_record_key = "|".join(f"{column}={canonical_row[column]}" for column in pk_columns)
            stable_kind = "primary_key"
        else:
            stable_record_key = _sha256(original)
            stable_kind = "content_sha256"

        provenance = SQLProvenance(
            kind="sql",
            source_id=source_id,
            source_database="atlas_ecommerce_source",
            schema="ecommerce",
            table=table,
            query_run_id=query_run_id,
            stable_record_key=stable_record_key,
        )
        identity = json.dumps(
            {
                "source_id": str(source_id),
                "document_id": None,
                "kind": "sql_record",
                "schema": "ecommerce",
                "table": table,
                "stable_record_key": stable_record_key,
                "stable_record_kind": stable_kind,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        evidence_id = uuid5(EVIDENCE_NAMESPACE, identity)
        chunks.append(
            EvidenceChunk(
                evidence_id=evidence_id,
                workspace_id=workspace_id,
                stable_key=str(evidence_id),
                source_id=source_id,
                document_id=None,
                kind="sql_record",
                content_type="structured_record",
                original_content=original,
                normalized_content=original,
                content_hash=_sha256(original),
                language="undetermined",
                chunk_index=len(chunks),
                provenance=provenance,
                metadata={
                    "source_database": "atlas_ecommerce_source",
                    "stable_record_kind": stable_kind,
                    "columns": tuple(sorted(canonical_row)),
                },
            )
        )
    return tuple(chunks)


def persist_evidence(session: Session, workspace_id: UUID, chunks: Iterable[EvidenceChunk]) -> int:
    """Insert missing deterministic evidence rows inside the caller's transaction."""
    chunks = tuple(chunks)
    if not chunks:
        return 0
    if any(chunk.workspace_id != workspace_id for chunk in chunks):
        raise ValueError("Evidence workspace_id must match the persistence workspace.")
    stable_keys = [chunk.stable_key for chunk in chunks]
    existing = set(
        session.scalars(
            select(EvidenceItem.stable_key).where(
                EvidenceItem.source_id == chunks[0].source_id,
                EvidenceItem.stable_key.in_(stable_keys),
            )
        ).all()
    )
    missing = [chunk for chunk in chunks if chunk.stable_key not in existing]
    session.add_all(
        EvidenceItem(
            id=chunk.evidence_id,
            workspace_id=workspace_id,
            source_id=chunk.source_id,
            document_id=chunk.document_id,
            stable_key=chunk.stable_key,
            kind=chunk.kind,
            content=chunk.normalized_content,
            structured_payload={
                "original_content": chunk.original_content,
                "content_type": chunk.content_type,
                "chunk_index": chunk.chunk_index,
                "metadata": chunk.metadata,
            },
            provenance=chunk.provenance.model_dump(mode="json", by_alias=True),
            language=chunk.language,
            content_hash=chunk.content_hash,
        )
        for chunk in missing
    )
    session.flush()
    return len(missing)
