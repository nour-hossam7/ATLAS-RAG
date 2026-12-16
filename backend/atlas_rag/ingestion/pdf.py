"""Persist validated PDF extraction through ATLAS source/job/document records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from atlas_rag.db.models import Document, Workspace
from atlas_rag.ingestion.evidence import pdf_evidence_chunks, persist_evidence
from atlas_rag.ingestion.lifecycle import find_duplicate, get_or_create_source, new_job, persist_failure
from atlas_rag.ingestion.storage import PDF_STORAGE_ROOT, remove_stored_pdf, store_pdf
from atlas_rag.parsers.pdf import PDFIngestionError, ParsedPDF, parse_pdf, validate_pdf_upload


@dataclass(frozen=True)
class PDFPageSummary:
    page_number: int
    language: str
    character_count: int


@dataclass(frozen=True)
class PDFIngestionResult:
    source_id: UUID
    document_id: UUID
    job_id: UUID
    status: str
    duplicate: bool
    page_count: int
    pages: tuple[PDFPageSummary, ...]
    failure_code: str | None = None


class PDFJobError(PDFIngestionError):
    """A persisted failed job that can safely be referenced by the API response."""

    def __init__(self, code: str, message: str, status_code: int, source_id: UUID, job_id: UUID) -> None:
        super().__init__(code, message, status_code)
        self.source_id = source_id
        self.job_id = job_id


def _page_summaries(parsed: ParsedPDF) -> tuple[PDFPageSummary, ...]:
    return tuple(
        PDFPageSummary(page_number=page.page_number, language=page.language, character_count=len(page.text))
        for page in parsed.pages
    )


def _parsed_metadata(
    source_id: UUID,
    job_id: UUID,
    filename: str,
    checksum: str,
    storage_path: str,
    parsed: ParsedPDF,
) -> dict[str, Any]:
    return {
        "ingestion_job_id": str(job_id),
        "source_id": str(source_id),
        "content_type": "application/pdf",
        "checksum_sha256": checksum,
        "storage_path": storage_path,
        "original_filename": filename,
        "page_count": parsed.page_count,
        "language": parsed.language,
        "extraction_status": parsed.extraction_status,
        "pages": [
            {
                "page_number": page.page_number,
                "language": page.language,
                "character_count": len(page.text),
                "text_sha256": page.checksum,
                "text": page.text,
            }
            for page in parsed.pages
        ],
    }


def ingest_pdf(
    session: Session,
    workspace_id: UUID,
    filename: str,
    content_type: str,
    data: bytes,
    storage_root: Path = PDF_STORAGE_ROOT,
) -> PDFIngestionResult:
    """Validate, extract and atomically persist a PDF and its page-derived evidence."""

    validated = validate_pdf_upload(filename, content_type, data)
    workspace = session.get(Workspace, workspace_id)
    if workspace is None:
        raise PDFIngestionError("workspace_not_found", "Workspace was not found.", 404)

    existing = find_duplicate(session, workspace_id, "pdf", validated.checksum)
    if existing is not None:
        document, source = existing
        extraction_status = document.parsed_metadata.get("extraction_status")
        source.status = "ready" if extraction_status == "completed" else "failed"
        is_unsupported = extraction_status == "unsupported_ocr_required"
        job = new_job(session, source, "pdf_duplicate")
        job.finished_at = datetime.now(UTC)
        job.progress = 100
        job.failure_code = "pdf_text_not_extractable_ocr_out_of_scope" if is_unsupported else None
        job.status = "failed" if is_unsupported else "completed"
        if not is_unsupported:
            persist_evidence(
                session,
                source.workspace_id,
                pdf_evidence_chunks(
                    source_id=source.id,
                    document_id=document.id,
                    workspace_id=source.workspace_id,
                    parsed_metadata=document.parsed_metadata,
                ),
            )
        session.commit()
        pages = document.parsed_metadata.get("pages", [])
        return PDFIngestionResult(
            source_id=source.id,
            document_id=document.id,
            job_id=job.id,
            status="unsupported" if is_unsupported else "duplicate",
            duplicate=True,
            page_count=document.parsed_metadata.get("page_count", len(pages)),
            pages=tuple(
                PDFPageSummary(page_number=page["page_number"], language=page["language"], character_count=page["character_count"])
                for page in pages
            ),
            failure_code=job.failure_code,
        )

    source = get_or_create_source(session, workspace_id, "pdf", validated.filename)
    job = new_job(session, source, "pdf_validation")
    session.commit()

    try:
        parsed = parse_pdf(data)
    except PDFIngestionError as error:
        persist_failure(session, source.id, job.id, error.code, "pdf_extraction")
        raise PDFJobError(error.code, error.message, error.status_code, source.id, job.id) from error
    except Exception as error:
        persist_failure(session, source.id, job.id, "pdf_extraction_failed", "pdf_extraction")
        raise PDFJobError(
            "pdf_extraction_failed",
            "PDF extraction failed unexpectedly.",
            500,
            source.id,
            job.id,
        ) from error

    stored_path: Path | None = None
    created_file = False
    try:
        relative_path, stored_path, created_file = store_pdf(data, workspace_id, validated.checksum, storage_root)
        version = session.scalar(
            select(func.max(Document.version)).where(Document.source_id == source.id)
        ) or 0
        document = Document(
            source_id=source.id,
            filename=validated.filename,
            checksum=validated.checksum,
            version=version + 1,
            parsed_metadata=_parsed_metadata(
                source.id, job.id, validated.filename, validated.checksum, relative_path, parsed
            ),
        )
        session.add(document)
        session.flush()
        is_unsupported = parsed.extraction_status == "unsupported_ocr_required"
        if not is_unsupported:
            persist_evidence(
                session,
                workspace_id,
                pdf_evidence_chunks(
                    source_id=source.id,
                    document_id=document.id,
                    workspace_id=workspace_id,
                    parsed_metadata=document.parsed_metadata,
                ),
            )
        source.status = "failed" if is_unsupported else "ready"
        source.source_version = validated.checksum[:16]
        job.stage = "pdf_extraction"
        job.progress = 100
        job.status = "failed" if is_unsupported else "completed"
        job.failure_code = "pdf_text_not_extractable_ocr_out_of_scope" if is_unsupported else None
        job.finished_at = datetime.now(UTC)
        session.commit()
        return PDFIngestionResult(
            source_id=source.id,
            document_id=document.id,
            job_id=job.id,
            status="unsupported" if is_unsupported else "completed",
            duplicate=False,
            page_count=parsed.page_count,
            pages=_page_summaries(parsed),
            failure_code=job.failure_code,
        )
    except Exception as error:
        session.rollback()
        if stored_path is not None and created_file:
            remove_stored_pdf(stored_path)
        persist_failure(session, source.id, job.id, "pdf_persistence_failed", "pdf_extraction")
        raise PDFJobError(
            "pdf_persistence_failed",
            "PDF extraction completed, but its result could not be stored.",
            500,
            source.id,
            job.id,
        ) from error
