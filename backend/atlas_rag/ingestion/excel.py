"""Persist bounded Excel extraction through shared ATLAS source/job records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from atlas_rag.db.models import Document, Workspace
from atlas_rag.ingestion.evidence import excel_evidence_chunks, persist_evidence
from atlas_rag.ingestion.lifecycle import find_duplicate, get_or_create_source, new_job, persist_failure
from atlas_rag.ingestion.storage import EXCEL_STORAGE_ROOT, remove_stored_upload, store_excel
from atlas_rag.parsers.excel import ExcelIngestionError, parse_excel, validate_excel_upload


@dataclass(frozen=True)
class ExcelIngestionResult:
    source_id: UUID
    document_id: UUID
    job_id: UUID
    status: str
    duplicate: bool
    sheet_count: int
    sheets: tuple[dict[str, Any], ...]
    failure_code: str | None = None


class ExcelJobError(ExcelIngestionError):
    """An extraction/persistence failure with persisted source and job identifiers."""

    def __init__(self, code: str, message: str, status_code: int, source_id: UUID, job_id: UUID) -> None:
        super().__init__(code, message, status_code)
        self.source_id, self.job_id = source_id, job_id


def ingest_excel(
    session: Session,
    workspace_id: UUID,
    filename: str,
    content_type: str,
    data: bytes,
    storage_root: Path = EXCEL_STORAGE_ROOT,
) -> ExcelIngestionResult:
    """Validate, extract and atomically persist workbook structure and row-derived evidence."""
    normalized_filename, checksum = validate_excel_upload(filename, content_type, data)
    if session.get(Workspace, workspace_id) is None:
        raise ExcelIngestionError("workspace_not_found", "Workspace was not found.", 404)
    existing = find_duplicate(session, workspace_id, "excel", checksum)
    if existing is not None:
        document, source = existing
        source.status = "ready"
        job = new_job(session, source, "excel_duplicate")
        job.status = "completed"
        job.progress = 100
        job.finished_at = datetime.now(UTC)
        persist_evidence(
            session,
            source.workspace_id,
            excel_evidence_chunks(
                source_id=source.id,
                document_id=document.id,
                workspace_id=source.workspace_id,
                filename=document.filename,
                parsed_metadata=document.parsed_metadata,
            ),
        )
        session.commit()
        sheets = document.parsed_metadata.get("sheets", [])
        return ExcelIngestionResult(source.id, document.id, job.id, "duplicate", True, len(sheets), tuple(sheets))

    source = get_or_create_source(session, workspace_id, "excel", normalized_filename)
    job = new_job(session, source, "excel_validation")
    session.commit()
    try:
        parsed = parse_excel(data)
    except ExcelIngestionError as error:
        persist_failure(session, source.id, job.id, error.code, "excel_extraction")
        raise ExcelJobError(error.code, error.message, error.status_code, source.id, job.id) from error
    except Exception as error:
        persist_failure(session, source.id, job.id, "excel_extraction_failed", "excel_extraction")
        raise ExcelJobError("excel_extraction_failed", "Excel extraction failed unexpectedly.", 500, source.id, job.id) from error

    stored_path: Path | None = None
    created_file = False
    try:
        relative_path, stored_path, created_file = store_excel(data, workspace_id, checksum, storage_root)
        version = session.scalar(select(func.max(Document.version)).where(Document.source_id == source.id)) or 0
        metadata = {
            "ingestion_job_id": str(job.id),
            "source_id": str(source.id),
            "content_type": content_type.split(";", 1)[0].strip().lower(),
            "checksum_sha256": checksum,
            "storage_path": relative_path,
            "original_filename": normalized_filename,
            **parsed,
        }
        document = Document(
            source_id=source.id,
            filename=normalized_filename,
            checksum=checksum,
            version=version + 1,
            parsed_metadata=metadata,
        )
        session.add(document)
        session.flush()
        persist_evidence(
            session,
            workspace_id,
            excel_evidence_chunks(
                source_id=source.id,
                document_id=document.id,
                workspace_id=workspace_id,
                filename=normalized_filename,
                parsed_metadata=metadata,
            ),
        )
        source.status = "ready"
        source.source_version = checksum[:16]
        job.stage, job.progress, job.status = "excel_extraction", 100, "completed"
        job.finished_at = datetime.now(UTC)
        session.commit()
        return ExcelIngestionResult(source.id, document.id, job.id, "completed", False, parsed["sheet_count"], tuple(parsed["sheets"]))
    except Exception as error:
        session.rollback()
        if stored_path is not None and created_file:
            remove_stored_upload(stored_path)
        persist_failure(session, source.id, job.id, "excel_persistence_failed", "excel_extraction")
        raise ExcelJobError(
            "excel_persistence_failed", "Excel extraction completed, but its result could not be stored.",
            500, source.id, job.id,
        ) from error
