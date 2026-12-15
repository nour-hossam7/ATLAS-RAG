"""Shared source and ingestion-job lifecycle used by file ingestion services."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.db.models import IngestionJob, Source


def new_job(session: Session, source: Source, stage: str) -> IngestionJob:
    previous = session.scalar(
        select(IngestionJob).where(IngestionJob.source_id == source.id)
        .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc()).limit(1)
    )
    job = IngestionJob(
        source_id=source.id,
        stage=stage,
        status="running",
        progress=5,
        retry_count=previous.retry_count + 1 if previous and previous.status in {"failed", "partial"} else 0,
        started_at=datetime.now(UTC),
    )
    session.add(job)
    session.flush()
    return job


def get_or_create_source(session: Session, workspace_id: UUID, source_type: str, filename: str) -> Source:
    source = session.scalar(
        select(Source).where(Source.workspace_id == workspace_id, Source.source_type == source_type, Source.name == filename)
        .order_by(Source.created_at.desc()).limit(1)
    )
    if source is None:
        content_type = "application/pdf" if source_type == "pdf" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        source = Source(
            workspace_id=workspace_id,
            source_type=source_type,
            name=filename,
            status="indexing",
            config={"original_filename": filename, "content_type": content_type},
        )
        session.add(source)
        session.flush()
    else:
        source.status = "indexing"
    return source


def find_duplicate(session: Session, workspace_id: UUID, source_type: str, checksum: str):
    from atlas_rag.db.models import Document

    return session.execute(
        select(Document, Source).join(Source, Document.source_id == Source.id)
        .where(Source.workspace_id == workspace_id, Source.source_type == source_type, Document.checksum == checksum)
        .order_by(Document.created_at.asc())
    ).first()


def persist_failure(session: Session, source_id: UUID, job_id: UUID, code: str, stage: str) -> None:
    source, job = session.get(Source, source_id), session.get(IngestionJob, job_id)
    if source is None or job is None:
        raise RuntimeError("Ingestion source/job disappeared before failure could be recorded")
    source.status = "failed"
    job.status = "failed"
    job.stage = stage
    job.failure_code = code
    job.finished_at = datetime.now(UTC)
    session.commit()
