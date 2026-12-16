"""Raw file upload API for supported source-document types."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from atlas_rag.db.models import Document, EvidenceItem, IngestionJob
from atlas_rag.db.session import get_session
from atlas_rag.ingestion.excel import ExcelJobError, ExcelIngestionResult, ingest_excel
from atlas_rag.ingestion.pdf import PDFJobError, PDFIngestionResult, ingest_pdf
from atlas_rag.parsers.excel import (
    MAX_EXCEL_BYTES,
    ExcelIngestionError,
    validate_excel_upload_metadata,
)
from atlas_rag.parsers.pdf import MAX_PDF_BYTES, PDFIngestionError, validate_pdf_upload_metadata
from atlas_rag.retrieval.bm25 import BM25IndexBuildError, build_bm25_index
from atlas_rag.embeddings.service import embed_missing_evidence
from sqlalchemy import select

router = APIRouter(tags=["sources"])


class PDFPageResponse(BaseModel):
    page_number: int
    language: str
    character_count: int


class PDFIngestionResponse(BaseModel):
    source_id: UUID
    document_id: UUID
    job_id: UUID
    status: Literal["completed", "duplicate", "unsupported"]
    duplicate: bool
    page_count: int
    pages: list[PDFPageResponse]
    failure_code: str | None = None


class ExcelSheetResponse(BaseModel):
    sheet_name: str
    sheet_order: int
    row_count: int
    column_count: int
    header_row: int | None


class ExcelIngestionResponse(BaseModel):
    source_id: UUID
    document_id: UUID
    job_id: UUID
    status: Literal["completed", "duplicate"]
    duplicate: bool
    sheet_count: int
    sheets: list[ExcelSheetResponse]
    failure_code: str | None = None


def _response(result: PDFIngestionResult) -> PDFIngestionResponse:
    return PDFIngestionResponse(
        source_id=result.source_id,
        document_id=result.document_id,
        job_id=result.job_id,
        status=result.status,  # type: ignore[arg-type]
        duplicate=result.duplicate,
        page_count=result.page_count,
        pages=[PDFPageResponse(**page.__dict__) for page in result.pages],
        failure_code=result.failure_code,
    )


def _excel_response(result: ExcelIngestionResult) -> ExcelIngestionResponse:
    return ExcelIngestionResponse(
        source_id=result.source_id,
        document_id=result.document_id,
        job_id=result.job_id,
        status=result.status,  # type: ignore[arg-type]
        duplicate=result.duplicate,
        sheet_count=result.sheet_count,
        sheets=[ExcelSheetResponse(**{key: sheet[key] for key in ("sheet_name", "sheet_order", "row_count", "column_count", "header_row")}) for sheet in result.sheets],
        failure_code=result.failure_code,
    )


@router.post(
    "/workspaces/{workspace_id}/sources/files",
    response_model=PDFIngestionResponse | ExcelIngestionResponse,
    status_code=201,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/pdf": {"schema": {"type": "string", "format": "binary"}},
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": {"type": "string", "format": "binary"}
                },
            },
        }
    },
)
async def upload_source_file(
    workspace_id: UUID,
    request: Request,
    response: Response,
    filename: str = Header(alias="X-Filename"),
    session: Session = Depends(get_session),
) -> PDFIngestionResponse | ExcelIngestionResponse:
    """Accept PDF or .xlsx raw bodies, selected by validated filename and media type.

    Streaming applies the selected format's byte cap before full buffering.
    """

    content_type = request.headers.get("content-type", "")
    is_excel = filename.lower().endswith((".xlsx", ".xls", ".xlsm"))
    try:
        if is_excel:
            validate_excel_upload_metadata(filename, content_type)
            max_bytes = MAX_EXCEL_BYTES
        else:
            validate_pdf_upload_metadata(filename, content_type)
            max_bytes = MAX_PDF_BYTES
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError as error:
                raise PDFIngestionError("invalid_content_length", "Content-Length must be a valid integer.", 400) from error
            if declared_size < 0:
                raise PDFIngestionError("invalid_content_length", "Content-Length cannot be negative.", 400)
            if declared_size > max_bytes:
                error = ExcelIngestionError if is_excel else PDFIngestionError
                raise error("excel_too_large" if is_excel else "pdf_too_large", "The upload exceeds the configured size limit.", 413)

        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > max_bytes:
                error = ExcelIngestionError if is_excel else PDFIngestionError
                raise error("excel_too_large" if is_excel else "pdf_too_large", "The upload exceeds the configured size limit.", 413)
            body.extend(chunk)

        result = (
            ingest_excel(session, workspace_id, filename, content_type, bytes(body))
            if is_excel
            else ingest_pdf(session, workspace_id, filename, content_type, bytes(body))
        )
        is_unsupported_pdf = isinstance(result, PDFIngestionResult) and result.status == "unsupported"
        if not is_unsupported_pdf:
            failure_code: str | None = None
            try:
                build_bm25_index(session, workspace_id)
            except BM25IndexBuildError:
                failure_code = "bm25_index_failed"
            if failure_code is None:
                evidence_ids = session.scalars(
                    select(EvidenceItem.id)
                    .where(EvidenceItem.document_id == result.document_id)
                    .order_by(EvidenceItem.id)
                ).all()
                try:
                    embed_missing_evidence(session, evidence_ids=evidence_ids)
                except Exception:
                    session.rollback()
                    failure_code = "embedding_failed"
            if failure_code is not None:
                session.rollback()
                job = session.get(IngestionJob, result.job_id)
                if job is not None:
                    job.stage = "bm25_indexing" if failure_code == "bm25_index_failed" else "embedding"
                    job.status = "partial"
                    job.failure_code = failure_code
                    job.finished_at = datetime.now(UTC)
                    session.commit()
                result = replace(result, failure_code=failure_code)
    except PDFJobError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "source_id": str(error.source_id), "job_id": str(error.job_id)},
        ) from error
    except ExcelJobError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "source_id": str(error.source_id), "job_id": str(error.job_id)},
        ) from error
    except PDFIngestionError as error:
        raise HTTPException(status_code=error.status_code, detail={"code": error.code, "message": error.message}) from error
    except ExcelIngestionError as error:
        raise HTTPException(status_code=error.status_code, detail={"code": error.code, "message": error.message}) from error

    if isinstance(result, PDFIngestionResult) and result.status == "duplicate":
        response.status_code = 200
    elif isinstance(result, PDFIngestionResult) and result.status == "unsupported":
        response.status_code = 422
    elif isinstance(result, ExcelIngestionResult):
        if result.duplicate:
            response.status_code = 200
        return _excel_response(result)
    return _response(result)
