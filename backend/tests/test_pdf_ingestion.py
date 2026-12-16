"""Unit and optional PostgreSQL integration tests for PDF ingestion."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from atlas_rag.api.routes.sources import router as source_router
from atlas_rag.db.models import Document, EvidenceItem, IngestionJob, Source, Workspace
from atlas_rag.db.session import get_session
from atlas_rag.ingestion.pdf import PDFJobError, ingest_pdf
from atlas_rag.parsers.pdf import (
    MAX_PDF_BYTES,
    PDFIngestionError,
    parse_pdf,
    validate_pdf_upload,
)
from atlas_rag.parsers import pdf as pdf_parser
from atlas_rag.normalization.text import normalize_text


def make_pdf(*pages: str) -> bytes:
    stream = io.BytesIO()
    pdf = canvas.Canvas(stream)
    for text in pages:
        pdf.drawString(48, 780, text)
        pdf.showPage()
    pdf.save()
    return stream.getvalue()


def test_valid_single_page_pdf_extracts_english_text_and_page_metadata() -> None:
    parsed = parse_pdf(make_pdf("Return requests are accepted within fourteen days."))

    assert parsed.extraction_status == "completed"
    assert parsed.page_count == 1
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].language == "en"
    assert "fourteen days" in parsed.pages[0].text
    assert len(parsed.pages[0].checksum) == 64


def test_multi_page_pdf_retains_one_based_page_provenance() -> None:
    parsed = parse_pdf(make_pdf("First page content", "Second page content"))

    assert parsed.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]
    assert "First page" in parsed.pages[0].text
    assert "Second page" in parsed.pages[1].text


def test_arabic_and_english_text_are_supported() -> None:
    from pathlib import Path

    english = parse_pdf(make_pdf("Return policy in English"))
    arabic_path = Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/policies/POL-RETURNS_v1.0_ar.pdf"
    arabic = parse_pdf(arabic_path.read_bytes())

    assert english.pages[0].language == "en"
    assert arabic.pages[0].language == "mixed"
    assert any("\ufb50" <= character <= "\ufeff" for character in arabic.pages[0].text)


def test_synthetic_arabic_returns_pdf_uses_layout_mode_and_preserves_14() -> None:
    from pathlib import Path

    pdf_path = Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/policies/POL-RETURNS_v1.0_ar.pdf"
    page = PdfReader(str(pdf_path)).pages[0]
    plain_text = page.extract_text(extraction_mode="plain") or ""
    layout_text = page.extract_text(extraction_mode="layout") or ""
    parsed = parse_pdf(pdf_path.read_bytes())
    dataset_path = pdf_path.parents[1] / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    expected_body = next(
        document["sections"][0]["body"]
        for document in dataset["policy_documents"]
        if document["policy_id"] == "POL-RETURNS" and document["language"] == "ar"
    )
    normalized_text = normalize_text(parsed.pages[0].text)

    assert "\u0664\u0661" in plain_text
    assert "\u0661\u0664" in layout_text
    assert "\u0664\u0661" not in layout_text
    assert "\u0661\u0664" in parsed.pages[0].text
    assert " ".join(expected_body.split()[:6]) in normalized_text
    assert "\u0664\u0661" not in normalized_text
    assert parsed.pages[0].page_number == 1


def test_malformed_pdf_is_rejected() -> None:
    with pytest.raises(PDFIngestionError, match="could not be parsed") as error:
        parse_pdf(b"%PDF-1.4\nthis is not a PDF body")

    assert error.value.code == "malformed_pdf"
    assert error.value.status_code == 422


def test_page_limit_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf_parser, "MAX_PDF_PAGES", 1)
    with pytest.raises(PDFIngestionError) as error:
        parse_pdf(make_pdf("page one", "page two"))

    assert error.value.code == "pdf_too_many_pages"
    assert error.value.status_code == 413


def test_textless_pdf_is_marked_unsupported_without_ocr() -> None:
    parsed = parse_pdf(make_pdf("", "   "))

    assert parsed.page_count == 2
    assert parsed.extraction_status == "unsupported_ocr_required"
    assert all(not page.text for page in parsed.pages)


def test_upload_extension_content_type_and_size_are_validated() -> None:
    content = make_pdf("Policy text")
    with pytest.raises(PDFIngestionError) as extension_error:
        validate_pdf_upload("policy.txt", "application/pdf", content)
    with pytest.raises(PDFIngestionError) as media_error:
        validate_pdf_upload("policy.pdf", "text/plain", content)
    with pytest.raises(PDFIngestionError) as size_error:
        validate_pdf_upload("policy.pdf", "application/pdf", b"%PDF-" + b"x" * MAX_PDF_BYTES)

    assert extension_error.value.code == "unsupported_file_type"
    assert media_error.value.code == "unsupported_content_type"
    assert size_error.value.code == "pdf_too_large"
    assert validate_pdf_upload("C:\\client\\policy.PDF", "application/pdf; charset=binary", content).filename == "policy.PDF"


def test_pdf_upload_endpoint_rejects_invalid_type_and_stream_size() -> None:
    app = FastAPI()
    app.include_router(source_router, prefix="/api/v1")
    app.dependency_overrides[get_session] = lambda: None

    async def run_requests() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            invalid = await client.post(
                f"/api/v1/workspaces/{uuid4()}/sources/files",
                content=make_pdf("data"),
                headers={"content-type": "text/plain", "x-filename": "policy.pdf"},
            )
            oversized = await client.post(
                f"/api/v1/workspaces/{uuid4()}/sources/files",
                content=b"%PDF-" + b"x" * MAX_PDF_BYTES,
                headers={"content-type": "application/pdf", "x-filename": "policy.pdf"},
            )
        return invalid, oversized

    invalid, oversized = asyncio.run(run_requests())
    assert invalid.status_code == 415
    assert invalid.json()["detail"]["code"] == "unsupported_content_type"
    assert oversized.status_code == 413
    assert oversized.json()["detail"]["code"] == "pdf_too_large"


@pytest.fixture
def postgres_session():
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is not configured for PDF persistence integration tests")
    engine = create_engine(database_url, pool_pre_ping=True)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def test_database_persistence_duplicate_retry_and_failure_statuses(postgres_session: Session, tmp_path) -> None:
    workspace = Workspace(name="PDF ingestion test", slug=f"pdf-test-{uuid4()}")
    postgres_session.add(workspace)
    postgres_session.commit()

    malformed_bytes = b"%PDF-1.4\ninvalid body"
    with pytest.raises(PDFJobError) as first_failure:
        ingest_pdf(
            postgres_session,
            workspace.id,
            "retry.pdf",
            "application/pdf",
            malformed_bytes,
            tmp_path,
        )
    failed_job = postgres_session.get(IngestionJob, first_failure.value.job_id)
    failed_source = postgres_session.get(Source, first_failure.value.source_id)
    assert failed_job is not None and failed_job.status == "failed"
    assert failed_source is not None and failed_source.status == "failed"
    assert postgres_session.scalar(select(func.count()).select_from(Document).where(Document.source_id == failed_source.id)) == 0
    assert postgres_session.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.source_id == failed_source.id)) == 0
    assert not (tmp_path / str(workspace.id) / f"{hashlib.sha256(malformed_bytes).hexdigest()}.pdf").exists()

    valid_bytes = make_pdf("Persisted page one", "Persisted page two")
    completed = ingest_pdf(postgres_session, workspace.id, "retry.pdf", "application/pdf", valid_bytes, tmp_path)
    document = postgres_session.get(Document, completed.document_id)
    completed_job = postgres_session.get(IngestionJob, completed.job_id)
    ready_source = postgres_session.get(Source, completed.source_id)
    assert document is not None
    assert document.parsed_metadata["ingestion_job_id"] == str(completed.job_id)
    assert document.parsed_metadata["source_id"] == str(completed.source_id)
    assert [page["page_number"] for page in document.parsed_metadata["pages"]] == [1, 2]
    assert "Persisted page one" in document.parsed_metadata["pages"][0]["text"]
    assert completed_job is not None and completed_job.retry_count == 1 and completed_job.status == "completed"
    assert ready_source is not None and ready_source.status == "ready"
    stored = tmp_path / str(workspace.id) / f"{document.checksum}.pdf"
    assert stored.is_file() and stored.read_bytes() == valid_bytes
    persisted_evidence = postgres_session.scalars(
        select(EvidenceItem).where(EvidenceItem.document_id == document.id).order_by(EvidenceItem.stable_key)
    ).all()
    assert persisted_evidence
    assert all(item.source_id == completed.source_id and item.workspace_id == workspace.id for item in persisted_evidence)
    assert all(item.kind == "pdf_chunk" and item.content for item in persisted_evidence)
    assert all(item.provenance["kind"] == "pdf" and item.provenance["page"] in {1, 2} for item in persisted_evidence)
    assert all(item.structured_payload["original_content"] for item in persisted_evidence)

    duplicate = ingest_pdf(postgres_session, workspace.id, "renamed-copy.pdf", "application/pdf", valid_bytes, tmp_path)
    assert duplicate.duplicate is True
    assert duplicate.document_id == completed.document_id
    assert duplicate.source_id == completed.source_id
    assert postgres_session.scalar(select(func.count()).select_from(Document).where(Document.source_id == completed.source_id)) == 1
    assert postgres_session.scalar(
        select(func.count()).select_from(EvidenceItem).where(EvidenceItem.document_id == document.id)
    ) == len(persisted_evidence)

    scanned = ingest_pdf(postgres_session, workspace.id, "scanned.pdf", "application/pdf", make_pdf(""), tmp_path)
    scanned_doc = postgres_session.get(Document, scanned.document_id)
    scanned_job = postgres_session.get(IngestionJob, scanned.job_id)
    scanned_source = postgres_session.get(Source, scanned.source_id)
    assert scanned.status == "unsupported"
    assert scanned_doc is not None and scanned_doc.parsed_metadata["extraction_status"] == "unsupported_ocr_required"
    assert scanned_job is not None and scanned_job.status == "failed"
    assert scanned_source is not None and scanned_source.status == "failed"
    assert postgres_session.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.document_id == scanned_doc.id)) == 0

    orphan_jobs = postgres_session.scalar(
        select(func.count())
        .select_from(IngestionJob)
        .outerjoin(Source, IngestionJob.source_id == Source.id)
        .where(IngestionJob.source_id.in_((failed_source.id, completed.source_id, scanned.source_id)))
        .where(Source.id.is_(None))
    )
    assert orphan_jobs == 0
    orphan_sources = postgres_session.scalar(
        select(func.count())
        .select_from(Source)
        .outerjoin(IngestionJob, Source.id == IngestionJob.source_id)
        .where(Source.id.in_((failed_source.id, completed.source_id, scanned.source_id)))
        .where(IngestionJob.id.is_(None))
    )
    assert orphan_sources == 0


def test_logical_arabic_lines_are_not_inverted_by_bidi_restoration() -> None:
    logical_sample = (
        "سياسة الإرجاع واسترداد الأموال\n"
        "يمكن طلب إرجاع المنتج خلال 14 يومًا تقويميًا من تاريخ التسليم.\n"
        "الشحن القياسي مجاني إذا وصل المجموع إلى 1500 جنيه."
    )
    restored = pdf_parser._restore_arabic_visual_order(logical_sample)
    assert "سياسة الإرجاع واسترداد الأموال" in restored
    assert "يمكن طلب إرجاع المنتج خلال 14" in restored
    assert "الشحن القياسي مجاني" in restored
    assert "ةسايس" not in restored

    visual_sample = "ﻉﺎﺟﺭﻹﺍ ﺔﺳﺎﻴﺳ"
    assert "سياسة الإرجاع" in normalize_text(pdf_parser._restore_arabic_visual_order(visual_sample))
