"""Unit and optional PostgreSQL integration tests for Excel ingestion."""

from __future__ import annotations

import asyncio
import io
import os
from datetime import date
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from fastapi import FastAPI
from openpyxl import Workbook
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from atlas_rag.api.routes.sources import router as source_router
from atlas_rag.db.models import Document, EvidenceItem, IngestionJob, Source, Workspace
from atlas_rag.db.session import get_session
from atlas_rag.ingestion.excel import ExcelJobError, ingest_excel
from atlas_rag.parsers import excel as excel_parser
from atlas_rag.parsers.excel import EXCEL_CONTENT_TYPE, ExcelIngestionError, parse_excel, validate_excel_upload


def make_workbook_bytes() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "English and العربية"
    sheet.append(["Name", "Count", "Date", "Enabled", "Arabic", "Formula"])
    sheet.append(["Widget", 12, date(2026, 1, 2), True, "منتج", "=1+1"])
    sheet["G2"] = None
    workbook.create_sheet("Empty")
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


def test_synthetic_workbook_preserves_sheets_headers_positions_and_bilingual_content() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/ecommerce_operations.xlsx"
    parsed = parse_excel(path.read_bytes())
    assert [sheet["sheet_name"] for sheet in parsed["sheets"]] == [
        "Products", "Inventory", "Sales", "Monthly Targets", "Suppliers", "Returns"
    ]
    products = parsed["sheets"][0]
    assert products["sheet_order"] == 1
    assert products["headers"][0:4] == ["product_id", "sku", "name_en", "name_ar"]
    assert products["rows"][0]["cells"][0]["coordinate"] == "A1"
    assert products["rows"][0]["cells"][0]["row"] == 1
    assert products["rows"][0]["cells"][3]["column"] == 4
    all_text = [cell["value"] for sheet in parsed["sheets"] for row in sheet["rows"] for cell in row["cells"] if cell["type"] == "text"]
    assert any(any("\u0600" <= char <= "\u06ff" for char in value) for value in all_text)
    assert any("LATIN" in __import__("unicodedata").name(char, "") for value in all_text for char in value)


def test_cell_types_and_formula_are_preserved_without_evaluation() -> None:
    parsed = parse_excel(make_workbook_bytes())
    sheet = parsed["sheets"][0]
    cells = {cell["coordinate"]: cell for row in sheet["rows"] for cell in row["cells"]}
    assert cells["B2"]["type"] == "integer" and cells["B2"]["value"] == 12
    assert cells["C2"]["type"] == "date" and cells["C2"]["value"] == "2026-01-02"
    assert cells["D2"]["type"] == "boolean" and cells["D2"]["value"] is True
    assert cells["E2"]["value"] == "منتج"
    assert cells["F2"]["type"] == "formula" and cells["F2"]["value"] == "=1+1"
    assert cells["G2"]["type"] == "empty" and cells["G2"]["value"] is None
    assert parsed["formula_policy"].find("never evaluated") >= 0
    assert parsed["sheets"][1]["sheet_name"] == "Empty"
    assert parsed["sheets"][1]["row_count"] == 0
    assert parsed["sheets"][1]["rows"] == []


def test_empty_workbook_and_malformed_package_are_rejected() -> None:
    empty = Workbook()
    empty.active.delete_rows(1, 1)
    stream = io.BytesIO()
    empty.save(stream)
    with pytest.raises(ExcelIngestionError) as empty_error:
        parse_excel(stream.getvalue())
    with pytest.raises(ExcelIngestionError) as malformed_error:
        parse_excel(b"PK\x03\x04not a zip file")
    assert empty_error.value.code == "empty_workbook"
    assert malformed_error.value.code == "malformed_excel"


def test_upload_metadata_signature_and_file_size_limits() -> None:
    data = make_workbook_bytes()
    assert validate_excel_upload("C:\\client\\book.xlsx", EXCEL_CONTENT_TYPE, data)[0] == "book.xlsx"
    with pytest.raises(ExcelIngestionError) as extension:
        validate_excel_upload("book.xlsm", EXCEL_CONTENT_TYPE, data)
    with pytest.raises(ExcelIngestionError) as media:
        validate_excel_upload("book.xlsx", "application/octet-stream", data)
    with pytest.raises(ExcelIngestionError) as signature:
        validate_excel_upload("book.xlsx", EXCEL_CONTENT_TYPE, b"not an excel file")
    with pytest.raises(ExcelIngestionError) as oversized:
        validate_excel_upload("book.xlsx", EXCEL_CONTENT_TYPE, b"x" * (excel_parser.MAX_EXCEL_BYTES + 1))
    assert extension.value.code == "unsupported_file_type"
    assert media.value.code == "unsupported_content_type"
    assert signature.value.code == "invalid_excel_signature"
    assert oversized.value.code == "excel_too_large"


def test_worksheet_and_total_cell_resource_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    data = make_workbook_bytes()
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_SHEETS", 1)
    with pytest.raises(ExcelIngestionError) as sheet_limit:
        parse_excel(data)
    assert sheet_limit.value.code == "excel_too_many_sheets"
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_SHEETS", 20)
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_COLUMNS", 1)
    with pytest.raises(ExcelIngestionError) as column_limit:
        parse_excel(data)
    assert column_limit.value.code == "excel_sheet_dimensions_exceeded"
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_COLUMNS", 256)
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_ROWS_PER_SHEET", 1)
    with pytest.raises(ExcelIngestionError) as row_limit:
        parse_excel(data)
    assert row_limit.value.code == "excel_sheet_dimensions_exceeded"
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_ROWS_PER_SHEET", 50_000)
    monkeypatch.setattr(excel_parser, "MAX_EXCEL_CELLS", 1)
    with pytest.raises(ExcelIngestionError) as cell_limit:
        parse_excel(data)
    assert cell_limit.value.code == "excel_cell_limit_exceeded"


def test_api_rejects_invalid_excel_content_type_and_signature() -> None:
    app = FastAPI()
    app.include_router(source_router, prefix="/api/v1")
    app.dependency_overrides[get_session] = lambda: None

    async def run() -> tuple[httpx.Response, httpx.Response]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            wrong_type = await client.post(
                f"/api/v1/workspaces/{uuid4()}/sources/files", content=b"x",
                headers={"content-type": "text/plain", "x-filename": "book.xlsx"},
            )
            bad_signature = await client.post(
                f"/api/v1/workspaces/{uuid4()}/sources/files", content=b"not xlsx",
                headers={"content-type": EXCEL_CONTENT_TYPE, "x-filename": "book.xlsx"},
            )
            return wrong_type, bad_signature

    wrong_type, bad_signature = asyncio.run(run())
    assert wrong_type.status_code == 415
    assert wrong_type.json()["detail"]["code"] == "unsupported_content_type"
    assert bad_signature.status_code == 422
    assert bad_signature.json()["detail"]["code"] == "invalid_excel_signature"


@pytest.fixture
def postgres_session():
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is not configured for Excel persistence integration tests")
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


def test_excel_database_persistence_duplicate_retry_failure_and_storage(postgres_session: Session, tmp_path) -> None:
    workspace = Workspace(name="Excel ingestion test", slug=f"excel-test-{uuid4()}")
    postgres_session.add(workspace)
    postgres_session.commit()
    invalid = b"PK\x03\x04broken"
    with pytest.raises(ExcelJobError) as failure:
        ingest_excel(postgres_session, workspace.id, "retry.xlsx", EXCEL_CONTENT_TYPE, invalid, tmp_path)
    failed_job = postgres_session.get(IngestionJob, failure.value.job_id)
    failed_source = postgres_session.get(Source, failure.value.source_id)
    assert failed_job is not None and failed_job.status == "failed"
    assert failed_source is not None and failed_source.status == "failed"
    assert postgres_session.scalar(select(func.count()).select_from(Document).where(Document.source_id == failed_source.id)) == 0
    assert postgres_session.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.source_id == failed_source.id)) == 0

    data = make_workbook_bytes()
    complete = ingest_excel(postgres_session, workspace.id, "retry.xlsx", EXCEL_CONTENT_TYPE, data, tmp_path)
    document = postgres_session.get(Document, complete.document_id)
    job = postgres_session.get(IngestionJob, complete.job_id)
    source = postgres_session.get(Source, complete.source_id)
    assert document is not None and document.parsed_metadata["source_id"] == str(source.id)
    assert document.parsed_metadata["ingestion_job_id"] == str(job.id)
    assert document.parsed_metadata["sheets"][0]["rows"][1]["cells"][0]["value"] == "Widget"
    assert job is not None and job.retry_count == 1 and job.status == "completed"
    assert source is not None and source.status == "ready"
    path = tmp_path / str(workspace.id) / f"{document.checksum}.xlsx"
    assert path.is_file() and path.read_bytes() == data
    persisted_evidence = postgres_session.scalars(
        select(EvidenceItem).where(EvidenceItem.document_id == document.id).order_by(EvidenceItem.stable_key)
    ).all()
    assert persisted_evidence
    assert all(item.source_id == complete.source_id and item.workspace_id == workspace.id for item in persisted_evidence)
    assert all(item.kind == "excel_row" and item.content for item in persisted_evidence)
    assert all(item.provenance["kind"] == "excel" and item.provenance["workbook"] == "retry.xlsx" for item in persisted_evidence)
    assert all(item.structured_payload["original_content"] for item in persisted_evidence)
    duplicate = ingest_excel(postgres_session, workspace.id, "renamed.xlsx", EXCEL_CONTENT_TYPE, data, tmp_path)
    assert duplicate.duplicate and duplicate.document_id == document.id
    assert postgres_session.scalar(select(func.count()).select_from(Document).where(Document.source_id == source.id)) == 1
    assert postgres_session.scalar(
        select(func.count()).select_from(EvidenceItem).where(EvidenceItem.document_id == document.id)
    ) == len(persisted_evidence)

    app = FastAPI()
    app.include_router(source_router, prefix="/api/v1")
    app.dependency_overrides[get_session] = lambda: postgres_session

    async def send_duplicate() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(
                f"/api/v1/workspaces/{workspace.id}/sources/files",
                content=data,
                headers={"content-type": EXCEL_CONTENT_TYPE, "x-filename": "api-copy.xlsx"},
            )

    api_response = asyncio.run(send_duplicate())
    assert api_response.status_code == 200
    assert api_response.json()["status"] == "duplicate"
    assert api_response.json()["sheets"][0]["sheet_name"] == "English and العربية"
