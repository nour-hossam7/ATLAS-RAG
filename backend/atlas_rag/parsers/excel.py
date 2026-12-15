"""Bounded, loss-aware extraction for non-macro Excel workbooks."""

from __future__ import annotations

import hashlib
import math
import zipfile
from datetime import date, datetime, time, timedelta
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException

MAX_EXCEL_BYTES = 20 * 1024 * 1024
MAX_EXCEL_SHEETS = 20
MAX_EXCEL_ROWS_PER_SHEET = 50_000
MAX_EXCEL_COLUMNS = 256
MAX_EXCEL_CELLS = 250_000
MAX_EXCEL_TEXT_CHARACTERS = 2_000_000
MAX_EXCEL_ZIP_ENTRIES = 5_000
MAX_EXCEL_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
EXCEL_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class ExcelIngestionError(ValueError):
    """An expected, safe-to-report workbook validation or extraction error."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_excel_upload_metadata(filename: str, content_type: str) -> str:
    name = PurePosixPath(filename.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."} or len(name) > 240 or any(ord(c) < 32 for c in name):
        raise ExcelIngestionError("invalid_filename", "A valid Excel filename is required.", 400)
    if not name.lower().endswith(".xlsx"):
        raise ExcelIngestionError("unsupported_file_type", "Only .xlsx files are accepted.", 415)
    if content_type.split(";", 1)[0].strip().lower() != EXCEL_CONTENT_TYPE:
        raise ExcelIngestionError("unsupported_content_type", "Content-Type must identify an .xlsx workbook.", 415)
    return name


def _check_package(data: bytes) -> None:
    if not data:
        raise ExcelIngestionError("empty_upload", "The uploaded workbook is empty.", 400)
    if len(data) > MAX_EXCEL_BYTES:
        raise ExcelIngestionError("excel_too_large", "The workbook exceeds the configured upload limit.", 413)
    if not data.startswith(b"PK\x03\x04"):
        raise ExcelIngestionError("invalid_excel_signature", "The upload is not an .xlsx package.", 422)
    try:
        with zipfile.ZipFile(BytesIO(data)) as package:
            entries = package.infolist()
            if len(entries) > MAX_EXCEL_ZIP_ENTRIES:
                raise ExcelIngestionError("excel_package_too_large", "The workbook package has too many entries.", 413)
            if any(entry.flag_bits & 0x1 for entry in entries):
                raise ExcelIngestionError("encrypted_excel", "Encrypted workbooks are not supported.", 422)
            if sum(entry.file_size for entry in entries) > MAX_EXCEL_UNCOMPRESSED_BYTES:
                raise ExcelIngestionError("excel_package_too_large", "The workbook expands beyond the configured limit.", 413)
            names = {entry.filename.lower() for entry in entries}
            if any("vbaproject" in name or name.startswith("xl/activex/") or name.startswith("xl/embeddings/") for name in names):
                raise ExcelIngestionError("unsupported_excel_content", "Macros and embedded executable content are not supported.", 422)
            if any(name.startswith("xl/externalLinks/".lower()) for name in names):
                raise ExcelIngestionError("unsupported_excel_content", "External workbook links are not supported.", 422)
            if "[content_types].xml" not in names or "xl/workbook.xml" not in names:
                raise ExcelIngestionError("invalid_excel_package", "The upload is not a valid .xlsx workbook package.", 422)
            if any(entry.compress_size == 0 and entry.file_size > 0 or entry.compress_size and entry.file_size / entry.compress_size > 200 for entry in entries):
                raise ExcelIngestionError("excel_package_too_large", "The workbook compression ratio exceeds the configured limit.", 413)
            bad_entry = package.testzip()
            if bad_entry:
                raise ExcelIngestionError("malformed_excel", "The workbook package is corrupt.", 422)
    except ExcelIngestionError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as error:
        raise ExcelIngestionError("malformed_excel", "The workbook could not be read safely.", 422) from error


def validate_excel_upload(filename: str, content_type: str, data: bytes) -> tuple[str, str]:
    normalized = validate_excel_upload_metadata(filename, content_type)
    if not data:
        raise ExcelIngestionError("empty_upload", "The uploaded workbook is empty.", 400)
    if len(data) > MAX_EXCEL_BYTES:
        raise ExcelIngestionError("excel_too_large", "The workbook exceeds the configured upload limit.", 413)
    if not data.startswith(b"PK\x03\x04"):
        raise ExcelIngestionError("invalid_excel_signature", "The upload is not an .xlsx package.", 422)
    return normalized, hashlib.sha256(data).hexdigest()


def _cell_value(cell: Any) -> tuple[str, Any]:
    value = cell.value
    if value is None:
        return "empty", None
    if cell.data_type == "f":
        return "formula", str(value)
    if cell.data_type == "e":
        return "error", str(value)
    if isinstance(value, bool):
        return "boolean", value
    if isinstance(value, datetime) and value.time().isoformat() == "00:00:00" and cell.is_date:
        return "date", value.date().isoformat()
    if isinstance(value, datetime):
        return "datetime", value.isoformat()
    if isinstance(value, date):
        return "date", value.isoformat()
    if isinstance(value, time):
        return "time", value.isoformat()
    if isinstance(value, timedelta):
        return "duration_seconds", value.total_seconds()
    if isinstance(value, int):
        return "integer", value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExcelIngestionError("invalid_excel_value", "The workbook contains a non-finite number.", 422)
        return "number", value
    if isinstance(value, str):
        return "text", value
    raise ExcelIngestionError("unsupported_excel_value", "The workbook contains an unsupported cell value.", 422)


def parse_excel(data: bytes) -> dict[str, Any]:
    """Extract workbook cells without evaluating formulas or altering cell positions."""
    _check_package(data)
    try:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=False, keep_links=False)
        if not workbook.worksheets:
            raise ExcelIngestionError("empty_workbook", "The workbook contains no worksheets.", 422)
        if len(workbook.worksheets) > MAX_EXCEL_SHEETS:
            raise ExcelIngestionError("excel_too_many_sheets", "The workbook exceeds the worksheet limit.", 413)
        sheets: list[dict[str, Any]] = []
        total_cells = 0
        total_text = 0
        for sheet_index, sheet in enumerate(workbook.worksheets, start=1):
            rows, columns = sheet.max_row or 0, sheet.max_column or 0
            if rows > MAX_EXCEL_ROWS_PER_SHEET or columns > MAX_EXCEL_COLUMNS:
                raise ExcelIngestionError("excel_sheet_dimensions_exceeded", "A worksheet exceeds the configured dimensions.", 413)
            total_cells += rows * columns
            if total_cells > MAX_EXCEL_CELLS:
                raise ExcelIngestionError("excel_cell_limit_exceeded", "The workbook exceeds the configured cell limit.", 413)
            extracted_rows: list[dict[str, Any]] = []
            headers: list[Any] = []
            for row_number, row in enumerate(sheet.iter_rows(), start=1):
                extracted_cells = []
                for column_number, cell in enumerate(row, start=1):
                    value_type, value = _cell_value(cell)
                    if isinstance(value, str):
                        total_text += len(value)
                        if total_text > MAX_EXCEL_TEXT_CHARACTERS:
                            raise ExcelIngestionError("excel_text_too_large", "Extracted workbook content exceeds the configured limit.", 413)
                    extracted_cells.append({
                        "row": row_number,
                        "column": column_number,
                        "coordinate": getattr(cell, "coordinate", f"{get_column_letter(column_number)}{row_number}"),
                        "type": value_type,
                        "value": value,
                    })
                if row_number == 1:
                    headers = [cell["value"] for cell in extracted_cells]
                extracted_rows.append({"row_number": row_number, "cells": extracted_cells})
            if not extracted_rows:
                rows = columns = 0
            sheets.append({
                "sheet_name": sheet.title,
                "sheet_order": sheet_index,
                "state": sheet.sheet_state,
                "row_count": rows,
                "column_count": columns,
                "header_row": 1 if any(value is not None for value in headers) else None,
                "headers": headers,
                "rows": extracted_rows,
            })
        workbook.close()
    except ExcelIngestionError:
        raise
    except (InvalidFileException, OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise ExcelIngestionError("malformed_excel", "The workbook could not be parsed safely.", 422) from error
    if not sheets or not any(sheet["row_count"] and sheet["column_count"] for sheet in sheets):
        raise ExcelIngestionError("empty_workbook", "The workbook contains no worksheet cells.", 422)
    if not any(cell["type"] != "empty" for sheet in sheets for row in sheet["rows"] for cell in row["cells"]):
        raise ExcelIngestionError("empty_workbook", "The workbook contains no non-empty cell values.", 422)
    return {"extraction_status": "completed", "formula_policy": "formula expressions are preserved as text; formulas are never evaluated", "sheet_count": len(sheets), "sheets": sheets}
