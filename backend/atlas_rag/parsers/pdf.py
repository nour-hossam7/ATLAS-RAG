"""Bounded, page-aware PDF validation and text extraction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath

from bidi.algorithm import get_display
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from atlas_rag.normalization.text import detect_language

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 200
MAX_PDF_TEXT_CHARACTERS = 2_000_000
PDF_CONTENT_TYPE = "application/pdf"


class PDFIngestionError(ValueError):
    """An expected, safe-to-report PDF ingestion error."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedPDF:
    filename: str
    checksum: str


@dataclass(frozen=True)
class PDFPage:
    page_number: int
    text: str
    language: str
    checksum: str


@dataclass(frozen=True)
class ParsedPDF:
    pages: tuple[PDFPage, ...]
    language: str
    extraction_status: str

    @property
    def page_count(self) -> int:
        return len(self.pages)


def validate_pdf_upload_metadata(filename: str, content_type: str) -> str:
    """Validate filename and media type before accepting the request body."""
    normalized_filename = PurePosixPath(filename.replace("\\", "/")).name.strip()
    if (
        not normalized_filename
        or normalized_filename in {".", ".."}
        or len(normalized_filename) > 240
        or any(ord(character) < 32 for character in normalized_filename)
    ):
        raise PDFIngestionError("invalid_filename", "A valid PDF filename is required.", 400)
    if normalized_filename.lower().endswith(".pdf") is False:
        raise PDFIngestionError("unsupported_file_type", "Only .pdf files are accepted.", 415)
    if content_type.split(";", 1)[0].strip().lower() != PDF_CONTENT_TYPE:
        raise PDFIngestionError("unsupported_content_type", "Content-Type must be application/pdf.", 415)
    return normalized_filename


def validate_pdf_upload(filename: str, content_type: str, data: bytes) -> ValidatedPDF:
    """Validate the client-supplied type/name and bounded PDF payload."""

    normalized_filename = validate_pdf_upload_metadata(filename, content_type)
    if not data:
        raise PDFIngestionError("empty_upload", "The uploaded PDF is empty.", 400)
    if len(data) > MAX_PDF_BYTES:
        raise PDFIngestionError("pdf_too_large", "The PDF exceeds the configured upload limit.", 413)
    if b"%PDF-" not in data[:1024]:
        raise PDFIngestionError("invalid_pdf_header", "The uploaded file is not a valid PDF.", 422)
    return ValidatedPDF(normalized_filename, hashlib.sha256(data).hexdigest())


def _language_of(text: str) -> str:
    return detect_language(text)


def _logical_arabic_score(text: str) -> int:
    """Score how closely an Arabic line matches standard logical word order."""
    score = 0
    for token in re.findall(r"[\u0621-\u064a\u0671]+", text):
        if len(token) >= 4 and token.startswith(("ال", "وال", "بال", "كال", "فال", "لل")):
            score += 2
        if len(token) >= 3 and token.endswith(("ة", "ى", "اً", "يا")):
            score += 2
        if len(token) >= 4 and token.endswith("لا"):
            score -= 3
        if len(token) >= 3 and token.startswith("ة"):
            score -= 3
    if re.search(r"^\s*[.،؛؟!]", text):
        score -= 2
    return score


def _restore_arabic_visual_order(text: str) -> str:
    """Restore logical Arabic order only when extracted lines are in visual order.

    Pre-shaped visual PDFs emit Arabic Presentation Forms (U+FB50..U+FEFC) or
    reversed letter sequences; standard logical-order PDFs already yield readable
    Unicode Arabic in layout mode and must not be inverted.
    """
    arabic_ranges = (
        (0x0600, 0x06FF),
        (0x0750, 0x077F),
        (0x08A0, 0x08FF),
        (0xFB50, 0xFDFF),
        (0xFE70, 0xFEFC),
    )

    def contains_arabic(line: str) -> bool:
        return any(
            lower <= ord(character) <= upper
            for character in line
            for lower, upper in arabic_ranges
        )

    def is_visual_arabic_line(line: str) -> bool:
        if any(0xFB50 <= ord(ch) <= 0xFEFC for ch in line):
            return True
        flipped = get_display(line, base_dir="R")
        return _logical_arabic_score(flipped) > _logical_arabic_score(line)

    output_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if contains_arabic(stripped) and is_visual_arabic_line(stripped):
            output_lines.append(get_display(stripped, base_dir="R"))
        else:
            output_lines.append(stripped)
    return "\n".join(output_lines)


def parse_pdf(data: bytes) -> ParsedPDF:
    """Extract text independently per page, using layout mode for RTL fidelity."""

    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise PDFIngestionError("encrypted_pdf", "Encrypted PDFs are not supported.", 422)
        page_count = len(reader.pages)
        if page_count == 0:
            raise PDFIngestionError("pdf_has_no_pages", "The PDF has no pages.", 422)
        if page_count > MAX_PDF_PAGES:
            raise PDFIngestionError("pdf_too_many_pages", "The PDF exceeds the page limit.", 413)

        pages: list[PDFPage] = []
        total_characters = 0
        for page_number, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text(extraction_mode="layout") or ""
            text = _restore_arabic_visual_order(extracted).strip()
            total_characters += len(text)
            if total_characters > MAX_PDF_TEXT_CHARACTERS:
                raise PDFIngestionError("pdf_text_too_large", "Extracted PDF text exceeds the configured limit.", 413)
            pages.append(
                PDFPage(
                    page_number=page_number,
                    text=text,
                    language=_language_of(text),
                    checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
            )
    except PDFIngestionError:
        raise
    except (PdfReadError, OSError, ValueError, EOFError, IndexError) as error:
        raise PDFIngestionError("malformed_pdf", "The PDF could not be parsed safely.", 422) from error

    language = _language_of("\n".join(page.text for page in pages))
    has_text = any(re.search(r"\S", page.text) for page in pages)
    return ParsedPDF(
        pages=tuple(pages),
        language=language,
        extraction_status="completed" if has_text else "unsupported_ocr_required",
    )
