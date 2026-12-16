"""Validated evidence and source-location contracts."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, model_validator

SHA256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class PDFProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pdf"]
    page: PositiveInt
    page_text_sha256: SHA256
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_character_range(self) -> "PDFProvenance":
        if self.end_char <= self.start_char:
            raise ValueError("PDF provenance character range must be non-empty")
        return self


class ExcelCellSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    coordinate: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class ExcelProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["excel"]
    workbook: str = Field(min_length=1)
    sheet: str = Field(min_length=1)
    sheet_order: PositiveInt
    row_start: PositiveInt
    row_end: PositiveInt
    cell_references: tuple[str, ...] = Field(min_length=1)
    cell_spans: tuple[ExcelCellSpan, ...] = Field(min_length=1)
    column_headers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_cell_locations(self) -> "ExcelProvenance":
        if self.row_end < self.row_start:
            raise ValueError("Excel provenance row range is invalid")
        if tuple(span.coordinate for span in self.cell_spans) != self.cell_references:
            raise ValueError("Excel cell spans must match the cited cell references")
        return self


class SQLProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    kind: Literal["sql"]
    source_id: UUID
    source_database: Literal["atlas_ecommerce_source"]
    schema_name: str = Field(alias="schema", min_length=1)
    table: str = Field(min_length=1)
    query_run_id: UUID
    stable_record_key: str = Field(min_length=1)


EvidenceProvenance = Annotated[
    Union[PDFProvenance, ExcelProvenance, SQLProvenance], Field(discriminator="kind")
]


class EvidenceChunk(BaseModel):
    """Canonical parsed evidence contract before persistence or downstream indexing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: UUID
    workspace_id: UUID
    stable_key: str = Field(min_length=1, max_length=512)
    source_id: UUID
    document_id: UUID | None
    kind: Literal["pdf_chunk", "excel_row", "sql_record"]
    content_type: Literal["text", "structured_row", "structured_record"]
    original_content: str = Field(min_length=1)
    normalized_content: str = Field(min_length=1)
    content_hash: SHA256
    language: Literal["ar", "en", "mixed", "undetermined"]
    chunk_index: int = Field(ge=0)
    provenance: EvidenceProvenance
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_source_shape(self) -> "EvidenceChunk":
        if self.kind == "pdf_chunk" and (self.document_id is None or self.provenance.kind != "pdf"):
            raise ValueError("PDF evidence requires a document and PDF provenance")
        if self.kind == "pdf_chunk" and self.content_type != "text":
            raise ValueError("PDF evidence must use text content")
        if self.kind == "excel_row" and (self.document_id is None or self.provenance.kind != "excel"):
            raise ValueError("Excel evidence requires a document and Excel provenance")
        if self.kind == "excel_row" and self.content_type != "structured_row":
            raise ValueError("Excel evidence must use structured-row content")
        if self.kind == "sql_record" and (self.document_id is not None or self.provenance.kind != "sql"):
            raise ValueError("SQL evidence requires SQL provenance and no document")
        if self.kind == "sql_record" and self.content_type != "structured_record":
            raise ValueError("SQL evidence must use structured-record content")
        if self.provenance.kind == "sql" and self.provenance.source_id != self.source_id:
            raise ValueError("SQL provenance source_id must match the evidence source_id")
        return self
