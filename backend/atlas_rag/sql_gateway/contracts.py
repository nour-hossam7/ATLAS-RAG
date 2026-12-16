"""Typed contracts for SQL generation, validation, and execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SQLGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1, max_length=4000)
    language: str = Field(default="undetermined", max_length=32)


class GeneratedSQL(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sql: str = Field(min_length=1, max_length=12000)
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict, max_length=50)


@dataclass(frozen=True)
class SQLValidationResult:
    valid: bool
    reason: str
    validated_sql: str | None = None
    allowed_tables: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColumnMetadata:
    name: str
    type: str


@dataclass(frozen=True)
class SQLExecutionResult:
    workspace_id: UUID
    source_id: UUID
    query_run_id: UUID
    columns: tuple[ColumnMetadata, ...]
    rows: tuple[dict[str, Any], ...]
    row_count: int
    truncated: bool
    validated_sql: str
    trace: dict[str, str]
