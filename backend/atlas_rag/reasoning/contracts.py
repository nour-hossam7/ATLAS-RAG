"""Typed evidence and multi-hop execution contracts."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: UUID
    workspace_id: UUID
    source_id: UUID
    document_id: UUID | None = None
    kind: Literal["retrieval_text", "graph", "sql_record"]
    text: str = Field(min_length=1)
    provenance: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    channel: str | None = None


class ReasoningStepResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step_id: str
    operation: str
    status: Literal["completed", "failed", "skipped"]
    evidence: tuple[EvidenceRef, ...] = ()
    error_code: str | None = None


class ReasoningResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: UUID
    status: Literal["completed", "partial", "failed"]
    evidence: tuple[EvidenceRef, ...]
    steps: tuple[ReasoningStepResult, ...]
