"""Typed grounded-generation contracts."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: UUID
    label: str = Field(min_length=1, max_length=300)


class GroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["supported", "partially_supported", "insufficient", "conflicting"]
    answer: str = Field(min_length=1, max_length=10000)
    citations: tuple[Citation, ...] = Field(default_factory=tuple)
    language: Literal["ar", "en"] = "en"


class ArabicGroundedAnswer(GroundedAnswer):
    """Arabic response schema requiring Arabic-script answer text."""

    answer: str = Field(
        min_length=1,
        max_length=10000,
        pattern=r".*[\u0621-\u064a].*",
    )
    language: Literal["ar"] = "ar"
