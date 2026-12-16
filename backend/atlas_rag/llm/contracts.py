"""Typed contracts for the local Ollama provider."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OllamaHealth:
    status: Literal["healthy", "unavailable", "missing_model"]
    ollama_version: str | None = None
    model: str | None = None
    model_available: bool = False


@dataclass(frozen=True)
class GenerationResult:
    model: str
    text: str
    structured: object | None = None
