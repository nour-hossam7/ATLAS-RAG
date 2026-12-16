"""Deterministic context assembly and grounded generation."""

from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.generation.context import assemble_context
from atlas_rag.generation.generator import GroundedGenerator

__all__ = [
    "Citation",
    "GroundedAnswer",
    "assemble_context",
    "GroundedGenerator",
]
