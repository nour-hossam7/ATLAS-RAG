"""Deterministic chunking for page text and structured workbook rows."""

from __future__ import annotations

import re
from dataclasses import dataclass

from atlas_rag.normalization.text import normalize_text

DEFAULT_CHUNK_SIZE = 1_200
DEFAULT_CHUNK_OVERLAP = 120
CHUNKING_VERSION = "atlas-char-chunk-v1"

_PARAGRAPH = re.compile(r"\n[ \t\r]*\n")
_SENTENCE = re.compile(r"[.!?؟。]+[\"'’”»)]*\s+")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class TextSegment:
    original: str
    start_char: int
    end_char: int
    normalized: str


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[TextSegment, ...]:
    """Split text at paragraph/sentence/word boundaries while retaining exact source spans."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    if not text or not normalize_text(text):
        return ()

    segments: list[TextSegment] = []
    start = 0
    while start < len(text):
        limit = min(start + chunk_size, len(text))
        end = limit
        if limit < len(text):
            floor = start + max(1, chunk_size // 2)
            boundaries: list[int] = []
            for pattern in (_PARAGRAPH, _SENTENCE, _WHITESPACE):
                boundaries = [match.end() for match in pattern.finditer(text, floor, limit)]
                if boundaries:
                    end = boundaries[-1]
                    break
        if end <= start:
            end = min(start + chunk_size, len(text))
        original = text[start:end]
        normalized = normalize_text(original)
        if normalized:
            segments.append(TextSegment(original, start, end, normalized))
        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)
        # Start overlap at a word boundary when possible; the omitted separator is already
        # represented in the preceding segment.
        boundary = _WHITESPACE.search(text, next_start, end)
        if boundary is not None:
            next_start = boundary.end()
        if next_start <= start:
            next_start = end
        start = next_start

    return tuple(segments)
