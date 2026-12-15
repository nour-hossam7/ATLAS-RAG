"""Versioned, meaning-preserving normalization for extracted text."""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "atlas-text-v1"

_ARABIC_PRESENTATION_FORMS = range(0xFB50, 0xFEFF + 1)
_EXTRACTION_ARTIFACTS = str.maketrans({"\u200b": " ", "\ufeff": None, "\u00ad": None})


def normalize_text(text: str) -> str:
    """Normalize encoding and layout whitespace while preserving letters, digits and punctuation.

    Arabic presentation-form glyphs are expanded to their Unicode letter sequences. Arabic
    hamza, diacritics, tatweel, Arabic-Indic digits and punctuation are retained.
    """
    compatible = "".join(
        unicodedata.normalize("NFKC", character)
        if ord(character) in _ARABIC_PRESENTATION_FORMS
        else character
        for character in text
    )
    compatible = unicodedata.normalize("NFC", compatible.translate(_EXTRACTION_ARTIFACTS))
    return re.sub(r"\s+", " ", compatible).strip()


def detect_language(text: str) -> str:
    """Return a coarse script label for evidence metadata without changing the text."""
    arabic = any(
        "\u0600" <= char <= "\u06ff"
        or "\u0750" <= char <= "\u077f"
        or "\u08a0" <= char <= "\u08ff"
        or "\ufb50" <= char <= "\ufdff"
        or "\ufe70" <= char <= "\ufefc"
        for char in text
    )
    latin = any("LATIN" in unicodedata.name(char, "") for char in text)
    if arabic and latin:
        return "mixed"
    if arabic:
        return "ar"
    if latin:
        return "en"
    return "undetermined"
