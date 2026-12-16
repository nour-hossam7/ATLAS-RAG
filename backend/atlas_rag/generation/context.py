"""Deterministic evidence selection and context budgeting."""

from __future__ import annotations

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.reasoning.contracts import EvidenceRef


def assemble_context(
    evidence: tuple[EvidenceRef, ...] | list[EvidenceRef],
    *,
    max_chars: int | None = None,
    settings: Settings | None = None,
) -> tuple[EvidenceRef, ...]:
    config = settings or get_settings()
    budget = config.context_max_chars if max_chars is None else max_chars
    if budget < 1:
        raise ValueError("Context budget must be positive.")

    deduplicated: dict[object, EvidenceRef] = {}
    for item in evidence:
        deduplicated.setdefault(str(item.evidence_id), item)
    ranked = sorted(
        deduplicated.values(),
        key=lambda item: (
            -(item.score if item.score is not None else 0.0),
            str(item.evidence_id),
        ),
    )
    selected: list[EvidenceRef] = []
    used = 0
    for item in ranked:
        separator = 1 if selected else 0
        cost = separator + len(str(item.evidence_id)) + len(item.text) + 32
        if used + cost > budget:
            continue
        selected.append(item)
        used += cost
    return tuple(selected)
