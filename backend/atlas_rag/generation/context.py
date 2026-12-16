"""Deterministic evidence selection and context budgeting."""

from __future__ import annotations

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.reasoning.contracts import EvidenceRef


def assemble_context(
    evidence: tuple[EvidenceRef, ...] | list[EvidenceRef],
    *,
    max_chars: int | None = None,
    max_items: int | None = None,
    settings: Settings | None = None,
) -> tuple[EvidenceRef, ...]:
    config = settings or get_settings()
    budget = config.context_max_chars if max_chars is None else max_chars
    item_limit = config.context_max_items if max_items is None else max_items
    if budget < 1:
        raise ValueError("Context budget must be positive.")
    if item_limit < 1:
        raise ValueError("Context item limit must be positive.")

    deduplicated: dict[object, EvidenceRef] = {}
    for item in evidence:
        deduplicated.setdefault(str(item.evidence_id), item)
    score_ranked = sorted(
        deduplicated.values(),
        key=lambda item: (
            -(item.score if item.score is not None else 0.0),
            str(item.evidence_id),
        ),
    )
    seen_sources: set[object] = set()
    diverse = []
    remaining = []
    for item in score_ranked:
        if item.source_id in seen_sources:
            remaining.append(item)
        else:
            seen_sources.add(item.source_id)
            diverse.append(item)
    ranked = [*diverse, *remaining]
    selected: list[EvidenceRef] = []
    used = 0
    for item in ranked:
        if len(selected) >= item_limit:
            break
        separator = 1 if selected else 0
        cost = separator + len(str(item.evidence_id)) + len(item.text) + 32
        if used + cost > budget:
            continue
        selected.append(item)
        used += cost
    return tuple(selected)
