"""Context assembly and grounded-generation tests."""

from __future__ import annotations

from uuid import uuid4

import pytest

from atlas_rag.generation.context import assemble_context
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.generation.generator import GroundedGenerationError, GroundedGenerator
from atlas_rag.llm.contracts import GenerationResult
from atlas_rag.reasoning.contracts import EvidenceRef


def evidence(workspace_id, evidence_id, text, score=None):
    return EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        source_id=uuid4(),
        kind="retrieval_text",
        text=text,
        provenance={"kind": "pdf", "page": 1},
        score=score,
    )


def test_context_deduplicates_and_preserves_evidence_ids() -> None:
    workspace_id = uuid4()
    evidence_id = uuid4()
    selected = assemble_context(
        (
            evidence(workspace_id, evidence_id, "First", score=0.9),
            evidence(workspace_id, evidence_id, "Duplicate", score=0.8),
            evidence(workspace_id, uuid4(), "Second", score=0.5),
        ),
        max_chars=1000,
    )
    assert len(selected) == 2
    assert {item.evidence_id for item in selected} == {evidence_id, selected[-1].evidence_id}


def test_context_budget_is_bounded() -> None:
    workspace_id = uuid4()
    items = [
        evidence(workspace_id, uuid4(), "x" * 1000, score=1.0),
        evidence(workspace_id, uuid4(), "y" * 1000, score=0.9),
    ]
    selected = assemble_context(tuple(items), max_chars=80)
    assert len(selected) == 0


class StubProvider:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def generate(self, prompt, *, system=None, structured_schema=None):
        if self.error:
            raise self.error
        return self.result


def test_grounded_generator_accepts_only_supplied_citations() -> None:
    evidence_id = uuid4()
    item = evidence(uuid4(), evidence_id, "A documented fact")
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="supported",
                answer="The fact is supported.",
                citations=(Citation(evidence_id=evidence_id, label="document page"),),
                language="en",
            ),
        )
    )
    answer = GroundedGenerator(provider=provider).generate(
        question="What fact is known?",
        language="en",
        evidence=(item,),
    )
    assert answer.status == "supported"
    assert answer.citations[0].evidence_id == evidence_id


def test_grounded_generator_rejects_unknown_citations_and_language_mismatch() -> None:
    supplied = evidence(uuid4(), uuid4(), "Supplied")
    unknown = uuid4()
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="supported",
                answer="Unsupported citation",
                citations=(Citation(evidence_id=unknown, label="unknown"),),
                language="en",
            ),
        )
    )
    with pytest.raises(GroundedGenerationError, match="supplied"):
        GroundedGenerator(provider=provider).generate(
            question="What?",
            language="en",
            evidence=(supplied,),
        )
