"""Context assembly and grounded-generation tests."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from atlas_rag.generation.context import assemble_context
from atlas_rag.generation.contracts import ArabicGroundedAnswer, Citation, GroundedAnswer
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


def test_context_item_limit_keeps_highest_scoring_evidence() -> None:
    workspace_id = uuid4()
    high = evidence(workspace_id, uuid4(), "high", score=0.9)
    low = evidence(workspace_id, uuid4(), "low", score=0.1)

    selected = assemble_context((low, high), max_items=1)

    assert selected == (high,)


def test_context_selection_prefers_one_item_per_source_before_duplicates() -> None:
    workspace_id = uuid4()
    source_a = uuid4()
    source_b = uuid4()
    source_c = uuid4()
    high_a = EvidenceRef(
        evidence_id=uuid4(), workspace_id=workspace_id, source_id=source_a,
        kind="retrieval_text", text="first source A", score=0.9,
    )
    second_a = EvidenceRef(
        evidence_id=uuid4(), workspace_id=workspace_id, source_id=source_a,
        kind="retrieval_text", text="second source A", score=0.8,
    )
    first_b = EvidenceRef(
        evidence_id=uuid4(), workspace_id=workspace_id, source_id=source_b,
        kind="retrieval_text", text="source B", score=0.7,
    )
    first_c = EvidenceRef(
        evidence_id=uuid4(), workspace_id=workspace_id, source_id=source_c,
        kind="retrieval_text", text="source C", score=0.6,
    )

    selected = assemble_context((high_a, second_a, first_b, first_c), max_items=3)

    assert selected == (high_a, first_b, first_c)


class StubProvider:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.system = None
        self.prompt = None
        self.structured_schema = None

    def generate(self, prompt, *, system=None, structured_schema=None):
        self.system = system
        self.prompt = prompt
        self.structured_schema = structured_schema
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
    assert "numeric count field" in (provider.system or "")


def test_arabic_prompt_directs_model_to_use_direct_arabic_evidence() -> None:
    evidence_id = uuid4()
    item = evidence(uuid4(), evidence_id, "يمكن طلب الإرجاع خلال ١٤ يوماً من التسليم.")
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="supported",
                answer="يمكن طلب الإرجاع خلال ١٤ يوماً.",
                citations=(Citation(evidence_id=evidence_id, label="صفحة 1"),),
                language="ar",
            ),
        )
    )

    answer = GroundedGenerator(provider=provider).generate(
        question="ما مدة الإرجاع بعد التسليم؟",
        language="ar",
        evidence=(item,),
    )

    assert answer.status == "supported"
    assert "أجب باللغة العربية الفصحى" in (provider.system or "")
    assert "إذا ذكر أي مقطع بوضوح" in (provider.system or "")
    assert "بحروف عربية" in (provider.system or "")
    assert "ما مدة الإرجاع بعد التسليم؟" in (provider.prompt or "")
    assert str(evidence_id) in (provider.prompt or "")
    assert "channel=unspecified" in (provider.prompt or "")
    assert '"page": 1' in (provider.prompt or "")
    assert "page_text_sha256" not in (provider.prompt or "")
    assert provider.structured_schema is ArabicGroundedAnswer


def test_arabic_output_schema_rejects_english_only_answer() -> None:
    with pytest.raises(ValidationError):
        ArabicGroundedAnswer(
            status="supported",
            answer="14 days",
            citations=(Citation(evidence_id=uuid4(), label="Page 1"),),
            language="ar",
        )


def test_arabic_generator_rejects_answer_with_wrong_script() -> None:
    evidence_id = uuid4()
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="supported",
                answer="14 days",
                citations=(Citation(evidence_id=evidence_id, label="Page 1"),),
                language="ar",
            ),
        )
    )
    with pytest.raises(GroundedGenerationError, match="Arabic script"):
        GroundedGenerator(provider=provider).generate(
            question="ما مدة الإرجاع؟",
            language="ar",
            evidence=(evidence(uuid4(), evidence_id, "يمكن طلب الإرجاع خلال ١٤ يوماً."),),
        )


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


def test_grounded_sql_count_overrides_model_insufficient_from_verified_result() -> None:
    workspace_id = uuid4()
    evidence_id = uuid4()
    sql_item = EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        source_id=uuid4(),
        kind="sql_record",
        text='{"count":24}',
        provenance={"kind": "sql", "table": "orders"},
    )
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="insufficient",
                answer="The evidence is insufficient.",
                citations=(),
                language="en",
            ),
        )
    )

    answer = GroundedGenerator(provider=provider).generate(
        question="How many orders are in the database?",
        language="en",
        evidence=(sql_item,),
    )

    assert answer.status == "supported"
    assert answer.answer == "There are 24 orders."
    assert answer.citations[0].evidence_id == evidence_id


def test_grounded_sql_count_replaces_model_citation_not_in_current_evidence() -> None:
    evidence_id = uuid4()
    sql_item = EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=uuid4(),
        source_id=uuid4(),
        kind="sql_record",
        text='{"count":24}',
        provenance={"kind": "sql", "table": "orders"},
    )
    provider = StubProvider(
        GenerationResult(
            model="qwen3:4b",
            text="{}",
            structured=GroundedAnswer(
                status="supported",
                answer="There are 24 orders.",
                citations=(Citation(evidence_id=uuid4(), label="old result"),),
                language="en",
            ),
        )
    )

    answer = GroundedGenerator(provider=provider).generate(
        question="How many orders are in the database?",
        language="en",
        evidence=(sql_item,),
    )

    assert answer.status == "supported"
    assert answer.citations[0].evidence_id == evidence_id
