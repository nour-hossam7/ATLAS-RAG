"""Focused query-understanding and planning tests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from atlas_rag.core.config import Settings
from atlas_rag.llm.contracts import GenerationResult
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaUnavailableError,
)
from atlas_rag.planning.contracts import ExecutionPlan, FilterConstraint, PlanStep
from atlas_rag.planning.planner import (
    PlanningModelUnavailableError,
    PlanningOutputError,
    PlanningUnavailableError,
    QueryPlanner,
)


class StubProvider:
    def __init__(self, plan: ExecutionPlan | None = None, error: Exception | None = None):
        self.plan = plan
        self.error = error
        self.schema = None
        self.prompt = None
        self.system = None

    def generate(self, prompt, *, system=None, structured_schema=None):
        self.prompt = prompt
        self.system = system
        self.schema = structured_schema
        if self.error:
            raise self.error
        assert isinstance(self.plan, ExecutionPlan)
        return GenerationResult(model="qwen3:4b", text="{}", structured=self.plan)


def step(operation: str, step_id: str = "step1", **overrides) -> PlanStep:
    values = {
        "step_id": step_id,
        "operation": operation,
        "query": "Find matching policy evidence",
        "result_limit": 10,
        "rationale": "Use the approved retrieval branch",
    }
    if operation == "multi_hop":
        values["hop_depth"] = 2
    values.update(overrides)
    return PlanStep.model_validate(values)


def ready_plan(intent: str, operation: str, language: str = "en", **overrides) -> ExecutionPlan:
    values = {
        "status": "ready",
        "original_query": "What is the return policy?",
        "detected_language": language,
        "intent": intent,
        "entities": ("return_policy",),
        "relevant_terms": ("return", "policy"),
        "output_type": "answer",
        "explanation": "The query maps to an approved retrieval branch",
        "steps": (step(operation),),
    }
    values.update(overrides)
    return ExecutionPlan.model_validate(values)


@pytest.mark.parametrize(
    ("intent", "operation", "language"),
    [
        ("semantic_retrieval", "dense_retrieval", "en"),
        ("semantic_retrieval", "dense_retrieval", "ar"),
        ("exact_keyword", "bm25_retrieval", "en"),
        ("hybrid_retrieval", "hybrid_retrieval", "ar"),
        ("relationship_multi_hop", "knowledge_graph", "en"),
        ("relationship_multi_hop", "multi_hop", "ar"),
        ("structured_analytical", "text_to_sql", "en"),
        ("general_document", "bm25_retrieval", "mixed"),
    ],
)
def test_supported_intents_and_language_routes(intent: str, operation: str, language: str) -> None:
    plan = ready_plan(
        intent,
        operation,
        language,
        entities=("supplier",) if intent == "relationship_multi_hop" else ("policy",),
    )
    provider = StubProvider(plan)
    query = "ما السؤال؟" if language == "ar" else "test query"
    result = QueryPlanner(provider=provider, settings=Settings()).plan(query)
    if language == "ar" and operation in {"dense_retrieval", "bm25_retrieval", "hybrid_retrieval"}:
        assert result.steps[0].query == query
    else:
        assert result == plan
    assert provider.schema is ExecutionPlan


def test_arabic_and_english_plan_examples() -> None:
    arabic = ready_plan(
        "hybrid_retrieval",
        "hybrid_retrieval",
        "ar",
        original_query="\u0645\u0627 \u0633\u064a\u0627\u0633\u0629 \u0627\u0644\u0625\u0631\u062c\u0627\u0639\u061f",
        entities=("policy",),
    )
    english = ready_plan(
        "exact_keyword",
        "bm25_retrieval",
        "en",
        original_query="Find supplier SUP-0001",
        entities=("supplier_sup_0001",),
    )
    assert QueryPlanner(provider=StubProvider(arabic)).plan(arabic.original_query).detected_language == "ar"
    assert QueryPlanner(provider=StubProvider(english)).plan(english.original_query).detected_language == "en"


def test_arabic_retrieval_preserves_original_query_text() -> None:
    question = "ما مدة الإرجاع بعد التسليم؟"
    plan = ready_plan(
        "hybrid_retrieval",
        "hybrid_retrieval",
        "en",
        original_query=question,
        steps=(step("hybrid_retrieval", query="Returns policy window"),),
    )

    result = QueryPlanner(provider=StubProvider(plan), settings=Settings()).plan(question)

    assert result.detected_language == "ar"
    assert result.steps[0].query == question
    assert result.steps[0].result_limit == 6


def test_arabic_factual_question_is_retrieved_after_unsupported_planner_result() -> None:
    question = "ما المدة المتاحة لطلب إرجاع المنتج بعد التسليم؟"
    unsupported = ExecutionPlan(
        status="unsupported",
        original_query=question,
        detected_language="ar",
        intent="unsupported",
        explanation="The planner could not identify the Arabic request.",
        steps=(),
    )

    result = QueryPlanner(provider=StubProvider(unsupported), settings=Settings()).plan(question)

    assert result.status == "ready"
    assert result.intent == "general_document"
    assert result.detected_language == "ar"
    assert result.steps[0].operation == "hybrid_retrieval"
    assert result.steps[0].query == question


def test_english_factual_question_is_retrieved_after_unsupported_planner_result() -> None:
    question = "What order value qualifies for free standard delivery?"
    unsupported = ExecutionPlan(
        status="unsupported",
        original_query=question,
        detected_language="en",
        intent="unsupported",
        explanation="The planner could not identify the factual request.",
        steps=(),
    )

    result = QueryPlanner(provider=StubProvider(unsupported), settings=Settings()).plan(question)

    assert result.status == "ready"
    assert result.intent == "general_document"
    assert result.detected_language == "en"
    assert result.steps[0].operation == "hybrid_retrieval"
    assert result.steps[0].query == question


def test_relationship_and_document_question_can_execute_dependency_plan() -> None:
    graph = step(
        "knowledge_graph",
        step_id="supplier_path",
        query="Trace the supplier path for PROD-0001",
        hop_depth=2,
    )
    policy = step(
        "hybrid_retrieval",
        step_id="returns_policy",
        query="Find the return window in the returns policy",
    )
    plan = ready_plan(
        "relationship_multi_hop",
        "knowledge_graph",
        entities=("product_prod_0001",),
        steps=(graph, policy),
    )
    provider = StubProvider(plan)

    result = QueryPlanner(provider=provider, settings=Settings()).plan(
        "Which other product shares a supplier with PROD-0001, and what is its return window?"
    )

    assert result.steps[0] == graph
    assert result.steps[1].step_id == policy.step_id
    assert result.steps[1].dependencies == ("supplier_path",)
    assert result.steps[1].result_limit == 1
    assert "both a graph relationship and a document fact" in (provider.system or "")


def test_graph_traversal_cannot_exceed_configured_depth() -> None:
    graph = step("knowledge_graph", hop_depth=4)
    plan = ready_plan(
        "relationship_multi_hop",
        "knowledge_graph",
        steps=(graph,),
    )

    with pytest.raises(PlanningOutputError, match="graph traversal depth"):
        QueryPlanner(
            provider=StubProvider(plan),
            settings=Settings(graph_max_depth=3, planning_max_hops=5),
        ).plan("trace relationship")


def test_shared_supplier_question_requires_two_graph_hops() -> None:
    graph = step("knowledge_graph", step_id="supplier_path", hop_depth=1)
    policy = step(
        "hybrid_retrieval",
        step_id="returns_policy",
        dependencies=("supplier_path",),
    )
    plan = ready_plan(
        "relationship_multi_hop",
        "knowledge_graph",
        steps=(graph, policy),
    )

    result = QueryPlanner(provider=StubProvider(plan), settings=Settings()).plan(
        "Which other product shares a supplier with PROD-0001, and what return window applies?"
    )

    assert result.steps[0].hop_depth == 2
    assert result.steps[1].result_limit == 1


def test_eval_0009_conflict_question_expands_retrieval_window() -> None:
    plan = ready_plan(
        "general_document",
        "hybrid_retrieval",
        steps=(step("hybrid_retrieval", result_limit=1),),
    )
    result = QueryPlanner(provider=StubProvider(plan), settings=Settings()).plan(
        "What is the free standard delivery threshold? The available policy records disagree."
    )

    assert result.steps[0].result_limit >= 2


def test_multistep_dependencies_are_ordered_and_bounded() -> None:
    first = step("knowledge_graph", "step1")
    second = step(
        "knowledge_graph",
        "step2",
        dependencies=("step1",),
        rationale="Retrieve supporting evidence",
    )
    plan = ExecutionPlan.model_validate(
        {
            "status": "ready",
            "original_query": "Compare supplier relationships",
            "detected_language": "en",
            "intent": "relationship_multi_hop",
            "explanation": "A graph step is followed by evidence retrieval",
            "steps": (first, second),
        }
    )
    assert plan.steps[1].dependencies == ("step1",)


def test_multihop_depth_is_bounded() -> None:
    plan = ExecutionPlan.model_validate(
        {
            "status": "ready",
            "original_query": "Trace the supplier relationship",
            "detected_language": "en",
            "intent": "relationship_multi_hop",
            "explanation": "A bounded multi-hop graph plan",
            "steps": (step("multi_hop", hop_depth=3),),
        }
    )
    assert plan.steps[0].hop_depth == 3


def test_ambiguous_clarification_and_unsupported() -> None:
    clarification = ExecutionPlan.model_validate(
        {
            "status": "clarification",
            "original_query": "the policy",
            "detected_language": "undetermined",
            "intent": "clarification",
            "clarification_required": True,
            "clarification_question": "Which policy or supplier do you mean?",
            "explanation": "The query does not identify an object",
        }
    )
    unsupported = ExecutionPlan.model_validate(
        {
            "status": "unsupported",
            "original_query": "run a shell command",
            "detected_language": "en",
            "intent": "unsupported",
            "explanation": "Tool and shell execution are outside the supported planner operations",
        }
    )
    assert clarification.steps == ()
    assert unsupported.steps == ()


def test_generic_document_question_falls_back_to_corpus_retrieval() -> None:
    unsupported = ExecutionPlan.model_validate(
        {
            "status": "unsupported",
            "original_query": "How long is the returns window?",
            "detected_language": "en",
            "intent": "general_document",
            "explanation": "The planner cannot inspect indexed documents.",
        }
    )

    plan = QueryPlanner(provider=StubProvider(unsupported), settings=Settings()).plan(
        unsupported.original_query
    )

    assert plan.status == "ready"
    assert plan.steps[0].operation == "hybrid_retrieval"
    assert plan.steps[0].query == unsupported.original_query
    assert plan.steps[0].result_limit == 3


def test_arabic_document_fallback_keeps_more_candidates_for_cross_script_hits() -> None:
    query = "ما مدة إرجاع المنتجات؟"
    unsupported = ExecutionPlan.model_validate(
        {
            "status": "unsupported",
            "original_query": query,
            "detected_language": "ar",
            "intent": "general_document",
            "explanation": "The planner cannot inspect indexed documents.",
        }
    )

    plan = QueryPlanner(provider=StubProvider(unsupported), settings=Settings()).plan(query)

    assert plan.steps[0].result_limit == 6


def test_explicit_business_count_routes_to_read_only_sql() -> None:
    plan = QueryPlanner(
        provider=StubProvider(
            ExecutionPlan.model_validate(
                {
                    "status": "unsupported",
                    "original_query": "How many orders are in the connected business data?",
                    "detected_language": "en",
                    "intent": "unsupported",
                    "explanation": "The planner misclassified a count question.",
                }
            )
        ),
        settings=Settings(),
    ).plan("How many orders are in the connected business data?")

    assert plan.intent == "structured_analytical"
    assert plan.steps[0].operation == "text_to_sql"
    assert plan.steps[0].query == "How many orders are in the connected business data?"


def test_aggregate_question_uses_safe_route_when_model_output_is_invalid() -> None:
    planner = QueryPlanner(
        provider=StubProvider(error=OllamaGenerationError("unsafe explanation")),
        settings=Settings(),
    )

    plan = planner.plan("How many orders are in the database?")

    assert plan.status == "ready"
    assert plan.steps[0].operation == "text_to_sql"


def test_explicit_supplier_product_lookup_uses_allowlisted_sql_route() -> None:
    query = "Which products does supplier SUP-0001 supply?"
    planner = QueryPlanner(
        provider=StubProvider(error=OllamaGenerationError("unsafe planner output")),
        settings=Settings(),
    )

    plan = planner.plan(query)

    assert plan.status == "ready"
    assert plan.intent == "structured_analytical"
    assert plan.steps[0].operation == "text_to_sql"
    assert plan.steps[0].query == query


def test_invalid_json_and_malformed_provider_output() -> None:
    provider = StubProvider(error=OllamaUnavailableError("bad json"))
    with pytest.raises(PlanningUnavailableError):
        QueryPlanner(provider=provider).plan("test")


def test_unknown_intent_and_operation_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(
            {
                "status": "ready",
                "original_query": "test",
                "detected_language": "en",
                "intent": "unknown",
                "explanation": "unknown",
                "steps": ({"step_id": "step1", "operation": "shell", "query": "test", "rationale": "test"},),
            }
        )


def test_unsafe_identifier_filter_operator_and_limits() -> None:
    with pytest.raises(ValidationError):
        FilterConstraint.model_validate(
            {"field": "public.users", "operator": "eq", "value": "alice"}
        )
    with pytest.raises(ValidationError):
        FilterConstraint.model_validate(
            {"field": "name", "operation": "eq", "value": "alice"}
        )
    with pytest.raises(ValidationError):
        step("dense_retrieval", result_limit=101)


def test_excessive_limits_and_dependency_cycles() -> None:
    with pytest.raises(ValidationError):
        step("dense_retrieval", result_limit=101)

    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(
            {
                "status": "ready",
                "original_query": "cycle",
                "detected_language": "en",
                "intent": "hybrid_retrieval",
                "explanation": "ordered graph",
                "steps": (
                    step("hybrid_retrieval", "step1", dependencies=("step2",)),
                    step("hybrid_retrieval", "step2", dependencies=("step1",)),
                ),
            }
        )


def test_sql_and_code_text_are_rejected() -> None:
    with pytest.raises(ValidationError):
        step(
            "text_to_sql",
            query="SELECT * FROM public.orders",
            rationale="query the database",
        )

    with pytest.raises(ValidationError):
        ready_plan(
            "structured_analytical",
            "text_to_sql",
            relevant_terms=("SELECT name FROM public.orders",),
        )


def test_planning_service_failures_are_distinct() -> None:
    unavailable = QueryPlanner(provider=StubProvider(error=OllamaUnavailableError("down")))
    with pytest.raises(PlanningUnavailableError):
        unavailable.plan("test")

    missing = QueryPlanner(provider=StubProvider(error=OllamaMissingModelError("missing")))
    with pytest.raises(PlanningModelUnavailableError):
        missing.plan("test")

    malformed = QueryPlanner(provider=StubProvider(error=OllamaGenerationError("invalid")))
    with pytest.raises(PlanningOutputError):
        malformed.plan("test")


def test_schema_constrained_generation_is_requested() -> None:
    plan = ready_plan("semantic_retrieval", "dense_retrieval")
    provider = StubProvider(plan)
    QueryPlanner(provider=provider).plan("Find policy")
    assert provider.schema is ExecutionPlan
    assert "read-only SQL" in (provider.system or "")


def test_order_lookup_routes_to_text_to_sql() -> None:
    query = "Who placed ORD-0001, and what is its total amount?"
    misclassified = ExecutionPlan(
        status="unsupported",
        original_query=query,
        detected_language="en",
        intent="unsupported",
        explanation="Misclassified order question.",
        steps=(),
    )
    plan = QueryPlanner(provider=StubProvider(misclassified), settings=Settings()).plan(query)
    assert plan.status == "ready"
    assert plan.intent == "structured_analytical"
    assert len(plan.steps) == 1
    assert plan.steps[0].operation == "text_to_sql"
    assert plan.steps[0].query == query


def test_mixed_return_record_and_policy_routes_to_sql_and_hybrid() -> None:
    query = (
        "Return RET-0001 was requested 3 days after delivery. "
        "Is that within the policy window, and how long after approval may a refund take?"
    )
    planner = QueryPlanner(
        provider=StubProvider(error=OllamaGenerationError("fallback")),
        settings=Settings(),
    )
    plan = planner.plan(query)
    assert plan.status == "ready"
    assert plan.intent == "relationship_multi_hop"
    operations = [s.operation for s in plan.steps]
    assert operations == ["text_to_sql", "hybrid_retrieval"]
    assert plan.steps[1].result_limit >= 4
