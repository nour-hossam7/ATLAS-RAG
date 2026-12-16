"""Multi-hop reasoning execution tests."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from atlas_rag.core.config import Settings
from atlas_rag.planning.contracts import ExecutionPlan, PlanStep
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.reasoning.executor import MultiHopExecutor, MultiHopError
from atlas_rag.reasoning import adapters as adapters_module
from atlas_rag.reasoning.adapters import ReasoningAdapters


def evidence(workspace_id, evidence_id, text="Evidence"):
    return EvidenceRef(
        evidence_id=evidence_id,
        workspace_id=workspace_id,
        source_id=uuid4(),
        kind="retrieval_text",
        text=text,
        provenance={"kind": "pdf", "page": 1},
    )


def plan_with_steps(
    steps: tuple[PlanStep, ...],
    intent: str = "relationship_multi_hop",
) -> ExecutionPlan:
    return ExecutionPlan(
        status="ready",
        original_query="Find supplier and product evidence",
        detected_language="en",
        intent=intent,
        explanation="A bounded test plan",
        steps=steps,
    )


def test_simple_and_dependent_steps_execute_in_dependency_order() -> None:
    workspace_id = uuid4()
    first_id = uuid4()
    second_id = uuid4()
    steps = (
        PlanStep(
            step_id="step1",
            operation="knowledge_graph",
            query="Find supplier relationships",
            result_limit=10,
            rationale="Start graph traversal",
            hop_depth=1,
        ),
        PlanStep(
            step_id="step2",
            operation="multi_hop",
            query="Find supporting product evidence",
            dependencies=("step1",),
            result_limit=10,
            rationale="Retrieve supporting evidence",
            hop_depth=2,
        ),
    )
    calls: list[str] = []
    dependency_ids: list[object] = []

    def graph(**kwargs):
        calls.append("step1")
        return (evidence(workspace_id, first_id, "Graph evidence"),)

    def hybrid(**kwargs):
        calls.append("step2")
        dependency_ids.extend(item.evidence_id for item in kwargs.get("dependency_evidence", ()))
        return (evidence(workspace_id, second_id, "Hybrid evidence"),)

    executor = MultiHopExecutor(
        executors={"knowledge_graph": graph, "multi_hop": hybrid},
        settings=Settings(multihop_max_steps=6),
    )
    result = executor.execute(workspace_id, plan_with_steps(steps))
    assert calls == ["step1", "step2"]
    assert result.status == "completed"
    assert len(result.evidence) == 2
    assert dependency_ids == [first_id]


def test_partial_failure_is_explicit_and_cross_workspace_evidence_is_dropped() -> None:
    workspace_id = uuid4()
    plan = plan_with_steps(
        (
            PlanStep(
                step_id="step1",
                operation="dense_retrieval",
                query="Find evidence",
                result_limit=10,
                rationale="Retrieve evidence",
            ),
        ),
        intent="semantic_retrieval",
    )

    def fail_dense(**kwargs):
        raise RuntimeError("dense unavailable")

    executor = MultiHopExecutor(executors={"dense_retrieval": fail_dense})
    result = executor.execute(workspace_id, plan)
    assert result.status == "failed"
    assert result.steps[0].status == "failed"
    assert result.steps[0].error_code == "RuntimeError"

    def cross_workspace(**kwargs):
        return (evidence(uuid4(), uuid4(), "Wrong workspace"),)

    executor = MultiHopExecutor(executors={"dense_retrieval": cross_workspace})
    result = executor.execute(workspace_id, plan)
    assert result.status == "failed"
    assert result.evidence == ()


def test_step_limit_and_dependency_cycle_are_rejected() -> None:
    workspace_id = uuid4()
    steps = tuple(
        PlanStep(
            step_id=f"step{i}",
            operation="dense_retrieval",
            query="Find evidence",
            result_limit=10,
            rationale="Test",
        )
        for i in range(3)
    )
    plan = plan_with_steps(steps, intent="semantic_retrieval")
    executor = MultiHopExecutor(
        executors={"dense_retrieval": lambda **kwargs: ()},
        settings=Settings(multihop_max_steps=2),
    )
    with pytest.raises(MultiHopError, match="step limit"):
        executor.execute(workspace_id, plan)


def test_hybrid_adapter_carries_bounded_identifiers_from_dependency_evidence(monkeypatch) -> None:
    workspace_id = uuid4()
    dependency = evidence(
        workspace_id,
        uuid4(),
        '{"product_id":"PROD-0008","supplier_id":"SUP-0001"}',
    )
    captured = {}

    def fake_search(session, workspace_id_arg, query, *, top_k, allow_partial):
        captured.update(query=query, top_k=top_k, allow_partial=allow_partial)
        return SimpleNamespace(hits=())

    monkeypatch.setattr(adapters_module, "search_hybrid", fake_search)
    adapter = ReasoningAdapters(
        session=None,
        workspace_id=workspace_id,
        source_id=None,
        graph_service=None,
        sql_gateway=None,
    )

    assert adapter.hybrid(
        query="return window policy",
        result_limit=5,
        dependency_evidence=(dependency,),
    ) == ()
    assert "PROD-0008" in captured["query"]
    assert "SUP-0001" in captured["query"]
    assert captured["allow_partial"] is False
