"""Single bounded query-run pipeline shared by HTTP submission and workers."""

from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from atlas_rag.citations.validator import (
    CitationValidationError,
    validate_citations_detailed,
)
from atlas_rag.core.config import get_settings
from atlas_rag.db.models import (
    Citation as CitationRecord,
    Conversation,
    EvidenceItem,
    Message,
    QueryRun,
    QueryStep,
    Source,
    Workspace,
)
from atlas_rag.generation.context import assemble_context
from atlas_rag.generation.contracts import GroundedAnswer
from atlas_rag.generation.generator import GroundedGenerationError, GroundedGenerator
from atlas_rag.graph.service import KnowledgeGraphService
from atlas_rag.llm.provider import OllamaProvider
from atlas_rag.orchestration.events import query_event_hub
from atlas_rag.planning.contracts import ExecutionPlan, PlanStep
from atlas_rag.planning.planner import PlanningError, QueryPlanner
from atlas_rag.reasoning.adapters import ReasoningAdapters
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.reasoning.executor import MultiHopExecutor
from atlas_rag.sql_gateway.gateway import SafeSQLGateway


def question_language(question: str) -> str:
    return "ar" if any("\u0600" <= char <= "\u06ff" for char in question) else "en"


def _localized_insufficient(language: str) -> str:
    return "لا تتوفر أدلة كافية للإجابة عن هذا السؤال." if language == "ar" else "There is not enough evidence to answer this question."


def _localized_sql_no_match(language: str) -> str:
    return (
        "لم يتم العثور على سجل مطابق في قاعدة بيانات SQL المتصلة لهذا الاستعلام."
        if language == "ar"
        else "No matching record was found in the connected SQL database for this query."
    )


def _localized_sql_unavailable(language: str) -> str:
    return (
        "مصدر SQL غير متاح أو غير مهيأ في مساحة العمل هذه."
        if language == "ar"
        else "The external SQL source is unavailable or not configured in this workspace."
    )


def _safe_clarification(plan: ExecutionPlan, language: str) -> str:
    return plan.clarification_question or _localized_insufficient(language)


def _emit(run_id: UUID, event: str, payload: dict[str, Any]) -> None:
    query_event_hub.publish(run_id, event, payload)


def _record_step(
    session: Session,
    run: QueryRun,
    *,
    stage: str,
    status: str,
    summary: str = "",
    error_code: str | None = None,
    metadata: dict[str, Any] | None = None,
    duration_ms: int | None = None,
) -> QueryStep:
    sequence = session.scalar(
        select(func.coalesce(func.max(QueryStep.sequence), 0)).where(QueryStep.query_run_id == run.id)
    ) or 0
    step = QueryStep(
        query_run_id=run.id,
        sequence=sequence + 1,
        stage=stage,
        status=status,
        duration_ms=duration_ms,
        safe_summary=summary[:1000] or None,
        error_code=error_code,
        metadata_json=metadata or {},
    )
    session.add(step)
    session.commit()
    return step


def _begin_phase(run_id: UUID, stage: str, payload: dict[str, Any] | None = None) -> float:
    _emit(run_id, f"{stage}.started", payload or {})
    return perf_counter()


def _complete_phase(
    session: Session,
    run: QueryRun,
    stage: str,
    started: float,
    *,
    summary: str = "",
    metadata: dict[str, Any] | None = None,
) -> None:
    duration = int((perf_counter() - started) * 1000)
    _record_step(
        session,
        run,
        stage=stage,
        status="completed",
        summary=summary,
        metadata=metadata,
        duration_ms=duration,
    )
    _emit(run.id, f"{stage}.completed", {"duration_ms": duration, **(metadata or {})})


def _plan_executor(
    session: Session,
    run: QueryRun,
    plan: ExecutionPlan,
    *,
    emit_events: bool = True,
):
    sql_source = session.scalar(
        select(Source)
        .where(
            Source.workspace_id == run.workspace_id,
            Source.source_type == "postgresql",
            Source.status.in_(("configured", "ready")),
        )
        .order_by(Source.created_at.desc())
        .limit(1)
    )
    # A missing SQL source is reported by the validated SQL adapter at the requested step.
    adapters = ReasoningAdapters(
        session=session,
        workspace_id=run.workspace_id,
        source_id=sql_source.id if sql_source else None,
        graph_service=KnowledgeGraphService(),
        sql_gateway=SafeSQLGateway(),
        query_run_id=run.id,
    )
    executors = {
        "dense_retrieval": adapters.dense,
        "bm25_retrieval": adapters.bm25,
        "hybrid_retrieval": adapters.hybrid,
        "knowledge_graph": adapters.graph,
        "text_to_sql": adapters.text_to_sql,
        "multi_hop": adapters.hybrid,
    }
    step_rows: dict[str, QueryStep] = {}

    def on_step(step: PlanStep, status: str, metadata: dict[str, Any]) -> None:
        if not emit_events:
            return
        operation = step.operation
        step_metadata = {
            "step_id": step.step_id,
            "operation": operation,
            "dependencies": list(step.dependencies),
            "hop_depth": step.hop_depth,
            "result_limit": step.result_limit,
        }
        if operation != "text_to_sql":
            step_metadata["query"] = step.query
        event_payload = {**step_metadata, **metadata}
        stage = "graph" if operation == "knowledge_graph" else "sql" if operation == "text_to_sql" else "retrieval"
        if status == "started":
            _emit(run.id, f"{stage}.started", event_payload)
            step_rows[step.step_id] = _record_step(
                session,
                run,
                stage=operation,
                status="running",
                summary=f"{operation} started",
                metadata=step_metadata,
            )
        else:
            row = step_rows.get(step.step_id)
            extra_metadata = dict(metadata)
            if operation == "text_to_sql":
                if status == "completed" and adapters.last_sql_trace:
                    extra_metadata.update(adapters.last_sql_trace)
                elif status != "completed":
                    err_code = str(metadata.get("error_code", ""))
                    if "Unsafe" in err_code:
                        extra_metadata["sql_outcome"] = "blocked_unsafe"
                    elif "Configuration" in err_code or adapters.source_id is None:
                        extra_metadata["sql_outcome"] = "source_unavailable"
                    else:
                        extra_metadata["sql_outcome"] = "execution_failed"
            event_payload = {**step_metadata, **extra_metadata}
            if row is not None:
                row.status = "completed" if status == "completed" else "failed"
                if operation == "text_to_sql" and status == "completed":
                    row_count = extra_metadata.get("row_count", metadata.get("evidence_count", 0))
                    row.safe_summary = (
                        f"text_to_sql returned {row_count} row(s)"
                        if row_count
                        else "text_to_sql returned 0 matching rows"
                    )
                else:
                    row.safe_summary = (
                        f"{operation} returned {metadata.get('evidence_count', 0)} evidence items"
                        if status == "completed" else f"{operation} failed"
                    )
                row.error_code = metadata.get("error_code")
                row.metadata_json = {**step_metadata, **extra_metadata}
                session.commit()
            _emit(run.id, f"{stage}.{status}", event_payload)

    return MultiHopExecutor(
        executors=executors,
        settings=get_settings(),
        on_step=on_step if emit_events else None,
    )


def execute_query_run(session: Session, run_id: UUID) -> None:
    """Execute and persist one already committed queued run."""
    run = session.get(QueryRun, run_id)
    if run is None or run.status not in {"queued", "running"}:
        return
    try:
        run.status = "running"
        session.commit()
        _emit(run.id, "run.started", {"workspace_id": str(run.workspace_id)})
        language = question_language(run.question)

        started = _begin_phase(run.id, "planning")
        plan = QueryPlanner().plan(run.question)
        _complete_phase(
            session,
            run,
            "planning",
            started,
            summary=f"Plan status: {plan.status}",
            metadata={
                "plan_status": plan.status,
                "intent": plan.intent,
                "operations": [step.operation for step in plan.steps],
            },
        )

        assistant_message = Message(
            conversation_id=run.conversation_id,
            query_run_id=run.id,
            role="assistant",
            content="Pending",
        )
        session.add(assistant_message)
        session.flush()

        selected: tuple[EvidenceRef, ...] = ()
        failures: list[str] = []
        answer_status: str
        answer_text: str
        citations = ()
        citation_result = None

        if plan.status == "clarification":
            answer_status = "clarification"
            answer_text = _safe_clarification(plan, language)
        elif plan.status == "unsupported":
            answer_status = "insufficient"
            answer_text = _localized_insufficient(language)
        else:
            retrieval_started = _begin_phase(run.id, "retrieval", {"step_count": len(plan.steps)})
            reasoning = _plan_executor(session, run, plan).execute(
                run.workspace_id,
                plan,
            )
            # If a single-step structured SQL lookup returned zero evidence (e.g., record
            # exists only in uploaded Excel/PDF sources rather than external PostgreSQL),
            # fall back to bounded hybrid retrieval over the workspace's indexed corpus.
            if (
                not reasoning.evidence
                and len(plan.steps) == 1
                and plan.steps[0].operation == "text_to_sql"
            ):
                fallback_plan = ExecutionPlan(
                    status="ready",
                    original_query=run.question,
                    detected_language=plan.detected_language,
                    intent="general_document",
                    explanation="Fallback hybrid retrieval over indexed Excel and PDF workspace evidence.",
                    steps=(
                        PlanStep(
                            step_id="fallback_corpus_search",
                            operation="hybrid_retrieval",
                            query=run.question,
                            result_limit=min(6, get_settings().retrieval_top_k),
                            rationale="Search uploaded Excel/PDF sources after SQL returned no matching rows.",
                        ),
                    ),
                )
                fallback_reasoning = _plan_executor(session, run, fallback_plan).execute(
                    run.workspace_id,
                    fallback_plan,
                )
                if fallback_reasoning.evidence:
                    reasoning = fallback_reasoning
                    failures.clear()
            failures.extend(
                result.error_code or "step_failed"
                for result in reasoning.steps
                if result.status != "completed"
            )
            _complete_phase(
                session,
                run,
                "retrieval",
                retrieval_started,
                summary=f"Collected {len(reasoning.evidence)} evidence items",
                metadata={
                    "status": reasoning.status,
                    "evidence_count": len(reasoning.evidence),
                    "failed_steps": len(failures),
                },
            )
            context_started = _begin_phase(run.id, "context_assembly")
            selected = assemble_context(reasoning.evidence)
            _complete_phase(
                session,
                run,
                "context_assembly",
                context_started,
                summary=f"Selected {len(selected)} evidence items",
                metadata={
                    "evidence_ids": [str(item.evidence_id) for item in selected],
                    "hits": [
                        {
                            "evidence_id": str(item.evidence_id),
                            "score": item.score,
                            "channel": item.channel,
                        }
                        for item in selected
                    ],
                },
            )

            if not selected:
                sql_steps = [
                    row for row in session.scalars(
                        select(QueryStep).where(
                            QueryStep.query_run_id == run.id,
                            QueryStep.stage == "text_to_sql",
                        )
                    ).all()
                ]
                sql_outcomes = {
                    step.metadata_json.get("sql_outcome")
                    for step in sql_steps
                    if isinstance(step.metadata_json, dict)
                }
                if "source_unavailable" in sql_outcomes:
                    empty_text = _localized_sql_unavailable(language)
                elif "executed_zero_rows" in sql_outcomes and not failures:
                    empty_text = _localized_sql_no_match(language)
                else:
                    empty_text = _localized_insufficient(language)
                answer = GroundedAnswer(
                    status="insufficient",
                    answer=empty_text,
                    citations=(),
                    language=language,
                )
            else:
                generation_started = _begin_phase(run.id, "generation")
                try:
                    answer = GroundedGenerator().generate(
                        question=run.question,
                        language=language,
                        evidence=selected,
                    )
                except GroundedGenerationError as error:
                    failures.append(type(error).__name__)
                    answer = GroundedAnswer(
                        status="insufficient",
                        answer=_localized_insufficient(language),
                        citations=(),
                        language=language,
                    )
                _complete_phase(
                    session,
                    run,
                    "generation",
                    generation_started,
                    summary=f"Answer status: {answer.status}",
                    metadata={"answer_status": answer.status},
                )

            validation_started = _begin_phase(run.id, "validation")
            try:
                citation_result = validate_citations_detailed(
                    session,
                    workspace_id=run.workspace_id,
                    supplied_evidence=selected,
                    answer=answer,
                    query_run_id=run.id,
                    answer_message_id=assistant_message.id,
                )
                citations = tuple(item.response() for item in citation_result.citations)
                for item in citation_result.citations:
                    session.add(
                        CitationRecord(
                            message_id=assistant_message.id,
                            evidence_id=item.evidence_id,
                            label=item.label,
                            location=item.location,
                        )
                    )
                _complete_phase(
                    session,
                    run,
                    "validation",
                    validation_started,
                    summary="Citations matched supplied canonical evidence",
                    metadata={"status": "valid", "citation_count": len(citations)},
                )
            except CitationValidationError as error:
                failures.append(error.code)
                answer = GroundedAnswer(
                    status="insufficient",
                    answer=_localized_insufficient(language),
                    citations=(),
                    language=language,
                )
                citation_result = None
                _record_step(
                    session,
                    run,
                    stage="validation",
                    status="failed",
                    summary="Citation validation rejected model output",
                    error_code=error.code,
                    metadata={"status": "invalid", "evidence_id": str(error.evidence_id) if error.evidence_id else None},
                    duration_ms=int((perf_counter() - validation_started) * 1000),
                )
                _emit(run.id, "validation.failed", {"error_code": error.code})
                # The fallback has no citations; validate its run association before returning it.
                validate_citations_detailed(
                    session,
                    workspace_id=run.workspace_id,
                    supplied_evidence=selected,
                    answer=answer,
                    query_run_id=run.id,
                    answer_message_id=assistant_message.id,
                )
            answer_status = answer.status
            answer_text = answer.answer

        assistant_message.content = answer_text
        run.answer_status = answer_status
        run.answer = answer_text
        run.status = "partial" if failures else "completed"
        run.finished_at = datetime.now(UTC)
        session.commit()
        _emit(
            run.id,
            "run.completed",
            {
                "status": run.status,
                "answer_status": run.answer_status,
                "citation_count": len(citations),
                "failure_count": len(failures),
            },
        )
    except Exception as error:
        session.rollback()
        run = session.get(QueryRun, run_id)
        if run is not None:
            run.status = "failed"
            run.answer_status = "error"
            run.answer = _localized_insufficient(question_language(run.question))
            run.finished_at = datetime.now(UTC)
            session.add(
                Message(
                    conversation_id=run.conversation_id,
                    query_run_id=run.id,
                    role="assistant",
                    content=run.answer,
                )
            )
            _record_step(
                session,
                run,
                stage="query",
                status="failed",
                summary="Query execution stopped safely",
                error_code=type(error).__name__,
            )
            session.commit()
        _emit(run_id, "run.failed", {"error_code": type(error).__name__})


def submit_query_run(
    session: Session,
    *,
    workspace_id: UUID,
    question: str,
    conversation_id: UUID | None,
) -> QueryRun:
    workspace = session.get(Workspace, workspace_id)
    if workspace is None:
        raise LookupError("workspace_not_found")
    if conversation_id is not None:
        conversation = session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.workspace_id == workspace_id,
            )
        )
        if conversation is None:
            raise LookupError("conversation_not_found")
    else:
        conversation = Conversation(workspace_id=workspace_id, title=question[:120])
        session.add(conversation)
        session.flush()
    run_id = uuid4()
    run = QueryRun(
        id=run_id,
        workspace_id=workspace_id,
        conversation_id=conversation.id,
        trace_id=str(run_id),
        question=question,
        status="queued",
    )
    session.add(run)
    session.add(Message(conversation_id=conversation.id, query_run_id=run_id, role="user", content=question))
    conversation.updated_at = datetime.now(UTC)
    session.commit()
    _emit(run_id, "request.accepted", {"workspace_id": str(workspace_id)})
    return run


def run_query_background(run_id: UUID) -> None:
    from atlas_rag.db.session import get_session_factory

    session = get_session_factory()()
    try:
        execute_query_run(session, run_id)
    finally:
        session.close()
