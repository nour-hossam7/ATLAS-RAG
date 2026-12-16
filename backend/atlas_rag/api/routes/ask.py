"""Query-run submission, persistence, recovery, and real-time event routes."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.db.models import Citation as CitationRecord
from atlas_rag.db.models import EvidenceItem, Message, QueryRun, QueryStep, Workspace
from atlas_rag.db.session import get_session, get_session_factory
from atlas_rag.orchestration.events import query_event_hub
from atlas_rag.orchestration.service import run_query_background, submit_query_run

router = APIRouter(tags=["query-runs"])


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace_id: UUID | None = None
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None


class SubmissionResponse(BaseModel):
    run_id: UUID
    request_id: UUID
    trace_id: str
    workspace_id: UUID
    conversation_id: UUID
    status: str


class CitationResponse(BaseModel):
    evidence_id: UUID
    source_id: UUID
    document_id: UUID | None
    label: str
    location: dict[str, Any]


class EvidenceResponse(BaseModel):
    evidence_id: UUID
    workspace_id: UUID
    source_id: UUID
    document_id: UUID | None
    kind: str
    content: str
    provenance: dict[str, Any]
    score: float | None = None
    channel: str | None = None


class QueryStepResponse(BaseModel):
    sequence: int
    stage: str
    status: str
    duration_ms: int | None
    summary: str | None
    error_code: str | None
    metadata: dict[str, Any]


class QueryRunResponse(BaseModel):
    run_id: UUID
    trace_id: str
    workspace_id: UUID
    conversation_id: UUID
    question: str
    status: str
    answer_status: str | None
    answer: str | None
    citations: tuple[CitationResponse, ...]
    evidence: tuple[EvidenceResponse, ...]
    steps: tuple[QueryStepResponse, ...]
    created_at: datetime | None
    finished_at: datetime | None


class QueryEvent(BaseModel):
    run_id: UUID
    sequence: int = Field(ge=1)
    timestamp: datetime
    event: str
    payload: dict[str, Any]


def _default_workspace(session: Session) -> Workspace:
    workspace = session.scalar(select(Workspace).where(Workspace.slug == "default"))
    if workspace is None:
        workspace = Workspace(name="Local Workspace", slug="default")
        session.add(workspace)
        session.commit()
    return workspace


def _submit(
    *,
    session: Session,
    background_tasks: BackgroundTasks,
    workspace_id: UUID,
    question: str,
    conversation_id: UUID | None,
) -> SubmissionResponse:
    try:
        run = submit_query_run(
            session,
            workspace_id=workspace_id,
            question=question,
            conversation_id=conversation_id,
        )
    except LookupError as error:
        code = str(error)
        raise HTTPException(status_code=404, detail={"code": code}) from error
    background_tasks.add_task(run_query_background, run.id)
    return SubmissionResponse(
        run_id=run.id,
        request_id=run.id,
        trace_id=run.trace_id,
        workspace_id=run.workspace_id,
        conversation_id=run.conversation_id,
        status=run.status,
    )


@router.post("/ask", response_model=SubmissionResponse, status_code=202)
def ask(
    request: AskRequest,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
) -> SubmissionResponse:
    workspace = session.get(Workspace, request.workspace_id) if request.workspace_id else _default_workspace(session)
    if workspace is None:
        raise HTTPException(status_code=404, detail={"code": "workspace_not_found"})
    return _submit(
        session=session,
        background_tasks=background_tasks,
        workspace_id=workspace.id,
        question=request.question,
        conversation_id=request.conversation_id,
    )


@router.post("/workspaces/{workspace_id}/query-runs", response_model=SubmissionResponse, status_code=202)
def create_query_run(
    workspace_id: UUID,
    request: AskRequest,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
) -> SubmissionResponse:
    if request.workspace_id is not None and request.workspace_id != workspace_id:
        raise HTTPException(status_code=422, detail={"code": "workspace_id_mismatch"})
    return _submit(
        session=session,
        background_tasks=background_tasks,
        workspace_id=workspace_id,
        question=request.question,
        conversation_id=request.conversation_id,
    )


def _run_response(session: Session, run: QueryRun) -> QueryRunResponse:
    steps = session.scalars(
        select(QueryStep).where(QueryStep.query_run_id == run.id).order_by(QueryStep.sequence)
    ).all()
    answer_message = session.scalar(
        select(Message).where(Message.query_run_id == run.id, Message.role == "assistant")
    )
    citation_rows = session.scalars(
        select(CitationRecord).where(CitationRecord.message_id == answer_message.id)
    ).all() if answer_message else []
    evidence_ids = {
        UUID(value)
        for step in steps
        for value in step.metadata_json.get("evidence_ids", [])
        if isinstance(value, str)
    }
    evidence_rows = session.scalars(
        select(EvidenceItem).where(
            EvidenceItem.workspace_id == run.workspace_id,
            EvidenceItem.id.in_(evidence_ids),
        )
    ).all() if evidence_ids else []
    evidence_by_id = {row.id: row for row in evidence_rows}
    score_by_id: dict[UUID, tuple[float | None, str | None]] = {}
    for step in steps:
        for item in step.metadata_json.get("hits", []):
            try:
                score_by_id[UUID(item["evidence_id"])] = (item.get("score"), item.get("channel"))
            except (ValueError, TypeError, KeyError):
                continue
    return QueryRunResponse(
        run_id=run.id,
        trace_id=run.trace_id,
        workspace_id=run.workspace_id,
        conversation_id=run.conversation_id,
        question=run.question,
        status=run.status,
        answer_status=run.answer_status,
        answer=run.answer,
        citations=tuple(
            CitationResponse(
                evidence_id=row.evidence_id,
                source_id=evidence_by_id[row.evidence_id].source_id,
                document_id=evidence_by_id[row.evidence_id].document_id,
                label=row.label,
                location=row.location,
            )
            for row in citation_rows
            if row.evidence_id in evidence_by_id
        ),
        evidence=tuple(
            EvidenceResponse(
                evidence_id=row.id,
                workspace_id=row.workspace_id,
                source_id=row.source_id,
                document_id=row.document_id,
                kind=row.kind,
                content=row.content,
                provenance=row.provenance,
                score=score_by_id.get(row.id, (None, None))[0],
                channel=score_by_id.get(row.id, (None, None))[1],
            )
            for row in evidence_rows
        ),
        steps=tuple(
            QueryStepResponse(
                sequence=row.sequence,
                stage=row.stage,
                status=row.status,
                duration_ms=row.duration_ms,
                summary=row.safe_summary,
                error_code=row.error_code,
                metadata=row.metadata_json,
            )
            for row in steps
        ),
        created_at=run.created_at,
        finished_at=run.finished_at,
    )


@router.get("/query-runs/{run_id}", response_model=QueryRunResponse)
def get_query_run(run_id: UUID, session: Session = Depends(get_session)) -> QueryRunResponse:
    run = session.get(QueryRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail={"code": "query_run_not_found"})
    return _run_response(session, run)


@router.get("/workspaces/{workspace_id}/query-runs", response_model=tuple[QueryRunResponse, ...])
def list_query_runs(
    workspace_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> tuple[QueryRunResponse, ...]:
    if session.get(Workspace, workspace_id) is None:
        raise HTTPException(status_code=404, detail={"code": "workspace_not_found"})
    rows = session.scalars(
        select(QueryRun)
        .where(QueryRun.workspace_id == workspace_id)
        .order_by(QueryRun.created_at.desc(), QueryRun.id.desc())
        .limit(limit)
    ).all()
    return tuple(_run_response(session, row) for row in rows)


@router.get("/query-runs/{run_id}/steps", response_model=tuple[QueryStepResponse, ...])
def get_query_steps(run_id: UUID, session: Session = Depends(get_session)) -> tuple[QueryStepResponse, ...]:
    run = session.get(QueryRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail={"code": "query_run_not_found"})
    return _run_response(session, run).steps


@router.websocket("/query-runs/{run_id}/events")
async def query_run_events(
    websocket: WebSocket,
    run_id: UUID,
    after: int = Query(default=0, ge=0),
) -> None:
    session = get_session_factory()()
    try:
        run = session.get(QueryRun, run_id)
        if run is None:
            await websocket.close(code=4404, reason="query_run_not_found")
            return
        await websocket.accept()
        cursor = after
        sent_any = False
        while True:
            pending = query_event_hub.after(run_id, cursor)
            for item in pending:
                await websocket.send_json(item)
                cursor = item["sequence"]
                sent_any = True
            if query_event_hub.is_terminal(run_id):
                break
            if not pending:
                # On process restart, HTTP remains authoritative and this event lets the
                # client recover the persisted state without fabricating old stage events.
                session.refresh(run)
                if run.status in {"completed", "partial", "failed"} and not sent_any:
                    await websocket.send_json({
                        "run_id": str(run.id),
                        "sequence": cursor + 1,
                        "timestamp": datetime.now().astimezone().isoformat(),
                        "event": "run.recovered",
                        "payload": {"status": run.status, "answer_status": run.answer_status},
                    })
                    break
                await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        return
    finally:
        session.close()
