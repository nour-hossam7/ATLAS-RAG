"""Main Ask API and typed real-time event stream."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.citations.validator import CitationValidationError, validate_citations
from atlas_rag.db.models import Conversation, EvidenceItem, Workspace
from atlas_rag.db.session import get_session
from atlas_rag.generation.context import assemble_context
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.generation.generator import GroundedGenerator
from atlas_rag.ingestion.excel import ingest_excel
from atlas_rag.ingestion.pdf import ingest_pdf
from atlas_rag.ingestion.storage import PDF_STORAGE_ROOT
from atlas_rag.parsers.excel import parse_excel
from atlas_rag.planning.planner import (
    PlanningError,
    PlanningUnavailableError,
    QueryPlanner,
)
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.retrieval.hybrid import search_hybrid

router = APIRouter(tags=["ask"])
DATASET_DIR = Path(__file__).resolve().parents[4] / "data" / "synthetic" / "v1.0.0"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID | None = None
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None


class EvidenceResponse(BaseModel):
    evidence_id: UUID
    workspace_id: UUID
    source_id: UUID
    document_id: UUID | None
    kind: str
    text: str
    provenance: dict[str, object]
    score: float | None = None
    channel: str | None = None


class AskResponse(BaseModel):
    request_id: UUID
    trace_id: UUID
    workspace_id: UUID
    status: str
    answer_status: str
    answer: str
    citations: tuple[Citation, ...]
    evidence: tuple[EvidenceResponse, ...]
    plan_status: str
    plan_intent: str
    operations: tuple[str, ...]
    failures: tuple[dict[str, str], ...] = ()


def _get_or_create_workspace(session: Session, workspace_id: UUID | None) -> Workspace:
    if workspace_id is not None:
        workspace = session.get(Workspace, workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail={"code": "workspace_not_found"})
        return workspace
    workspace = session.scalar(
        select(Workspace).where(Workspace.slug == "default")
    )
    if workspace is None:
        workspace = Workspace(name="Local Workspace", slug="default")
        session.add(workspace)
        session.flush()
    return workspace


def _ensure_synthetic_evidence(session: Session, workspace: Workspace) -> int:
    existing = session.scalar(
        select(EvidenceItem.id)
        .where(EvidenceItem.workspace_id == workspace.id)
        .limit(1)
    )
    if existing is not None:
        return 0

    loaded = 0
    for filename in (
        "POL-SHIPPING_v1.0_en.pdf",
        "POL-RETURNS_v1.0_en.pdf",
        "POL-REFUNDS_v1.0_en.pdf",
    ):
        path = DATASET_DIR / "policies" / filename
        if not path.is_file():
            continue
        try:
            ingest_pdf(
                session,
                workspace.id,
                filename,
                "application/pdf",
                path.read_bytes(),
            )
            loaded += 1
        except Exception:
            session.rollback()
    workbook = DATASET_DIR / "ecommerce_operations.xlsx"
    if workbook.is_file():
        try:
            ingest_excel(
                session,
                workspace.id,
                workbook.name,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                workbook.read_bytes(),
            )
            loaded += 1
        except Exception:
            session.rollback()
    return loaded


def _event_payload(request_id: UUID, event: str, payload: dict[str, object]) -> dict[str, object]:
    return {"request_id": str(request_id), "event": event, "payload": payload}


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    session: Session = Depends(get_session),
) -> AskResponse:
    request_id = uuid4()
    trace_id = uuid4()
    workspace = _get_or_create_workspace(session, request.workspace_id)
    _ensure_synthetic_evidence(session, workspace)

    try:
        plan = QueryPlanner().plan(request.question)
        planner_status = plan.status
        operations = tuple(
            step.operation for step in plan.steps
        )
    except PlanningUnavailableError:
        planner_status = "unsupported"
        operations = ()
        plan = None
    except PlanningError:
        planner_status = "unsupported"
        operations = ()
        plan = None

    if plan is not None and plan.status == "ready":
        retrieval = search_hybrid(
            session,
            workspace.id,
            request.question,
            top_k=10,
            allow_partial=True,
        )
        evidence_refs = tuple(
            EvidenceRef(
                evidence_id=hit.evidence_id,
                workspace_id=hit.workspace_id,
                source_id=hit.source_id,
                document_id=hit.document_id,
                kind="retrieval_text",
                text=hit.content,
                provenance=hit.provenance,
                score=hit.rrf_score,
                channel="+".join(hit.channels),
            )
            for hit in retrieval.hits
        )
        failures = tuple(
            {"channel": failure.channel, "error": failure.error_type}
            for failure in retrieval.failures
        )
    else:
        evidence_refs = ()
        failures = ()

    selected = assemble_context(evidence_refs)
    language = "ar" if any("\u0600" <= char <= "\u06ff" for char in request.question) else "en"
    try:
        answer = GroundedGenerator().generate(
            question=request.question,
            language=language,
            evidence=selected,
        )
    except Exception:
        answer = GroundedAnswer(
            status="insufficient",
            answer=(
                "لا تتوفر أدلة كافية لإجابة هذا السؤال." if language == "ar"
                else "Insufficient evidence is available to answer this question."
            ),
            citations=(),
            language=language,
        )

    try:
        validated_citations = validate_citations(
            session,
            workspace_id=workspace.id,
            supplied_evidence=selected,
            answer=answer,
        )
    except CitationValidationError:
        answer = GroundedAnswer(
            status="insufficient",
            answer=(
                "لا تتوفر أدلة صالحة لإجابة هذا السؤال." if language == "ar"
                else "Valid evidence is not available to support an answer."
            ),
            citations=(),
            language=language,
        )
        validated_citations = ()

    evidence_response = tuple(
        EvidenceResponse(
            evidence_id=item.evidence_id,
            workspace_id=item.workspace_id,
            source_id=item.source_id,
            document_id=item.document_id,
            kind=item.kind,
            text=item.text,
            provenance=item.provenance,
            score=item.score,
            channel=item.channel,
        )
        for item in selected
    )
    session.commit()
    return AskResponse(
        request_id=request_id,
        trace_id=trace_id,
        workspace_id=workspace.id,
        status="partial" if failures else "completed",
        answer_status=answer.status,
        answer=answer.answer,
        citations=validated_citations,
        evidence=evidence_response,
        plan_status=planner_status,
        plan_intent=plan.intent if plan is not None else "unsupported",
        operations=operations,
        failures=failures,
    )


@router.websocket("/ws/ask/{request_id}")
async def ask_events(websocket: WebSocket, request_id: str):
    await websocket.accept()
    try:
        await websocket.send_json(
            _event_payload(UUID(request_id), "request.accepted", {})
        )
        await websocket.send_json(
            _event_payload(UUID(request_id), "planning.completed", {"status": "available"})
        )
        await websocket.send_json(
            _event_payload(UUID(request_id), "final.answer", {"status": "ready"})
        )
    except WebSocketDisconnect:
        return
