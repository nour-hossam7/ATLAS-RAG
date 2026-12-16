"""Workspace, source, job, evidence, and bounded graph read APIs."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.db.models import Document, Entity, EvidenceItem, IngestionJob, SQLSchemaSnapshot, Source, Workspace
from atlas_rag.db.session import get_session
from atlas_rag.graph.contracts import GraphResult
from atlas_rag.graph.service import KnowledgeGraphService
from atlas_rag.sql_gateway.gateway import SafeSQLGateway, SQLGatewayError

router = APIRouter(tags=["workspaces"])


class WorkspaceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=160)
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,159}$")


class WorkspaceResponse(BaseModel):
    id: UUID
    name: str
    slug: str
    created_at: datetime | None


class JobResponse(BaseModel):
    id: UUID
    source_id: UUID
    stage: str
    status: str
    progress: int
    retry_count: int
    failure_code: str | None
    created_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None


class SourceResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    source_type: str
    name: str
    status: str
    source_version: str | None
    created_at: datetime | None
    latest_job: JobResponse | None


class EvidenceDetailResponse(BaseModel):
    evidence_id: UUID
    workspace_id: UUID
    source_id: UUID
    source_name: str
    document_id: UUID | None
    document_name: str | None
    kind: str
    content: str
    structured_payload: dict[str, Any] | None
    provenance: dict[str, Any]
    language: str | None


class SQLSourceResponse(BaseModel):
    source_id: UUID
    status: str
    database: str
    schema_name: str
    tables: tuple[str, ...]
    inspected_at: datetime


def _workspace_or_404(session: Session, workspace_id: UUID) -> Workspace:
    workspace = session.get(Workspace, workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail={"code": "workspace_not_found"})
    return workspace


@router.get("/workspaces", response_model=tuple[WorkspaceResponse, ...])
def list_workspaces(session: Session = Depends(get_session)) -> tuple[WorkspaceResponse, ...]:
    rows = session.scalars(select(Workspace).order_by(Workspace.created_at, Workspace.id)).all()
    return tuple(WorkspaceResponse.model_validate(row, from_attributes=True) for row in rows)


@router.post("/workspaces", response_model=WorkspaceResponse, status_code=201)
def create_workspace(payload: WorkspaceCreate, session: Session = Depends(get_session)) -> WorkspaceResponse:
    if session.scalar(select(Workspace.id).where(Workspace.slug == payload.slug)) is not None:
        raise HTTPException(status_code=409, detail={"code": "workspace_slug_exists"})
    row = Workspace(name=payload.name.strip(), slug=payload.slug)
    session.add(row)
    session.commit()
    session.refresh(row)
    return WorkspaceResponse.model_validate(row, from_attributes=True)


@router.get("/workspaces/{workspace_id}/sources", response_model=tuple[SourceResponse, ...])
def list_sources(workspace_id: UUID, session: Session = Depends(get_session)) -> tuple[SourceResponse, ...]:
    _workspace_or_404(session, workspace_id)
    sources = session.scalars(
        select(Source).where(Source.workspace_id == workspace_id).order_by(Source.created_at.desc())
    ).all()
    responses: list[SourceResponse] = []
    for source in sources:
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.source_id == source.id)
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
            .limit(1)
        )
        responses.append(
            SourceResponse(
                id=source.id,
                workspace_id=source.workspace_id,
                source_type=source.source_type,
                name=source.name,
                status=source.status,
                source_version=source.source_version,
                created_at=source.created_at,
                latest_job=JobResponse.model_validate(job, from_attributes=True) if job else None,
            )
        )
    return tuple(responses)


@router.post("/workspaces/{workspace_id}/sources/postgresql", response_model=SQLSourceResponse)
def attach_postgresql_source(workspace_id: UUID, session: Session = Depends(get_session)) -> SQLSourceResponse:
    _workspace_or_404(session, workspace_id)
    try:
        snapshot = SafeSQLGateway().inspect_source()
    except SQLGatewayError as error:
        raise HTTPException(status_code=503, detail={"code": "sql_source_unavailable"}) from error
    source = session.scalar(
        select(Source).where(
            Source.workspace_id == workspace_id,
            Source.source_type == "postgresql",
            Source.name == "E-commerce PostgreSQL",
        )
    )
    if source is None:
        source = Source(
            workspace_id=workspace_id,
            source_type="postgresql",
            name="E-commerce PostgreSQL",
            status="ready",
        )
        session.add(source)
        session.flush()
    source.status = "ready"
    source.config = {
        "database": "atlas_ecommerce_source",
        "schema": "ecommerce",
        "read_only": True,
        "allowlisted_tables": sorted(snapshot["tables"]),
    }
    inspected_at = datetime.now(UTC)
    session.add(SQLSchemaSnapshot(source_id=source.id, schema_metadata=snapshot, inspected_at=inspected_at))
    session.commit()
    return SQLSourceResponse(
        source_id=source.id,
        status=source.status,
        database=snapshot["database"],
        schema_name=snapshot["schema"],
        tables=tuple(sorted(snapshot["tables"])),
        inspected_at=inspected_at,
    )


@router.post("/sources/{source_id}/inspect", response_model=SQLSourceResponse)
def inspect_postgresql_source(source_id: UUID, session: Session = Depends(get_session)) -> SQLSourceResponse:
    source = session.get(Source, source_id)
    if source is None or source.source_type != "postgresql":
        raise HTTPException(status_code=404, detail={"code": "sql_source_not_found"})
    try:
        snapshot = SafeSQLGateway().inspect_source()
    except SQLGatewayError as error:
        source.status = "failed"
        session.commit()
        raise HTTPException(status_code=503, detail={"code": "sql_source_unavailable"}) from error
    source.status = "ready"
    source.config = {
        "database": "atlas_ecommerce_source",
        "schema": "ecommerce",
        "read_only": True,
        "allowlisted_tables": sorted(snapshot["tables"]),
    }
    inspected_at = datetime.now(UTC)
    session.add(SQLSchemaSnapshot(source_id=source.id, schema_metadata=snapshot, inspected_at=inspected_at))
    session.commit()
    return SQLSourceResponse(
        source_id=source.id,
        status=source.status,
        database=snapshot["database"],
        schema_name=snapshot["schema"],
        tables=tuple(sorted(snapshot["tables"])),
        inspected_at=inspected_at,
    )


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID, session: Session = Depends(get_session)) -> JobResponse:
    job = session.get(IngestionJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "job_not_found"})
    return JobResponse.model_validate(job, from_attributes=True)


@router.get("/workspaces/{workspace_id}/evidence/{evidence_id}", response_model=EvidenceDetailResponse)
def get_evidence(
    workspace_id: UUID,
    evidence_id: UUID,
    session: Session = Depends(get_session),
) -> EvidenceDetailResponse:
    _workspace_or_404(session, workspace_id)
    row = session.scalar(
        select(EvidenceItem).where(
            EvidenceItem.id == evidence_id,
            EvidenceItem.workspace_id == workspace_id,
        )
    )
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "evidence_not_found"})
    source = session.get(Source, row.source_id)
    document = session.get(Document, row.document_id) if row.document_id else None
    if source is None:
        raise HTTPException(status_code=404, detail={"code": "evidence_source_not_found"})
    return EvidenceDetailResponse(
        evidence_id=row.id,
        workspace_id=row.workspace_id,
        source_id=row.source_id,
        source_name=source.name,
        document_id=row.document_id,
        document_name=document.filename if document else None,
        kind=row.kind,
        content=row.content,
        structured_payload=row.structured_payload,
        provenance=row.provenance,
        language=row.language,
    )


@router.get("/workspaces/{workspace_id}/graph", response_model=GraphResult)
def get_graph(
    workspace_id: UUID,
    start_entity_id: UUID | None = None,
    max_depth: int = Query(default=2, ge=1, le=5),
    max_nodes: int = Query(default=30, ge=1, le=100),
    max_edges: int = Query(default=60, ge=1, le=200),
    session: Session = Depends(get_session),
) -> GraphResult:
    _workspace_or_404(session, workspace_id)
    service = KnowledgeGraphService()
    if start_entity_id is None:
        first = session.scalar(
            select(Entity)
            .where(Entity.workspace_id == workspace_id)
            .order_by(Entity.canonical_name, Entity.id)
            .limit(1)
        )
        if first is None:
            return GraphResult(workspace_id=workspace_id, nodes=(), edges=(), truncated=False)
        start_entity_id = first.id
    return service.traverse(
        session,
        workspace_id=workspace_id,
        start_entity_id=start_entity_id,
        max_depth=max_depth,
        max_nodes=min(max_nodes, service.settings.graph_max_nodes),
        max_edges=min(max_edges, service.settings.graph_max_edges),
    )
