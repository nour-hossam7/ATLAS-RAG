"""Typed Knowledge Graph contracts."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class GraphEntity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: UUID
    workspace_id: UUID
    entity_type: str = Field(min_length=1, max_length=100)
    canonical_name: str = Field(min_length=1, max_length=512)
    business_id: str | None = Field(default=None, max_length=240)
    attributes: dict[str, str | int | float | bool] = Field(default_factory=dict)


class GraphRelationshipInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subject_business_id: str = Field(min_length=1, max_length=240)
    predicate: str = Field(min_length=1, max_length=240)
    object_business_id: str = Field(min_length=1, max_length=240)
    subject_entity_type: str = Field(default="unknown", max_length=100)
    object_entity_type: str = Field(default="unknown", max_length=100)
    evidence_ids: tuple[UUID, ...] = Field(min_length=1, max_length=100)
    confidence: float = Field(default=1.0, ge=0, le=1)


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: UUID
    entity_type: str
    canonical_name: str
    business_id: str | None
    depth: int = Field(ge=0)


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relationship_id: UUID
    subject_entity_id: UUID
    object_entity_id: UUID
    predicate: str
    confidence: float = Field(ge=0, le=1)
    evidence_ids: tuple[UUID, ...]


class GraphResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: UUID
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    truncated: bool
