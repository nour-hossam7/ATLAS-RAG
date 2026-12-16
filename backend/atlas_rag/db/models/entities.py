"""Database entities approved for the ATLAS RAG application database."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from atlas_rag.db.base import Base


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    sources: Mapped[list[Source]] = relationship(back_populates="workspace")


class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint("source_type IN ('pdf', 'excel', 'postgresql')", name="source_type"),
        CheckConstraint("status IN ('configured', 'ready', 'indexing', 'failed', 'disabled')", name="status"),
        Index("ix_sources_workspace_status", "workspace_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)
    name: Mapped[str] = mapped_column(String(240), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="configured", server_default="configured")
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    credential_ref: Mapped[str | None] = mapped_column(String(512))
    source_version: Mapped[str | None] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    workspace: Mapped[Workspace] = relationship(back_populates="sources")
    documents: Mapped[list[Document]] = relationship(back_populates="source")
    evidence_items: Mapped[list[EvidenceItem]] = relationship(back_populates="source")


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'partial', 'completed', 'failed', 'cancelled')", name="status"),
        CheckConstraint("progress >= 0 AND progress <= 100", name="progress_range"),
        CheckConstraint("retry_count >= 0", name="retry_count_nonnegative"),
        Index("ix_ingestion_jobs_source_created", "source_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source_id: Mapped[UUID] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued", server_default="queued")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", server_default="queued")
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    failure_code: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("source_id", "checksum", name="uq_documents_source_checksum"),
        Index("ix_documents_source", "source_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source_id: Mapped[UUID] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    checksum: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    parsed_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[Source] = relationship(back_populates="documents")


class EvidenceItem(Base):
    __tablename__ = "evidence_items"
    __table_args__ = (
        CheckConstraint("kind IN ('pdf_chunk', 'excel_row', 'sql_record')", name="kind"),
        UniqueConstraint("source_id", "stable_key", name="uq_evidence_source_stable_key"),
        Index("ix_evidence_workspace_source", "workspace_id", "source_id"),
        Index("ix_evidence_document", "document_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    source_id: Mapped[UUID] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    document_id: Mapped[UUID | None] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    stable_key: Mapped[str] = mapped_column(String(512), nullable=False)
    kind: Mapped[str] = mapped_column(String(24), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    structured_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    language: Mapped[str | None] = mapped_column(String(16))
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[Source] = relationship(back_populates="evidence_items")
    embeddings: Mapped[list[Embedding]] = relationship(back_populates="evidence_item", cascade="all, delete-orphan")


class Embedding(Base):
    __tablename__ = "embeddings"
    __table_args__ = (
        CheckConstraint("dimension = 384", name="dimension_384"),
        UniqueConstraint("evidence_id", "model_id", "model_revision", name="uq_embeddings_evidence_model_revision"),
        Index("ix_embeddings_model", "model_id", "model_revision"),
        Index("ix_embeddings_vector_cosine", "vector", postgresql_using="hnsw", postgresql_ops={"vector": "vector_cosine_ops"}),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    evidence_id: Mapped[UUID] = mapped_column(ForeignKey("evidence_items.id", ondelete="CASCADE"), nullable=False)
    model_id: Mapped[str] = mapped_column(String(240), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(160), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False, default=384, server_default="384")
    normalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    vector: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    evidence_item: Mapped[EvidenceItem] = relationship(back_populates="embeddings")


class BM25IndexVersion(Base):
    __tablename__ = "bm25_index_versions"
    __table_args__ = (
        CheckConstraint("status IN ('building', 'published', 'failed', 'retired')", name="status"),
        CheckConstraint("document_count >= 0", name="document_count_nonnegative"),
        CheckConstraint("average_document_length >= 0", name="average_document_length_nonnegative"),
        UniqueConstraint("id", "workspace_id", name="uq_bm25_version_workspace"),
        Index("ix_bm25_index_versions_workspace_status", "workspace_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    tokenizer_version: Mapped[str] = mapped_column(String(160), nullable=False)
    document_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    average_document_length: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="building", server_default="building")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BM25ActiveIndex(Base):
    __tablename__ = "bm25_active_indexes"
    __table_args__ = (
        ForeignKeyConstraint(
            ["active_version_id", "workspace_id"],
            ["bm25_index_versions.id", "bm25_index_versions.workspace_id"],
            ondelete="RESTRICT",
            name="fk_bm25_active_version_workspace",
        ),
    )

    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    active_version_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BM25DocumentStat(Base):
    __tablename__ = "bm25_document_stats"
    __table_args__ = (
        ForeignKeyConstraint(["index_version_id"], ["bm25_index_versions.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["evidence_id"], ["evidence_items.id"], ondelete="CASCADE"),
        CheckConstraint("document_length >= 0", name="document_length_nonnegative"),
        Index("ix_bm25_document_stats_evidence", "evidence_id"),
    )

    index_version_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    evidence_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    document_length: Mapped[int] = mapped_column(Integer, nullable=False)


class BM25TermPosting(Base):
    __tablename__ = "bm25_term_postings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["index_version_id", "evidence_id"],
            ["bm25_document_stats.index_version_id", "bm25_document_stats.evidence_id"],
            ondelete="CASCADE",
        ),
        CheckConstraint("term_frequency > 0", name="term_frequency_positive"),
        Index("ix_bm25_term_postings_evidence", "index_version_id", "evidence_id"),
    )

    index_version_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    term: Mapped[str] = mapped_column(Text, primary_key=True)
    evidence_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    term_frequency: Mapped[int] = mapped_column(Integer, nullable=False)


class BM25TermStat(Base):
    __tablename__ = "bm25_term_stats"
    __table_args__ = (
        ForeignKeyConstraint(["index_version_id"], ["bm25_index_versions.id"], ondelete="CASCADE"),
        CheckConstraint("document_frequency > 0", name="document_frequency_positive"),
        Index("ix_bm25_term_stats_term", "term"),
    )

    index_version_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    term: Mapped[str] = mapped_column(Text, primary_key=True)
    document_frequency: Mapped[int] = mapped_column(Integer, nullable=False)


class Entity(Base):
    __tablename__ = "entities"
    __table_args__ = (
        UniqueConstraint("workspace_id", "entity_type", "canonical_name", name="uq_entities_workspace_type_name"),
        Index("ix_entities_workspace_business_id", "workspace_id", "business_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(512), nullable=False)
    business_id: Mapped[str | None] = mapped_column(String(240))
    attributes: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))


class Relationship(Base):
    __tablename__ = "relationships"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        Index("ix_relationships_subject", "subject_entity_id"),
        Index("ix_relationships_object", "object_entity_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    subject_entity_id: Mapped[UUID] = mapped_column(ForeignKey("entities.id", ondelete="CASCADE"), nullable=False)
    object_entity_id: Mapped[UUID] = mapped_column(ForeignKey("entities.id", ondelete="CASCADE"), nullable=False)
    predicate: Mapped[str] = mapped_column(String(240), nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(100), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    primary_evidence_id: Mapped[UUID] = mapped_column(ForeignKey("evidence_items.id", ondelete="RESTRICT"), nullable=False)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))


class RelationshipEvidence(Base):
    """Additional evidence for an edge; the relationship's primary evidence is required."""

    __tablename__ = "relationship_evidence"

    relationship_id: Mapped[UUID] = mapped_column(ForeignKey("relationships.id", ondelete="CASCADE"), primary_key=True)
    evidence_id: Mapped[UUID] = mapped_column(ForeignKey("evidence_items.id", ondelete="RESTRICT"), primary_key=True)


class SQLSchemaSnapshot(Base):
    __tablename__ = "sql_schema_snapshots"
    __table_args__ = (Index("ix_sql_schema_snapshots_source_inspected", "source_id", "inspected_at"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source_id: Mapped[UUID] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    schema_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    inspected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_workspace_updated", "workspace_id", "updated_at"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str | None] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    messages: Mapped[list[Message]] = relationship(back_populates="conversation", cascade="all, delete-orphan")


class QueryRun(Base):
    __tablename__ = "query_runs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'completed', 'partial', 'failed')", name="status"),
        Index("ix_query_runs_workspace_created", "workspace_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    trace_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", server_default="queued")
    answer_status: Mapped[str | None] = mapped_column(String(40))
    answer: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    steps: Mapped[list[QueryStep]] = relationship(back_populates="query_run", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="role"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    query_run_id: Mapped[UUID | None] = mapped_column(ForeignKey("query_runs.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class QueryStep(Base):
    __tablename__ = "query_steps"
    __table_args__ = (
        CheckConstraint("status IN ('running', 'completed', 'partial', 'failed', 'skipped')", name="status"),
        UniqueConstraint("query_run_id", "sequence", name="uq_query_steps_run_sequence"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    query_run_id: Mapped[UUID] = mapped_column(ForeignKey("query_runs.id", ondelete="CASCADE"), nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    stage: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    safe_summary: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(String(100))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    query_run: Mapped[QueryRun] = relationship(back_populates="steps")


class Citation(Base):
    __tablename__ = "citations"
    __table_args__ = (Index("ix_citations_message", "message_id"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    message_id: Mapped[UUID] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"), nullable=False)
    evidence_id: Mapped[UUID] = mapped_column(ForeignKey("evidence_items.id", ondelete="RESTRICT"), nullable=False)
    label: Mapped[str] = mapped_column(String(512), nullable=False)
    location: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))


class EvaluationCase(Base):
    __tablename__ = "evaluation_cases"
    __table_args__ = (
        UniqueConstraint("suite_version", "case_key", name="uq_evaluation_cases_suite_key"),
        Index("ix_evaluation_cases_workspace", "workspace_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    workspace_id: Mapped[UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    suite_version: Mapped[str] = mapped_column(String(100), nullable=False)
    case_key: Mapped[str] = mapped_column(String(200), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str | None] = mapped_column(Text)
    expected_evidence_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    constraints: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        CheckConstraint("status IN ('running', 'completed', 'failed')", name="status"),
        Index("ix_evaluation_runs_case_created", "evaluation_case_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    evaluation_case_id: Mapped[UUID] = mapped_column(ForeignKey("evaluation_cases.id", ondelete="CASCADE"), nullable=False)
    query_run_id: Mapped[UUID | None] = mapped_column(ForeignKey("query_runs.id", ondelete="SET NULL"))
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="running", server_default="running")
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
