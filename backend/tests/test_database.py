"""Integration checks for the PostgreSQL application database."""

from __future__ import annotations

import os
from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from atlas_rag.db.models import (
    BM25DocumentStat,
    BM25IndexVersion,
    BM25TermPosting,
    EvidenceItem,
    Source,
    Workspace,
)


@pytest.fixture(scope="session")
def database_engine() -> Generator[Engine, None, None]:
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is required for PostgreSQL integration tests")
    engine = create_engine(database_url, pool_pre_ping=True)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(database_engine: Engine) -> Generator[Session, None, None]:
    with database_engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection, autoflush=False, expire_on_commit=False)
        try:
            yield session
        finally:
            session.close()
            transaction.rollback()


def test_database_connectivity_and_pgvector(database_engine: Engine) -> None:
    with database_engine.connect() as connection:
        assert connection.scalar(text("SELECT 1")) == 1
        assert connection.scalar(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")) == "vector"


def test_initial_migration_and_key_tables(database_engine: Engine) -> None:
    with database_engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM alembic_version")) == 1
        tables = connection.execute(
            text(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' "
                "AND tablename = ANY(:names)"
            ),
            {
                "names": [
                    "workspaces",
                    "sources",
                    "evidence_items",
                    "embeddings",
                    "bm25_index_versions",
                    "bm25_active_indexes",
                    "bm25_document_stats",
                    "bm25_term_postings",
                    "bm25_term_stats",
                    "relationships",
                    "query_runs",
                    "citations",
                ]
            },
        ).scalars().all()
        assert len(tables) == 12


def test_core_crud_and_foreign_keys(db_session: Session) -> None:
    workspace = Workspace(name="Integration workspace", slug=f"test-{uuid4()}")
    db_session.add(workspace)
    db_session.flush()

    source = Source(workspace_id=workspace.id, source_type="pdf", name="Policy", status="ready")
    db_session.add(source)
    db_session.flush()

    evidence = EvidenceItem(
        workspace_id=workspace.id,
        source_id=source.id,
        stable_key="page-1-chunk-1",
        kind="pdf_chunk",
        content="Return policy evidence",
        provenance={"page": 1},
        content_hash="hash-1",
    )
    db_session.add(evidence)
    db_session.flush()

    found = db_session.get(EvidenceItem, evidence.id)
    assert found is not None
    assert found.source_id == source.id
    assert found.provenance == {"page": 1}


def test_evidence_stable_key_uniqueness(db_session: Session) -> None:
    workspace = Workspace(name="Constraint workspace", slug=f"test-{uuid4()}")
    db_session.add(workspace)
    db_session.flush()
    source = Source(workspace_id=workspace.id, source_type="excel", name="Sales")
    db_session.add(source)
    db_session.flush()

    common = {
        "workspace_id": workspace.id,
        "source_id": source.id,
        "stable_key": "sheet-Sales-row-2",
        "kind": "excel_row",
        "content": "order id: 1001",
        "provenance": {"sheet": "Sales", "row": 2},
        "content_hash": "hash-2",
    }
    db_session.add(EvidenceItem(**common))
    db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(EvidenceItem(**common))
            db_session.flush()


def test_bm25_posting_requires_matching_document_stat(db_session: Session) -> None:
    workspace = Workspace(name="BM25 workspace", slug=f"test-{uuid4()}")
    db_session.add(workspace)
    db_session.flush()
    source = Source(workspace_id=workspace.id, source_type="pdf", name="BM25 source")
    db_session.add(source)
    db_session.flush()
    evidence = EvidenceItem(
        workspace_id=workspace.id,
        source_id=source.id,
        stable_key="bm25-doc-1",
        kind="pdf_chunk",
        content="retrieval evidence",
        provenance={"page": 1},
        content_hash="bm25-hash-1",
    )
    version = BM25IndexVersion(
        workspace_id=workspace.id,
        tokenizer_version="test-tokenizer-v1",
        status="building",
    )
    db_session.add_all([evidence, version])
    db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                BM25TermPosting(
                    index_version_id=version.id,
                    evidence_id=evidence.id,
                    term="evidence",
                    term_frequency=1,
                )
            )
            db_session.flush()

    db_session.add(BM25DocumentStat(index_version_id=version.id, evidence_id=evidence.id, document_length=2))
    db_session.flush()
    db_session.add(
        BM25TermPosting(
            index_version_id=version.id,
            evidence_id=evidence.id,
            term="evidence",
            term_frequency=1,
        )
    )
    db_session.flush()
