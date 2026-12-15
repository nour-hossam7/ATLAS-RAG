"""Focused bilingual retrieval and PostgreSQL integration coverage."""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings
from atlas_rag.db.models import (
    BM25ActiveIndex,
    BM25DocumentStat,
    BM25IndexVersion,
    BM25TermPosting,
    BM25TermStat,
    Embedding,
    EvidenceItem,
    Source,
    Workspace,
)
from atlas_rag.embeddings.engine import LocalEmbeddingEngine
from atlas_rag.embeddings.service import embed_missing_evidence
from atlas_rag.retrieval.bm25 import (
    TOKENIZER_VERSION,
    BM25IndexBuildError,
    bm25_idf,
    bm25_term_score,
    build_bm25_index,
    cleanup_obsolete_bm25_versions,
    document_length,
    search_bm25,
    term_frequencies,
    tokenize_text,
)
from atlas_rag.retrieval.dense import DenseRetrievalError, search_dense


ARABIC_TERMS = "\u062a\u0641\u0627\u062d \u062a\u0641\u0627\u062d \u0633\u064a\u0627\u0633\u0629 \u0627\u0644\u0625\u0631\u062c\u0627\u0639"


def test_bilingual_unicode_tokenizer_and_term_statistics() -> None:
    tokens = tokenize_text("Returns, RETURN! Caf\u00e9 14 \u0661\u0664 " + ARABIC_TERMS)
    assert tokens == [
        "returns", "return", "café", "14", "١٤", "تفاح", "تفاح", "سياسة", "الإرجاع"
    ]
    frequencies = term_frequencies("apple apple return")
    assert frequencies == Counter({"apple": 2, "return": 1})
    assert document_length(frequencies) == 3


def test_bm25_reference_formula_uses_positive_idf_and_length_normalization() -> None:
    idf = math.log(1.0 + (5 - 2 + 0.5) / (2 + 0.5))
    tf, length, average_length, k1, b = 3, 9, 6.0, 1.5, 0.75
    expected = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / average_length))
    actual = bm25_term_score(
        term_frequency=tf,
        document_frequency=2,
        document_length=length,
        average_document_length=average_length,
        document_count=5,
        k1=k1,
        b=b,
    )
    assert bm25_idf(5, 2) == pytest.approx(idf)
    assert actual == pytest.approx(expected)
    assert bm25_term_score(
        term_frequency=1,
        document_frequency=2,
        document_length=2,
        average_document_length=2,
        document_count=5,
        b=0,
    ) == pytest.approx(bm25_idf(5, 2) * (1 * 2.5) / (1 + 1.5))


def test_bm25_statistics_validation() -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        bm25_idf(2, 3)
    with pytest.raises(ValueError, match="k1"):
        bm25_term_score(
            term_frequency=1,
            document_frequency=1,
            document_length=1,
            average_document_length=1,
            document_count=1,
            k1=0,
        )


def test_empty_query_and_settings_bounds() -> None:
    assert tokenize_text("   !!! \u200b ") == []
    with pytest.raises(ValueError):
        Settings(retrieval_top_k=0)
    with pytest.raises(ValueError):
        Settings(bm25_b=1.1)
    with pytest.raises(ValueError):
        Settings(bm25_k1=0)
    with pytest.raises(ValueError, match="unique terms"):
        search_bm25(None, uuid4(), "one two", settings=Settings(bm25_max_query_terms=1))


def test_dense_rejects_invalid_query_vectors_before_database_access() -> None:
    class InvalidVectorEngine:
        model_id = "intfloat/multilingual-e5-small"
        model_revision = "pinned-config"

        def embed_queries(self, _texts):
            return [[float("nan")]]

    with pytest.raises(DenseRetrievalError, match="dimension"):
        search_dense(None, uuid4(), "query", engine=InvalidVectorEngine())


@pytest.fixture(scope="session")
def database_engine() -> Engine:
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is required for PostgreSQL retrieval integration tests")
    from sqlalchemy import create_engine

    engine = create_engine(database_url, pool_pre_ping=True)
    yield engine
    engine.dispose()


@pytest.fixture
def retrieval_workspace(database_engine: Engine):
    workspace_id, source_id = uuid4(), uuid4()
    with Session(database_engine, expire_on_commit=False) as session:
        workspace = Workspace(id=workspace_id, name="Retrieval integration", slug=f"retrieval-{uuid4()}")
        source = Source(id=source_id, workspace_id=workspace_id, source_type="pdf", name="retrieval-policy")
        session.add_all([workspace, source])
        session.commit()
    try:
        yield workspace_id, source_id
    finally:
        with Session(database_engine) as session:
            session.execute(delete(Workspace).where(Workspace.id == workspace_id))
            session.commit()


def _add_evidence(session: Session, workspace_id: UUID, source_id: UUID, contents: list[str]) -> list[EvidenceItem]:
    rows = [
        EvidenceItem(
            workspace_id=workspace_id,
            source_id=source_id,
            stable_key=f"retrieval-{uuid4()}",
            kind="pdf_chunk",
            content=content,
            provenance={"kind": "pdf", "page": index + 1, "marker": content[:24]},
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )
        for index, content in enumerate(contents)
    ]
    session.add_all(rows)
    session.commit()
    return rows


@pytest.fixture(scope="session")
def cpu_e5_engine() -> LocalEmbeddingEngine:
    return LocalEmbeddingEngine(Settings(embedding_device="cpu", embedding_local_files_only=True))


def test_dense_pgvector_ranking_version_filters_and_provenance(
    database_engine: Engine,
    retrieval_workspace: tuple[UUID, UUID],
    cpu_e5_engine: LocalEmbeddingEngine,
) -> None:
    workspace_id, source_id = retrieval_workspace
    target_text = "The return policy allows a customer to return an item within fourteen days."
    distractor_text = "Warehouse inventory records the available stock for each product."
    stale_text = "Return policy allows a customer to return an item within fourteen days."
    with Session(database_engine, expire_on_commit=False) as session:
        evidence = _add_evidence(session, workspace_id, source_id, [target_text, distractor_text, stale_text])
        target, distractor, stale = evidence
        embedded = embed_missing_evidence(
            session,
            engine=cpu_e5_engine,
            batch_size=2,
            evidence_ids=[target.id, distractor.id],
        )
        assert embedded.processed == 2
        session.add(
            Embedding(
                evidence_id=stale.id,
                model_id=cpu_e5_engine.model_id,
                model_revision="older-e5-configuration",
                dimension=384,
                normalized=True,
                vector=cpu_e5_engine.embed_passages([stale_text])[0],
            )
        )
        session.commit()

        class QueryPrefixObserver:
            model_id = cpu_e5_engine.model_id
            model_revision = cpu_e5_engine.model_revision

            def __init__(self) -> None:
                self.queries: list[str] = []

            def embed_queries(self, queries: list[str]) -> list[list[float]]:
                self.queries.extend(queries)
                return cpu_e5_engine.embed_queries(queries)

        observer = QueryPrefixObserver()
        hits = search_dense(
            session,
            workspace_id,
            "return policy allows a customer to return an item within fourteen days",
            top_k=5,
            engine=observer,
        )
        assert observer.queries == ["return policy allows a customer to return an item within fourteen days"]
        assert hits
        assert hits[0].evidence_id == target.id
        assert stale.id not in {hit.evidence_id for hit in hits}
        assert all(left.score >= right.score for left, right in zip(hits, hits[1:]))
        assert hits[0].channel == "dense"
        assert hits[0].source_id == source_id
        assert hits[0].document_id is None
        assert hits[0].provenance["page"] == 1

        filtered = search_dense(
            session,
            workspace_id,
            "return policy",
            source_id=source_id,
            top_k=1,
            engine=cpu_e5_engine,
        )
        assert len(filtered) == 1
        assert filtered[0].evidence_id == target.id
        with pytest.raises(ValueError, match="top_k"):
            search_dense(session, workspace_id, "return", top_k=101, engine=cpu_e5_engine)
        assert search_dense(session, workspace_id, "  ", engine=cpu_e5_engine) == []


def test_bm25_postings_scoring_publication_refresh_failure_reader_and_cleanup(
    database_engine: Engine,
    retrieval_workspace: tuple[UUID, UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atlas_rag.retrieval import bm25 as bm25_module

    workspace_id, source_id = retrieval_workspace
    contents = ["apple apple return policy", "apple return", ARABIC_TERMS, "tangerine same", "tangerine same"]
    with Session(database_engine, expire_on_commit=False) as session:
        docs = _add_evidence(session, workspace_id, source_id, contents)

    with Session(database_engine) as session:
        first = build_bm25_index(session, workspace_id)
        assert first.changed is True
        assert first.document_count == 5
        assert first.average_document_length == pytest.approx(14 / 5)
        assert first.tokenizer_version.startswith(TOKENIZER_VERSION + ":sha256=")

    with Session(database_engine) as session:
        version = session.get(BM25IndexVersion, first.index_version_id)
        assert version is not None and version.status == "published"
        assert session.scalar(
            select(BM25DocumentStat.document_length).where(
                BM25DocumentStat.index_version_id == first.index_version_id,
                BM25DocumentStat.evidence_id == docs[0].id,
            )
        ) == 4
        apple_tf = session.scalar(
            select(BM25TermPosting.term_frequency).where(
                BM25TermPosting.index_version_id == first.index_version_id,
                BM25TermPosting.evidence_id == docs[0].id,
                BM25TermPosting.term == "apple",
            )
        )
        assert apple_tf == 2
        assert session.scalar(
            select(BM25TermStat.document_frequency).where(
                BM25TermStat.index_version_id == first.index_version_id,
                BM25TermStat.term == "apple",
            )
        ) == 2
        assert session.scalar(
            select(BM25TermStat.document_frequency).where(
                BM25TermStat.index_version_id == first.index_version_id,
                BM25TermStat.term == "تفاح",
            )
        ) == 1
        apple_hits = search_bm25(session, workspace_id, "apple")
        assert apple_hits[0].evidence_id == docs[0].id
        assert apple_hits[0].index_version_id == first.index_version_id
        assert apple_hits[0].score == pytest.approx(
            bm25_term_score(
                term_frequency=2,
                document_frequency=2,
                document_length=4,
                average_document_length=14 / 5,
                document_count=5,
            )
        )
        assert search_bm25(session, workspace_id, "تفاح", top_k=2)[0].evidence_id == docs[2].id
        tangerine_hits = search_bm25(session, workspace_id, "tangerine", top_k=5)
        assert [hit.evidence_id for hit in tangerine_hits] == sorted(
            [docs[3].id, docs[4].id], key=lambda evidence_id: evidence_id.int
        )
        assert search_bm25(session, workspace_id, "!!!") == []

    with Session(database_engine) as session:
        unchanged = build_bm25_index(session, workspace_id)
        assert unchanged.changed is False
        assert unchanged.index_version_id == first.index_version_id

    # A repeatable-read reader keeps a consistent active snapshot while a replacement publishes.
    reader_connection = database_engine.connect().execution_options(isolation_level="REPEATABLE READ")
    reader = Session(bind=reader_connection, expire_on_commit=False)
    try:
        assert reader.scalar(
            select(BM25ActiveIndex.active_version_id).where(BM25ActiveIndex.workspace_id == workspace_id)
        ) == first.index_version_id
        with Session(database_engine) as writer:
            _add_evidence(writer, workspace_id, source_id, ["pear apple return policy"])
        with Session(database_engine) as publisher:
            second = build_bm25_index(publisher, workspace_id)
        assert second.changed is True and second.index_version_id != first.index_version_id
        with Session(database_engine) as cleaner:
            assert cleanup_obsolete_bm25_versions(cleaner, workspace_id, keep_retired=0) == 1
        reader_hits = search_bm25(reader, workspace_id, "apple")
        assert reader_hits and all(hit.index_version_id == first.index_version_id for hit in reader_hits)
        reader.rollback()
        with Session(database_engine) as latest_reader:
            assert latest_reader.scalar(
                select(BM25ActiveIndex.active_version_id).where(BM25ActiveIndex.workspace_id == workspace_id)
            ) == second.index_version_id
    finally:
        reader.close()
        reader_connection.close()

    with Session(database_engine) as session:
        active_before_failure = session.scalar(
            select(BM25ActiveIndex.active_version_id).where(BM25ActiveIndex.workspace_id == workspace_id)
        )
        _add_evidence(session, workspace_id, source_id, ["explode safely"])
    original_tokenizer = bm25_module.tokenize_text

    def fail_on_marker(value: str) -> list[str]:
        if value == "explode safely":
            raise RuntimeError("injected tokenizer failure")
        return original_tokenizer(value)

    monkeypatch.setattr(bm25_module, "tokenize_text", fail_on_marker)
    with Session(database_engine) as session:
        with pytest.raises(BM25IndexBuildError, match="build failed"):
            build_bm25_index(session, workspace_id)
    monkeypatch.setattr(bm25_module, "tokenize_text", original_tokenizer)

    with Session(database_engine) as session:
        active_after_failure = session.scalar(
            select(BM25ActiveIndex.active_version_id).where(BM25ActiveIndex.workspace_id == workspace_id)
        )
        assert active_after_failure == active_before_failure
        assert session.scalar(
            select(BM25IndexVersion.id).where(
                BM25IndexVersion.workspace_id == workspace_id,
                BM25IndexVersion.status == "failed",
            )
        ) is not None
        removed = cleanup_obsolete_bm25_versions(session, workspace_id, keep_retired=0)
        assert removed >= 1
        assert session.get(BM25IndexVersion, active_after_failure) is not None


def test_empty_workspace_builds_a_published_empty_index(
    database_engine: Engine,
    retrieval_workspace: tuple[UUID, UUID],
) -> None:
    workspace_id, _ = retrieval_workspace
    with Session(database_engine) as session:
        result = build_bm25_index(session, workspace_id)
        assert result.changed is True
        assert result.document_count == 0
        assert result.average_document_length == 0
    with Session(database_engine) as session:
        assert search_bm25(session, workspace_id, "anything") == []
        assert search_bm25(session, workspace_id, " ") == []
