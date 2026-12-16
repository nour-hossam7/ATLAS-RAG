"""Focused bilingual retrieval and PostgreSQL integration coverage."""

from __future__ import annotations

import hashlib
import math
import os
import asyncio
from collections import Counter
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import (
    InterfaceError,
    InvalidRequestError,
    OperationalError,
    ProgrammingError,
)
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
from atlas_rag.retrieval.hybrid import (
    HybridRetrievalError,
    fuse_rrf,
    search_hybrid,
)
from atlas_rag.retrieval.contracts import EvidenceHit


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


def test_dense_database_failures_are_typed_and_preserve_cause() -> None:
    class ValidVectorEngine:
        model_id = "intfloat/multilingual-e5-small"
        model_revision = "pinned-config"

        def embed_queries(self, _texts):
            vector = [0.0] * 384
            vector[0] = 1.0
            return [vector]

    class FailingSession:
        def execute(self, _statement):
            raise OperationalError("SELECT 1", {}, Exception("database details hidden"))

    with pytest.raises(DenseRetrievalError, match="Database retrieval") as error:
        search_dense(FailingSession(), uuid4(), "query", engine=ValidVectorEngine())
    assert isinstance(error.value.__cause__, OperationalError)


@pytest.mark.parametrize(
    "failure",
    [
        ProgrammingError("SELECT broken", {}, Exception("invalid SQL")),
        InvalidRequestError("invalid session state"),
        InterfaceError("SELECT 1", {}, Exception("not a DB connection")),
    ],
)
def test_dense_unrelated_sqlalchemy_errors_are_not_normalized(failure: Exception) -> None:
    class ValidVectorEngine:
        model_id = "intfloat/multilingual-e5-small"
        model_revision = "pinned-config"

        def embed_queries(self, _texts):
            vector = [0.0] * 384
            vector[0] = 1.0
            return [vector]

    class FailingSession:
        def execute(self, _statement):
            raise failure

    if isinstance(failure, InterfaceError):
        with pytest.raises(DenseRetrievalError) as error:
            search_dense(FailingSession(), uuid4(), "query", engine=ValidVectorEngine())
        assert isinstance(error.value.__cause__, InterfaceError)
    else:
        with pytest.raises(type(failure)):
            search_dense(FailingSession(), uuid4(), "query", engine=ValidVectorEngine())


def test_dense_cancellation_is_not_normalized() -> None:
    class ValidVectorEngine:
        model_id = "intfloat/multilingual-e5-small"
        model_revision = "pinned-config"

        def embed_queries(self, _texts):
            vector = [0.0] * 384
            vector[0] = 1.0
            return [vector]

    class CancelledSession:
        def execute(self, _statement):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        search_dense(CancelledSession(), uuid4(), "query", engine=ValidVectorEngine())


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
        assert hits[0].workspace_id == workspace_id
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
        assert apple_hits[0].workspace_id == workspace_id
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


def _evidence_hit(
    evidence_id: UUID,
    channel: str,
    score: float,
    *,
    provenance: dict | None = None,
    workspace_id: UUID | None = None,
) -> EvidenceHit:
    source_id = UUID(int=900)
    return EvidenceHit(
        evidence_id=evidence_id,
        workspace_id=workspace_id or UUID(int=901),
        score=score,
        channel=channel,
        source_id=source_id,
        document_id=None,
        content=f"content-{evidence_id}",
        provenance=provenance or {"kind": "pdf", "page": 1},
    )


def test_rrf_reference_calculation_and_original_rank_score_preservation() -> None:
    both = UUID(int=1)
    dense_only = UUID(int=2)
    bm25_only = UUID(int=3)
    dense = [
        _evidence_hit(both, "dense", 0.91),
        _evidence_hit(dense_only, "dense", 0.81),
    ]
    bm25 = [
        _evidence_hit(bm25_only, "bm25", 4.2),
        _evidence_hit(both, "bm25", 3.1),
    ]

    hits = fuse_rrf(dense, bm25, rrf_k=60.0, top_k=10)
    by_id = {hit.evidence_id: hit for hit in hits}
    assert by_id[both].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert by_id[both].dense_rank == 1
    assert by_id[both].bm25_rank == 2
    assert by_id[both].dense_score == 0.91
    assert by_id[both].bm25_score == 3.1
    assert set(by_id[both].channels) == {"dense", "bm25"}
    assert by_id[dense_only].channels == ("dense",)
    assert by_id[bm25_only].channels == ("bm25",)
    assert by_id[bm25_only].rrf_score == pytest.approx(1 / 61)


def test_rrf_deduplicates_and_is_deterministic() -> None:
    lower = UUID(int=10)
    higher = UUID(int=20)
    dense = [
        _evidence_hit(lower, "dense", 0.5),
        _evidence_hit(lower, "dense", 0.4),
        _evidence_hit(higher, "dense", 0.3),
    ]
    bm25 = [
        _evidence_hit(higher, "bm25", 2.0),
        _evidence_hit(higher, "bm25", 1.0),
    ]
    hits = fuse_rrf(dense, bm25, rrf_k=60.0, top_k=10)
    assert len(hits) == 2
    assert hits[0].evidence_id == higher
    assert hits[0].dense_rank == 3
    assert hits[0].bm25_rank == 1
    assert hits[1].evidence_id == lower
    assert hits[1].dense_rank == 1
    assert hits[1].dense_score == 0.5

    tied_dense = [_evidence_hit(UUID(int=1), "dense", 0.1), _evidence_hit(UUID(int=2), "dense", 0.1)]
    tied_bm25 = [_evidence_hit(UUID(int=2), "bm25", 0.1), _evidence_hit(UUID(int=1), "bm25", 0.1)]
    tied_hits = fuse_rrf(tied_dense, tied_bm25, rrf_k=60.0, top_k=10)
    assert [hit.evidence_id for hit in tied_hits] == [UUID(int=1), UUID(int=2)]


@pytest.mark.parametrize(
    ("dense", "bm25"),
    [
        ([], [_evidence_hit(UUID(int=1), "bm25", 1.0)]),
        ([_evidence_hit(UUID(int=1), "dense", 0.5)], []),
        ([], []),
    ],
)
def test_rrf_empty_channel_cases(dense: list[EvidenceHit], bm25: list[EvidenceHit]) -> None:
    hits = fuse_rrf(dense, bm25, rrf_k=60.0, top_k=10)
    assert len(hits) == (1 if dense or bm25 else 0)


def test_rrf_candidate_limit_and_final_top_k() -> None:
    ids = [UUID(int=index) for index in range(1, 7)]
    dense = [_evidence_hit(evidence_id, "dense", 1.0 - index / 10) for index, evidence_id in enumerate(ids)]
    bm25 = [_evidence_hit(evidence_id, "bm25", 1.0) for evidence_id in reversed(ids)]
    hits = fuse_rrf(dense, bm25, rrf_k=60.0, candidate_count=4, top_k=3)
    assert len(hits) == 3
    assert all(hit.dense_rank is not None or hit.bm25_rank is not None for hit in hits)


def test_hybrid_channel_failures_are_strict_or_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    import atlas_rag.retrieval.hybrid as hybrid_module

    evidence_id = UUID(int=42)
    dense = [_evidence_hit(evidence_id, "dense", 0.8)]

    monkeypatch.setattr(hybrid_module, "search_dense", lambda *args, **kwargs: dense)

    def fail_bm25(*args, **kwargs):
        raise RuntimeError("bm25 unavailable")

    monkeypatch.setattr(hybrid_module, "search_bm25", fail_bm25)
    with pytest.raises(HybridRetrievalError, match="bm25"):
        search_hybrid(None, UUID(int=1), "query")

    partial = search_hybrid(
        None,
        UUID(int=1),
        "query",
        allow_partial=True,
    )
    assert not partial.complete
    assert len(partial.hits) == 1
    assert partial.failures[0].channel == "bm25"


def test_hybrid_dense_channel_failure_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    import atlas_rag.retrieval.hybrid as hybrid_module

    def fail_dense(*args, **kwargs):
        raise RuntimeError("dense unavailable")

    monkeypatch.setattr(hybrid_module, "search_dense", fail_dense)
    monkeypatch.setattr(
        hybrid_module,
        "search_bm25",
        lambda *args, **kwargs: [_evidence_hit(UUID(int=43), "bm25", 2.0)],
    )
    partial = search_hybrid(
        None,
        UUID(int=1),
        "query",
        allow_partial=True,
    )
    assert not partial.complete
    assert len(partial.hits) == 1
    assert partial.failures[0].channel == "dense"


def test_workspace_id_is_required_and_cross_workspace_fusion_is_rejected() -> None:
    evidence_id = UUID(int=1)
    with pytest.raises(TypeError):
        EvidenceHit(
            evidence_id=evidence_id,
            score=1.0,
            channel="dense",
            source_id=UUID(int=2),
            document_id=None,
            content="missing workspace",
            provenance={"kind": "pdf", "page": 1},
        )

    dense = [_evidence_hit(evidence_id, "dense", 0.9, workspace_id=UUID(int=10))]
    bm25 = [_evidence_hit(evidence_id, "bm25", 2.0, workspace_id=UUID(int=11))]
    with pytest.raises(ValueError, match="same workspace"):
        fuse_rrf(dense, bm25)


def test_hybrid_preserves_filters_and_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    import atlas_rag.retrieval.hybrid as hybrid_module

    workspace_id = UUID(int=100)
    source_id = UUID(int=101)
    document_id = UUID(int=102)
    evidence_id = UUID(int=103)
    provenance = {"kind": "pdf", "page": 7}
    seen: dict[str, dict] = {}

    def dense(*args, **kwargs):
        seen["dense"] = kwargs
        return [
            EvidenceHit(
                evidence_id=evidence_id,
                workspace_id=workspace_id,
                score=0.75,
                channel="dense",
                source_id=source_id,
                document_id=document_id,
                content="filtered evidence",
                provenance=provenance,
            )
        ]

    def bm25(*args, **kwargs):
        seen["bm25"] = kwargs
        return []

    monkeypatch.setattr(hybrid_module, "search_dense", dense)
    monkeypatch.setattr(hybrid_module, "search_bm25", bm25)
    result = search_hybrid(
        None,
        workspace_id,
        "filtered",
        top_k=3,
        candidate_count=12,
        source_id=source_id,
        document_id=document_id,
    )
    assert result.complete
    assert result.hits[0].source_id == source_id
    assert result.hits[0].document_id == document_id
    assert result.hits[0].provenance == provenance
    assert seen["dense"]["top_k"] == 12
    assert seen["dense"]["source_id"] == source_id
    assert seen["dense"]["document_id"] == document_id
    assert seen["bm25"]["top_k"] == 12
    assert seen["bm25"]["source_id"] == source_id
    assert seen["bm25"]["document_id"] == document_id


def test_hybrid_both_channels_empty_or_failed_is_observable(monkeypatch: pytest.MonkeyPatch) -> None:
    import atlas_rag.retrieval.hybrid as hybrid_module

    monkeypatch.setattr(hybrid_module, "search_dense", lambda *args, **kwargs: [])
    monkeypatch.setattr(hybrid_module, "search_bm25", lambda *args, **kwargs: [])
    result = search_hybrid(None, UUID(int=1), "query")
    assert result.complete
    assert result.hits == ()

    monkeypatch.setattr(hybrid_module, "search_dense", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(hybrid_module, "search_bm25", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("down")))
    partial = search_hybrid(None, UUID(int=1), "query", allow_partial=True)
    assert not partial.complete
    assert partial.hits == ()
    assert {failure.channel for failure in partial.failures} == {"dense", "bm25"}


def test_hybrid_pgvector_and_bm25_integration(
    database_engine: Engine,
    retrieval_workspace: tuple[UUID, UUID],
    cpu_e5_engine: LocalEmbeddingEngine,
) -> None:
    workspace_id, source_id = retrieval_workspace
    target_text = "The apple return policy allows returns within fourteen days."
    distractor_text = "Warehouse inventory for tangerine products."
    with Session(database_engine, expire_on_commit=False) as session:
        evidence = _add_evidence(session, workspace_id, source_id, [target_text, distractor_text])
        target, distractor = evidence
        embedded = embed_missing_evidence(
            session,
            engine=cpu_e5_engine,
            batch_size=2,
            evidence_ids=[target.id, distractor.id],
        )
        assert embedded.processed == 2
    with Session(database_engine) as session:
        built = build_bm25_index(session, workspace_id)
        assert built.document_count == 2

    with Session(database_engine) as session:
        result = search_hybrid(
            session,
            workspace_id,
            "apple return policy",
            top_k=5,
            candidate_count=10,
            rrf_k=60.0,
            engine=cpu_e5_engine,
        )
        assert result.complete
        assert result.failures == ()
        assert result.hits
        target_hits = [hit for hit in result.hits if hit.evidence_id == target.id]
        assert len(target_hits) == 1
        target_hit = target_hits[0]
        assert target_hit.channels
        assert target_hit.source_id == source_id
        assert target_hit.workspace_id == workspace_id
        assert target_hit.document_id is None
        assert target_hit.provenance["page"] == 1
        assert target_hit.dense_rank is not None
        assert target_hit.bm25_rank is not None

        filtered = search_hybrid(
            session,
            workspace_id,
            "apple return",
            top_k=1,
            candidate_count=10,
            source_id=source_id,
            document_id=target.document_id,
            engine=cpu_e5_engine,
        )
        assert filtered.complete


def test_arabic_bm25_normalization_handles_alef_diacritics_digits_and_prefixes() -> None:
    from atlas_rag.retrieval.bm25 import normalize_bm25_tokens
    from atlas_rag.retrieval.hybrid import expand_bilingual_bm25_query

    doc_tokens = set(
        normalize_bm25_tokens(
            tokenize_text("سياسة الإرجاع: خلال ١٤ يومًا، الشحن القياسي مجاني.")
        )
    )
    query_tokens = set(
        normalize_bm25_tokens(
            tokenize_text("ما مده ارجاع خلال 14 يوما للشحن المجاني؟")
        )
    )
    assert {"ارجاع", "14", "يوما", "شحن", "مجاني"}.issubset(doc_tokens)
    assert {"ارجاع", "14", "يوما", "شحن", "مجاني"}.issubset(query_tokens)

    expanded_ar = expand_bilingual_bm25_query("ما رسوم الشحن القياسي؟")
    assert "shipping" in expanded_ar
    assert "fee" in expanded_ar
    expanded_en = expand_bilingual_bm25_query("What is the return window?")
    assert "ارجاع" in expanded_en


def test_bilingual_expansion_skips_exact_business_ids_and_hybrid_prioritizes_id_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from atlas_rag.retrieval.contracts import EvidenceHit
    from atlas_rag.retrieval.hybrid import expand_bilingual_bm25_query

    id_query = "ما شركة الشحن للطلب ORD-1003؟"
    assert expand_bilingual_bm25_query(id_query) == id_query

    workspace_id = uuid4()
    policy_id = uuid4()
    excel_id = uuid4()
    source_policy = uuid4()
    source_excel = uuid4()
    doc_policy = uuid4()
    doc_excel = uuid4()

    policy_hit = EvidenceHit(
        evidence_id=policy_id,
        workspace_id=workspace_id,
        score=0.88,
        channel="dense",
        source_id=source_policy,
        document_id=doc_policy,
        content="سياسة الشحن القياسي والتوصيل للطلبات",
        provenance={"page": 1},
    )
    excel_hit = EvidenceHit(
        evidence_id=excel_id,
        workspace_id=workspace_id,
        score=9.5,
        channel="bm25",
        source_id=source_excel,
        document_id=doc_excel,
        content="order_id: ORD-1003 | carrier: FastShip Express | status: Shipped",
        provenance={"sheet": "Shipments", "row": 4},
    )

    monkeypatch.setattr(
        "atlas_rag.retrieval.hybrid.search_dense",
        lambda *args, **kwargs: [policy_hit],
    )
    monkeypatch.setattr(
        "atlas_rag.retrieval.hybrid.search_bm25",
        lambda *args, **kwargs: [
            EvidenceHit(
                evidence_id=policy_id,
                workspace_id=workspace_id,
                score=3.0,
                channel="bm25",
                source_id=source_policy,
                document_id=doc_policy,
                content="سياسة الشحن القياسي والتوصيل للطلبات",
                provenance={"page": 1},
            ),
            excel_hit,
        ],
    )

    result = search_hybrid(
        session=None,  # type: ignore[arg-type]
        workspace_id=workspace_id,
        query=id_query,
        top_k=2,
        candidate_count=10,
    )
    assert len(result.hits) == 2
    assert result.hits[0].evidence_id == excel_id
    assert "ORD-1003" in result.hits[0].content
