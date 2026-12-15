"""Unit and optional real PostgreSQL integration tests for local embeddings."""

from __future__ import annotations

import hashlib
import math
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings
from atlas_rag.db.models import Embedding, EvidenceItem, Source, Workspace
from atlas_rag.embeddings.engine import (
    EMBEDDING_DIMENSION,
    EmbeddingEngineError,
    EmbeddingModelLoadError,
    LoadedEmbeddingModel,
    LocalEmbeddingEngine,
    select_embedding_device,
)
from atlas_rag.embeddings.service import embed_missing_evidence


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        self.calls.append(list(texts))
        token_values = [sum(text.encode("utf-8")) % 251 + 1 for text in texts]
        input_ids = torch.tensor([[value, value + 1, value + 2] for value in token_values])
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


class FakeModel:
    config = SimpleNamespace(hidden_size=EMBEDDING_DIMENSION)

    def eval(self):
        return self

    def to(self, _device):
        return self

    def __call__(self, input_ids, **_kwargs):
        hidden = input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, EMBEDDING_DIMENSION)
        return SimpleNamespace(last_hidden_state=hidden)


def make_fake_engine(settings: Settings | None = None):
    tokenizer = FakeTokenizer()
    model = FakeModel()
    loaded = LoadedEmbeddingModel(tokenizer, model, torch, "cpu")
    calls: list[tuple[Settings, str | None]] = []

    def loader(current: Settings, device_override: str | None) -> LoadedEmbeddingModel:
        calls.append((current, device_override))
        return loaded

    return LocalEmbeddingEngine(settings or Settings(embedding_device="cpu"), loader=loader), tokenizer, calls


def test_passage_query_prefixes_dimensions_finiteness_and_l2_normalization() -> None:
    engine, tokenizer, _ = make_fake_engine()
    passage_vectors = engine.embed_passages(["Return policy 14 days", "سياسة الإرجاع ١٤ يومًا"], batch_size=2)
    query_vectors = engine.embed_queries(["return eligibility", "ما مدة الإرجاع؟"])

    assert tokenizer.calls[0] == [
        "passage: Return policy 14 days",
        "passage: سياسة الإرجاع ١٤ يومًا",
    ]
    assert tokenizer.calls[1] == ["query: return eligibility", "query: ما مدة الإرجاع؟"]
    for vector in [*passage_vectors, *query_vectors]:
        assert len(vector) == EMBEDDING_DIMENSION
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-5)
    assert engine.metadata["artifact_revision"] == Settings().embedding_model_revision
    assert engine.metadata["normalized"] is True


def test_empty_and_whitespace_only_inputs_do_not_load_model() -> None:
    engine, _, loader_calls = make_fake_engine()
    assert engine.embed_passages([]) == []
    with pytest.raises(ValueError, match="non-empty text"):
        engine.embed_passages(["valid", " \n "])
    assert loader_calls == []


def test_batches_are_bounded_and_preserve_order() -> None:
    engine, tokenizer, _ = make_fake_engine(Settings(embedding_device="cpu", embedding_batch_size=2))
    vectors = engine.embed_passages([f"evidence {number}" for number in range(5)])
    assert [len(batch) for batch in tokenizer.calls] == [2, 2, 1]
    assert len(vectors) == 5
    with pytest.raises(ValueError, match="batch_size"):
        engine.embed_passages(["one"], batch_size=33)


def test_device_selection_and_cpu_fallback() -> None:
    assert select_embedding_device("auto", cuda_available=False) == "cpu"
    assert select_embedding_device("auto", cuda_available=True) == "cuda"
    assert select_embedding_device("cpu", cuda_available=True) == "cpu"
    with pytest.raises(EmbeddingEngineError, match="CUDA was requested"):
        select_embedding_device("cuda", cuda_available=False)

    class FakeOOM(RuntimeError):
        pass

    class FakeCuda:
        OutOfMemoryError = FakeOOM

        def __init__(self) -> None:
            self.cache_cleared = False

        def empty_cache(self) -> None:
            self.cache_cleared = True

    class MovableModel:
        def __init__(self) -> None:
            self.devices: list[str] = []

        def to(self, device: str) -> None:
            self.devices.append(device)

    fake_torch = SimpleNamespace(cuda=FakeCuda())
    movable = MovableModel()
    settings = Settings(embedding_device="auto")
    engine = LocalEmbeddingEngine(settings, loader=lambda _settings, _override: None)  # type: ignore[arg-type]
    runtime = LoadedEmbeddingModel(FakeTokenizer(), movable, fake_torch, "cuda")
    engine._runtime = runtime
    engine._fallback_to_cpu(runtime, FakeOOM("CUDA out of memory"))
    assert engine.device == "cpu"
    assert movable.devices == ["cpu"]
    assert fake_torch.cuda.cache_cleared is True


def test_model_loading_failure_is_explicit_and_does_not_substitute() -> None:
    def fail_loader(settings: Settings, _device: str | None) -> LoadedEmbeddingModel:
        raise EmbeddingModelLoadError(
            f"Could not load {settings.embedding_model_id}@{settings.embedding_model_revision}."
        )

    engine = LocalEmbeddingEngine(Settings(embedding_device="cpu"), loader=fail_loader)
    with pytest.raises(EmbeddingModelLoadError, match="multilingual-e5-small"):
        engine.embed_passages(["evidence"])


def test_vector_output_shape_and_finiteness_are_validated() -> None:

    class NonFiniteModel(FakeModel):
        def __call__(self, input_ids, **_kwargs):
            hidden = torch.full((input_ids.shape[0], input_ids.shape[1], EMBEDDING_DIMENSION), float("nan"))
            return SimpleNamespace(last_hidden_state=hidden)

    engine, _, _ = make_fake_engine()
    engine._runtime = LoadedEmbeddingModel(FakeTokenizer(), NonFiniteModel(), torch, "cpu")
    with pytest.raises(EmbeddingEngineError, match="non-finite"):
        engine.embed_passages(["text"])


def test_cpu_only_settings_are_validated_and_versioned() -> None:
    settings = Settings(embedding_device="cpu", embedding_batch_size=4, embedding_max_sequence_length=384)
    engine, _, _ = make_fake_engine(settings)
    assert engine.settings.embedding_max_sequence_length == 384
    assert ":s384" in engine.model_revision
    with pytest.raises(ValueError):
        Settings(embedding_max_sequence_length=513)


@pytest.fixture(scope="module")
def cpu_e5_engine() -> LocalEmbeddingEngine:
    return LocalEmbeddingEngine(Settings(embedding_device="cpu", embedding_local_files_only=False))


@pytest.mark.skipif(
    os.environ.get("ATLAS_RUN_EMBEDDING_SMOKE") != "1",
    reason="Set ATLAS_RUN_EMBEDDING_SMOKE=1 to run pinned local E5 inference.",
)
def test_real_pinned_e5_model_inference_smoke(cpu_e5_engine: LocalEmbeddingEngine) -> None:
    arabic_passage = "\u064a\u0645\u0643\u0646 \u0637\u0644\u0628 \u0627\u0644\u0625\u0631\u062c\u0627\u0639 \u062e\u0644\u0627\u0644 \u0623\u0631\u0628\u0639\u0629 \u0639\u0634\u0631 \u064a\u0648\u0645\u064b\u0627."
    arabic_query = "\u0645\u0627 \u0645\u062f\u0629 \u0627\u0644\u0625\u0631\u062c\u0627\u0639\u061f"
    passages = ["A return is allowed within fourteen days.", arabic_passage]
    queries = ["How long is the return window?", arabic_query]

    passage_vectors = cpu_e5_engine.embed_passages(passages)
    query_vectors = cpu_e5_engine.embed_queries(queries)

    assert cpu_e5_engine.artifact_revision == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    assert cpu_e5_engine.device == "cpu"
    assert cpu_e5_engine.metadata["loaded_artifact_revision"] == cpu_e5_engine.artifact_revision
    assert len(passage_vectors) == 2 and all(len(vector) == EMBEDDING_DIMENSION for vector in passage_vectors)
    assert len(query_vectors) == 2 and all(len(vector) == EMBEDDING_DIMENSION for vector in query_vectors)
    for vector in [*passage_vectors, *query_vectors]:
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-4)


@pytest.fixture
def postgres_session():
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is not configured for embedding persistence integration tests")
    engine = create_engine(database_url, pool_pre_ping=True)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def test_pgvector_persistence_missing_retry_stale_revision_and_idempotency(
    postgres_session: Session,
    cpu_e5_engine: LocalEmbeddingEngine,
) -> None:
    workspace = Workspace(name="Embedding test", slug=f"embedding-{uuid4()}")
    postgres_session.add(workspace)
    postgres_session.flush()
    pdf_source = Source(workspace_id=workspace.id, source_type="pdf", name="pdf evidence")
    excel_source = Source(workspace_id=workspace.id, source_type="excel", name="excel evidence")
    postgres_session.add_all([pdf_source, excel_source])
    postgres_session.flush()
    pdf_content = "English PDF evidence about a fourteen day return policy."
    excel_content = "product_id: PROD-0001; name_ar: \u0633\u0645\u0627\u0639\u0627\u062a"
    items = [
        EvidenceItem(
            workspace_id=workspace.id,
            source_id=pdf_source.id,
            stable_key=f"embed-test-{uuid4()}",
            kind="pdf_chunk",
            content=pdf_content,
            provenance={"kind": "pdf", "page": 1},
            content_hash=hashlib.sha256(pdf_content.encode()).hexdigest(),
        ),
        EvidenceItem(
            workspace_id=workspace.id,
            source_id=excel_source.id,
            stable_key=f"embed-test-{uuid4()}",
            kind="excel_row",
            content=excel_content,
            structured_payload={"original_content": excel_content},
            provenance={"kind": "excel", "sheet": "Products", "row": 2, "cells": ["A2", "D2"]},
            content_hash=hashlib.sha256(excel_content.encode()).hexdigest(),
        ),
    ]
    postgres_session.add_all(items)
    postgres_session.flush()
    postgres_session.add(
        Embedding(
            evidence_id=items[0].id,
            model_id=cpu_e5_engine.model_id,
            model_revision="old-config-revision",
            dimension=384,
            normalized=True,
            vector=[1.0] + [0.0] * 383,
        )
    )
    postgres_session.commit()

    class RetryOnceThenRealE5:
        settings = cpu_e5_engine.settings
        model_id = cpu_e5_engine.model_id
        model_revision = cpu_e5_engine.model_revision

        def __init__(self) -> None:
            self.fail_once = True

        def embed_passages(self, texts, *, batch_size=None):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("simulated transient inference failure")
            return cpu_e5_engine.embed_passages(texts, batch_size=batch_size)

    provider = RetryOnceThenRealE5()
    item_ids = [item.id for item in items]
    with pytest.raises(RuntimeError, match="transient inference"):
        embed_missing_evidence(postgres_session, engine=provider, batch_size=1, evidence_ids=item_ids)
    assert postgres_session.scalar(
        select(func.count()).select_from(Embedding).where(
            Embedding.evidence_id.in_(item_ids),
            Embedding.model_revision == provider.model_revision,
        )
    ) == 0

    expected_vectors = dict(zip(
        [pdf_content, excel_content],
        cpu_e5_engine.embed_passages([pdf_content, excel_content]),
        strict=True,
    ))
    run = embed_missing_evidence(
        postgres_session,
        engine=provider,
        batch_size=1,
        evidence_ids=item_ids,
    )
    assert run.processed == 2 and run.batches == 2
    rows = postgres_session.scalars(
        select(Embedding).where(
            Embedding.evidence_id.in_(item_ids),
            Embedding.model_id == cpu_e5_engine.model_id,
            Embedding.model_revision == cpu_e5_engine.model_revision,
        )
    ).all()
    assert len(rows) == 2
    for row in rows:
        evidence = postgres_session.get(EvidenceItem, row.evidence_id)
        assert evidence is not None
        stored_vector = list(row.vector)
        expected = expected_vectors[evidence.content]
        assert row.dimension == 384 and row.normalized is True
        assert len(stored_vector) == 384
        assert all(math.isfinite(value) for value in stored_vector)
        assert math.isclose(math.sqrt(sum(value * value for value in stored_vector)), 1.0, abs_tol=1e-4)
        assert all(math.isclose(actual, wanted, abs_tol=1e-5) for actual, wanted in zip(stored_vector, expected, strict=True))
    assert postgres_session.scalar(
        select(func.count()).select_from(Embedding).where(
            Embedding.evidence_id == items[0].id,
            Embedding.model_revision == "old-config-revision",
        )
    ) == 1

    retry = embed_missing_evidence(
        postgres_session,
        engine=provider,
        batch_size=1,
        evidence_ids=item_ids,
    )
    assert retry.processed == 0 and retry.batches == 0

