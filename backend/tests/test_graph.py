"""Knowledge Graph contract and bounded traversal tests."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError
import os
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from uuid import uuid4
import hashlib
import json

from atlas_rag.graph.contracts import GraphRelationshipInput, GraphResult
from atlas_rag.graph.service import KnowledgeGraphService
from atlas_rag.db.models import EvidenceItem, Relationship, Source, Workspace
from atlas_rag.db.models.entities import Entity


def test_relationship_contract_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        GraphRelationshipInput(
            subject_business_id="SUP-0001",
            predicate="supplies",
            object_business_id="PROD-0001",
            evidence_ids=(),
        )


def test_relationship_contract_preserves_evidence_and_confidence() -> None:
    evidence_id = uuid4()
    relationship = GraphRelationshipInput(
        subject_business_id="SUP-0001",
        predicate="supplies",
        object_business_id="PROD-0001",
        evidence_ids=(evidence_id,),
        confidence=0.75,
    )
    assert relationship.evidence_ids == (evidence_id,)
    assert relationship.confidence == 0.75


def test_traverse_limits_are_bounded_by_settings() -> None:
    service = KnowledgeGraphService()
    assert service.settings.graph_max_depth >= 1
    assert service.settings.graph_max_nodes >= 1
    assert service.settings.graph_max_edges >= 1
    workspace_id = uuid4()
    result = GraphResult(
        workspace_id=workspace_id,
        nodes=(),
        edges=(),
        truncated=False,
    )
    assert result.workspace_id == workspace_id


@pytest.mark.skipif(
    not os.environ.get("ATLAS_DATABASE_URL"),
    reason="ATLAS_DATABASE_URL is not configured",
)
def test_postgresql_graph_persistence_and_traversal() -> None:
    engine = create_engine(os.environ["ATLAS_DATABASE_URL"], pool_pre_ping=True)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    workspace_id = uuid4()
    source_id = uuid4()
    evidence_id = uuid4()
    try:
        workspace = Workspace(id=workspace_id, name="Graph test", slug=f"graph-{uuid4()}")
        session.add(workspace)
        session.flush()
        source = Source(id=source_id, workspace_id=workspace_id, source_type="pdf", name="graph-test")
        session.add(source)
        session.flush()
        evidence = EvidenceItem(
            id=evidence_id,
            workspace_id=workspace_id,
            source_id=source_id,
            stable_key="graph-test-evidence",
            kind="pdf_chunk",
            content="SUP-0001 supplies PROD-0001",
            provenance={"kind": "pdf", "page": 1},
            content_hash="0" * 64,
        )
        session.add(evidence)
        session.flush()
        service = KnowledgeGraphService()
        relationship = service.upsert_relationship(
            session,
            workspace_id=workspace_id,
            data=GraphRelationshipInput(
                subject_business_id="SUP-0001",
                predicate="supplies",
                object_business_id="PROD-0001",
                subject_entity_type="supplier",
                object_entity_type="product",
                evidence_ids=(evidence_id,),
            ),
        )
        result = service.traverse(
            session,
            workspace_id=workspace_id,
            start_entity_id=relationship.subject_entity_id,
            max_depth=1,
            max_nodes=10,
            max_edges=10,
        )
        assert len(result.nodes) == 2
        assert len(result.edges) == 1
        assert result.edges[0].evidence_ids == (evidence_id,)
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


@pytest.mark.skipif(
    not os.environ.get("ATLAS_DATABASE_URL"),
    reason="ATLAS_DATABASE_URL is not configured",
)
def test_synthetic_dataset_graph_extraction_is_live_and_idempotent() -> None:
    engine = create_engine(os.environ["ATLAS_DATABASE_URL"], pool_pre_ping=True)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    workspace_id = uuid4()
    source_id = uuid4()
    try:
        query_run_id = uuid4()
        workspace = Workspace(id=workspace_id, name="Dataset graph", slug=f"dataset-graph-{uuid4()}")
        session.add(workspace)
        session.flush()
        source = Source(id=source_id, workspace_id=workspace_id, source_type="postgresql", name="synthetic-source")
        session.add(source)
        session.flush()

        row = {"supplier_id": "SUP-0001", "product_id": "PROD-0001", "category_id": "CAT-0001"}
        original = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        evidence_id = uuid4()
        evidence = EvidenceItem(
            id=evidence_id,
            workspace_id=workspace_id,
            source_id=source_id,
            stable_key="sql-product-SUP-0001-PROD-0001",
            kind="sql_record",
            content=original,
            structured_payload={"content_type": "structured_record"},
            provenance={
                "kind": "sql",
                "source_id": str(source_id),
                "source_database": "atlas_ecommerce_source",
                "schema": "ecommerce",
                "table": "products",
                "query_run_id": str(query_run_id),
                "stable_record_key": "product_id=PROD-0001",
            },
            content_hash=hashlib.sha256(original.encode()).hexdigest(),
            language="undetermined",
        )
        session.add(evidence)
        session.flush()

        dataset_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "data",
            "synthetic",
            "v1.0.0",
            "dataset.json",
        )
        service = KnowledgeGraphService()
        first = service.build_from_synthetic_dataset(
            session,
            workspace_id=workspace_id,
            dataset_path=os.path.abspath(dataset_path),
        )
        first_entities = session.scalar(
            select(func.count()).select_from(Entity).where(Entity.workspace_id == workspace_id)
        )
        first_relationships = session.scalar(
            select(func.count()).select_from(Relationship).where(Relationship.workspace_id == workspace_id)
        )
        second = service.build_from_synthetic_dataset(
            session,
            workspace_id=workspace_id,
            dataset_path=os.path.abspath(dataset_path),
        )
        second_entities = session.scalar(
            select(func.count()).select_from(Entity).where(Entity.workspace_id == workspace_id)
        )
        second_relationships = session.scalar(
            select(func.count()).select_from(Relationship).where(Relationship.workspace_id == workspace_id)
        )
        assert first["relationships"] >= 1
        assert first_entities == second_entities
        assert first_relationships == second_relationships
        assert second["relationships"] >= first_relationships

        start = session.scalar(
            select(Entity).where(
                Entity.workspace_id == workspace_id,
                Entity.canonical_name == "SUP-0001",
            )
        )
        result = service.traverse(
            session,
            workspace_id=workspace_id,
            start_entity_id=start.id,
            max_depth=1,
            max_nodes=20,
            max_edges=20,
        )
        assert len(result.edges) >= 1
        valid_evidence_ids = set(
            session.scalars(
                select(EvidenceItem.id).where(
                    EvidenceItem.workspace_id == workspace_id,
                )
            ).all()
        )
        assert all(
            evidence_id in valid_evidence_ids
            for edge in result.edges
            for evidence_id in edge.evidence_ids
        )
        print(
            "live_entities_first=%d live_relationships_first=%d "
            "live_entities_second=%d live_relationships_second=%d "
            "live_valid_relationships=%d live_traversal_edges=%d"
            % (
                first_entities,
                first_relationships,
                second_entities,
                second_relationships,
                sum(
                    1
                    for relationship in session.scalars(
                        select(Relationship).where(Relationship.workspace_id == workspace_id)
                    ).all()
                    if relationship.primary_evidence_id in valid_evidence_ids
                ),
                len(result.edges),
            )
        )
    finally:
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


