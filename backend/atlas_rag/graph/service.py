"""NetworkX traversal and PostgreSQL graph persistence."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from uuid import uuid4

import networkx as nx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.db.models import Entity, EvidenceItem, Relationship, RelationshipEvidence
from atlas_rag.graph.contracts import (
    GraphEdge,
    GraphNode,
    GraphRelationshipInput,
    GraphResult,
)


class GraphError(RuntimeError):
    pass


class GraphEvidenceError(GraphError):
    pass


class KnowledgeGraphService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def build_from_synthetic_dataset(
        self,
        session: Session,
        *,
        workspace_id,
        dataset_path: str | Path,
    ) -> dict[str, int]:
        """Build deterministic relationships from synthetic source records.

        Relationships are limited to explicit foreign-key/business links in the dataset.
        """
        dataset_path = Path(dataset_path).resolve()
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        records = dataset.get("records", {})
        evidence_rows = session.scalars(
            select(EvidenceItem).where(
                EvidenceItem.workspace_id == workspace_id,
                EvidenceItem.kind == "sql_record",
            )
        ).all()
        evidence_by_table: dict[str, list[EvidenceItem]] = {}
        for evidence in evidence_rows:
            if not isinstance(evidence.provenance, dict):
                continue
            table = evidence.provenance.get("table")
            if isinstance(table, str):
                evidence_by_table.setdefault(table, []).append(evidence)

        def matching_evidence(table: str, required_fields: dict[str, str]) -> EvidenceItem | None:
            for evidence in evidence_by_table.get(table, []):
                try:
                    row = json.loads(evidence.content)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(row, dict) and all(
                    str(row.get(field)) == str(value)
                    for field, value in required_fields.items()
                ):
                    return evidence
            return None

        relationship_specs: list[
            tuple[str, str, str, str, str, str, dict[str, str]]
        ] = []
        for product in records.get("products", []):
            relationship_specs.append(
                ("supplier", product["supplier_id"], "supplies", "product", product["product_id"],
                 "products", {"supplier_id": product["supplier_id"], "product_id": product["product_id"]})
            )
            relationship_specs.append(
                ("product", product["product_id"], "category_of", "category", product["category_id"],
                 "products", {"product_id": product["product_id"], "category_id": product["category_id"]})
            )
        for order in records.get("orders", []):
            relationship_specs.append(
                ("customer", order["customer_id"], "placed", "order", order["order_id"],
                 "orders", {"customer_id": order["customer_id"], "order_id": order["order_id"]})
            )
        for item in records.get("order_items", []):
            relationship_specs.append(
                ("order", item["order_id"], "contains", "product", item["product_id"],
                 "order_items", {"order_id": item["order_id"], "product_id": item["product_id"]})
            )
        for inventory in records.get("inventory", []):
            relationship_specs.append(
                ("product", inventory["product_id"], "has_inventory", "inventory", inventory["product_id"],
                 "inventory", {"product_id": inventory["product_id"]})
            )

        counts = {"entities": 0, "relationships": 0, "evidence_links": 0}
        before_entities = session.scalar(
            select(func.count(Entity.id)).where(Entity.workspace_id == workspace_id)
        ) or 0
        before_relationships = session.scalar(
            select(func.count(Relationship.id)).where(Relationship.workspace_id == workspace_id)
        ) or 0

        for subject_type, subject_id, predicate, object_type, object_id, table, required_fields in relationship_specs:
            evidence = matching_evidence(table, required_fields)
            if evidence is None:
                continue
            try:
                relationship = self.upsert_relationship(
                    session,
                    workspace_id=workspace_id,
                    data=GraphRelationshipInput(
                        subject_business_id=subject_id,
                        predicate=predicate,
                        object_business_id=object_id,
                        subject_entity_type=subject_type,
                        object_entity_type=object_type,
                        evidence_ids=(evidence.id,),
                        confidence=1.0,
                    ),
                )
            except GraphEvidenceError:
                continue
            counts["evidence_links"] += 1

        after_entities = session.scalar(
            select(func.count(Entity.id)).where(Entity.workspace_id == workspace_id)
        ) or 0
        after_relationships = session.scalar(
            select(func.count(Relationship.id)).where(Relationship.workspace_id == workspace_id)
        ) or 0
        counts["entities"] = after_entities
        counts["relationships"] = after_relationships
        session.commit()
        return counts

    def _get_or_create_entity(
        self,
        session: Session,
        *,
        workspace_id,
        entity_type: str,
        canonical_name: str,
        business_id: str | None,
    ) -> Entity:
        statement = select(Entity).where(
            Entity.workspace_id == workspace_id,
            Entity.entity_type == entity_type,
            Entity.canonical_name == canonical_name,
        )
        entity = session.scalar(statement)
        if entity is not None:
            if business_id is not None and entity.business_id not in (None, business_id):
                raise GraphError("Entity identity conflicts with an existing business ID.")
            if business_id is not None:
                entity.business_id = business_id
            return entity
        entity = Entity(
            id=uuid4(),
            workspace_id=workspace_id,
            entity_type=entity_type,
            canonical_name=canonical_name,
            business_id=business_id,
        )
        session.add(entity)
        session.flush()
        return entity

    def upsert_relationship(
        self,
        session: Session,
        *,
        workspace_id,
        data: GraphRelationshipInput,
    ) -> Relationship:
        evidence_ids = set(data.evidence_ids)
        evidence = session.scalars(
            select(EvidenceItem).where(
                EvidenceItem.id.in_(evidence_ids),
                EvidenceItem.workspace_id == workspace_id,
            )
        ).all()
        if len(evidence) != len(evidence_ids):
            raise GraphEvidenceError("Relationship references missing or cross-workspace evidence.")

        subject = self._get_or_create_entity(
            session,
            workspace_id=workspace_id,
            entity_type=data.subject_entity_type,
            canonical_name=data.subject_business_id,
            business_id=data.subject_business_id,
        )
        object_entity = self._get_or_create_entity(
            session,
            workspace_id=workspace_id,
            entity_type=data.object_entity_type,
            canonical_name=data.object_business_id,
            business_id=data.object_business_id,
        )
        existing = session.scalar(
            select(Relationship).where(
                Relationship.workspace_id == workspace_id,
                Relationship.subject_entity_id == subject.id,
                Relationship.object_entity_id == object_entity.id,
                Relationship.predicate == data.predicate,
            )
        )
        if existing is None:
            relationship = Relationship(
                id=uuid4(),
                workspace_id=workspace_id,
                subject_entity_id=subject.id,
                object_entity_id=object_entity.id,
                predicate=data.predicate,
                extraction_method="deterministic",
                confidence=data.confidence,
                primary_evidence_id=next(iter(sorted(evidence_ids))),
                attributes={},
            )
            session.add(relationship)
            session.flush()
        else:
            relationship = existing
            relationship.confidence = max(relationship.confidence, data.confidence)
            relationship.primary_evidence_id = relationship.primary_evidence_id

        existing_ids = set(
            session.scalars(
                select(RelationshipEvidence.evidence_id).where(
                    RelationshipEvidence.relationship_id == relationship.id
                )
            ).all()
        )
        for evidence_id in evidence_ids - existing_ids:
            session.add(
                RelationshipEvidence(
                    relationship_id=relationship.id,
                    evidence_id=evidence_id,
                )
            )
        return relationship

    def traverse(
        self,
        session: Session,
        *,
        workspace_id,
        start_entity_id,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> GraphResult:
        depth_limit = self.settings.graph_max_depth if max_depth is None else max_depth
        node_limit = self.settings.graph_max_nodes if max_nodes is None else max_nodes
        edge_limit = self.settings.graph_max_edges if max_edges is None else max_edges
        depth_limit = min(depth_limit, self.settings.graph_max_depth)
        node_limit = min(node_limit, self.settings.graph_max_nodes)
        edge_limit = min(edge_limit, self.settings.graph_max_edges)

        start = session.scalar(
            select(Entity).where(Entity.id == start_entity_id, Entity.workspace_id == workspace_id)
        )
        if start is None:
            raise GraphError("Start entity does not exist in this workspace.")

        relationships = session.scalars(
            select(Relationship).where(Relationship.workspace_id == workspace_id)
        ).all()
        graph = nx.Graph()
        for relationship in relationships:
            evidence_ids = set(
                session.scalars(
                    select(RelationshipEvidence.evidence_id).where(
                        RelationshipEvidence.relationship_id == relationship.id
                    )
                ).all()
            )
            evidence_ids.add(relationship.primary_evidence_id)
            evidence_ids = {
                evidence_id
                for evidence_id in evidence_ids
                if session.scalar(
                    select(EvidenceItem.id).where(
                        EvidenceItem.id == evidence_id,
                        EvidenceItem.workspace_id == workspace_id,
                    )
                )
                is not None
            }
            if evidence_ids:
                graph.add_edge(
                    relationship.subject_entity_id,
                    relationship.object_entity_id,
                    relationship_id=relationship.id,
                    predicate=relationship.predicate,
                    confidence=relationship.confidence,
                    evidence_ids=tuple(sorted(evidence_ids)),
                )

        if start.id not in graph:
            graph.add_node(start.id)

        depths = nx.single_source_shortest_path_length(graph, start.id, cutoff=depth_limit)
        ordered_ids = sorted(depths, key=lambda entity_id: (depths[entity_id], str(entity_id)))[:node_limit]
        truncated = len(depths) > len(ordered_ids)
        entity_rows = session.scalars(
            select(Entity).where(
                Entity.id.in_(ordered_ids),
                Entity.workspace_id == workspace_id,
            )
        ).all()
        entity_by_id = {entity.id: entity for entity in entity_rows}
        nodes = tuple(
            GraphNode(
                entity_id=entity_id,
                entity_type=entity_by_id[entity_id].entity_type,
                canonical_name=entity_by_id[entity_id].canonical_name,
                business_id=entity_by_id[entity_id].business_id,
                depth=depths[entity_id],
            )
            for entity_id in ordered_ids
            if entity_id in entity_by_id
        )

        edges: list[GraphEdge] = []
        for subject_id, object_id, attributes in graph.edges(data=True):
            if subject_id not in ordered_ids or object_id not in ordered_ids:
                continue
            if len(edges) >= edge_limit:
                truncated = True
                break
            evidence_ids = tuple(sorted(attributes["evidence_ids"]))
            edges.append(
                GraphEdge(
                    relationship_id=attributes["relationship_id"],
                    subject_entity_id=subject_id,
                    object_entity_id=object_id,
                    predicate=attributes["predicate"],
                    confidence=attributes["confidence"],
                    evidence_ids=evidence_ids,
                )
            )
        edges.sort(
            key=lambda edge: (
                str(edge.subject_entity_id),
                str(edge.object_entity_id),
                edge.predicate,
                str(edge.relationship_id),
            )
        )
        return GraphResult(
            workspace_id=workspace_id,
            nodes=nodes,
            edges=tuple(edges),
            truncated=truncated,
        )
