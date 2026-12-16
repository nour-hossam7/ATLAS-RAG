"""Concrete adapters between bounded reasoning and existing retrieval/SQL/graph services."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.db.models import Entity, EvidenceItem
from atlas_rag.graph.service import KnowledgeGraphService
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.retrieval.bm25 import search_bm25
from atlas_rag.retrieval.dense import search_dense
from atlas_rag.retrieval.hybrid import search_hybrid
from atlas_rag.sql_gateway.contracts import SQLGenerationRequest
from atlas_rag.sql_gateway.gateway import SafeSQLGateway
from atlas_rag.ingestion.evidence import persist_evidence


def _retrieval_evidence(
    *,
    workspace_id: UUID,
    hits,
    channel: str,
) -> tuple[EvidenceRef, ...]:
    return tuple(
        EvidenceRef(
            evidence_id=hit.evidence_id,
            workspace_id=hit.workspace_id,
            source_id=hit.source_id,
            document_id=hit.document_id,
            kind="retrieval_text",
            text=hit.content,
            provenance=hit.provenance,
            score=hit.rrf_score if channel == "hybrid" else hit.score,
            channel=channel,
        )
        for hit in hits
    )


class ReasoningAdapters:
    def __init__(
        self,
        *,
        session: Session,
        workspace_id: UUID,
        source_id: UUID | None,
        graph_service: KnowledgeGraphService,
        sql_gateway: SafeSQLGateway,
        query_run_id: UUID | None = None,
    ) -> None:
        self.session = session
        self.workspace_id = workspace_id
        self.source_id = source_id
        self.graph_service = graph_service
        self.sql_gateway = sql_gateway
        self.query_run_id = query_run_id

    def dense(self, *, query: str, result_limit: int, **kwargs) -> tuple[EvidenceRef, ...]:
        hits = search_dense(
            self.session,
            self.workspace_id,
            query,
            top_k=result_limit,
        )
        return _retrieval_evidence(
            workspace_id=self.workspace_id,
            hits=hits,
            channel="dense",
        )

    def bm25(self, *, query: str, result_limit: int, **kwargs) -> tuple[EvidenceRef, ...]:
        hits = search_bm25(
            self.session,
            self.workspace_id,
            query,
            top_k=result_limit,
        )
        return _retrieval_evidence(
            workspace_id=self.workspace_id,
            hits=hits,
            channel="bm25",
        )

    def hybrid(self, *, query: str, result_limit: int, **kwargs) -> tuple[EvidenceRef, ...]:
        dependency_evidence = kwargs.get("dependency_evidence", ())
        identifiers = sorted(
            {
                identifier
                for item in dependency_evidence
                for value in (
                    item.text,
                    str(item.provenance.get("stable_record_key", "")),
                )
                for identifier in re.findall(r"\b(?:PROD|SUP|ORD|CUST)-\d{4,}\b", value, re.IGNORECASE)
            }
        )[:12]
        contextual_query = f"{query} {' '.join(identifiers)}" if identifiers else query
        result = search_hybrid(
            self.session,
            self.workspace_id,
            contextual_query,
            top_k=result_limit,
            allow_partial=False,
        )
        return _retrieval_evidence(
            workspace_id=self.workspace_id,
            hits=result.hits,
            channel="hybrid",
        )

    def graph(self, *, query: str, hop_depth: int, **kwargs) -> tuple[EvidenceRef, ...]:
        entities = self.session.scalars(
            select(Entity).where(Entity.workspace_id == self.workspace_id)
        ).all()
        query_terms = tuple(token for token in query.casefold().split() if len(token) >= 2)
        start = None
        for entity in sorted(entities, key=lambda item: item.canonical_name):
            searchable = f"{entity.canonical_name} {entity.business_id or ''}".casefold()
            if any(term in searchable for term in query_terms):
                start = entity
                break
        if start is None:
            return ()

        result = self.graph_service.traverse(
            self.session,
            workspace_id=self.workspace_id,
            start_entity_id=start.id,
            max_depth=hop_depth,
        )
        evidence_ids = {
            evidence_id
            for edge in result.edges
            for evidence_id in edge.evidence_ids
        }
        evidence_rows = self.session.scalars(
            select(EvidenceItem).where(
                EvidenceItem.id.in_(evidence_ids),
                EvidenceItem.workspace_id == self.workspace_id,
            )
        ).all()
        return tuple(
            EvidenceRef(
                evidence_id=row.id,
                workspace_id=row.workspace_id,
                source_id=row.source_id,
                document_id=row.document_id,
                kind="graph",
                text=row.content,
                provenance=row.provenance,
                channel="graph",
            )
            for row in evidence_rows
        )

    def text_to_sql(self, *, query: str, result_limit: int, **kwargs) -> tuple[EvidenceRef, ...]:
        if self.source_id is None:
            raise ValueError("sql_source_not_configured")
        generated = self.sql_gateway.generate(
            SQLGenerationRequest(question=query)
        )
        result = self.sql_gateway.execute(
            generated,
            workspace_id=self.workspace_id,
            source_id=self.source_id,
            query_run_id=self.query_run_id,
        )
        executed_tables = tuple(
            table
            for table in result.trace["tables"].split(",")
            if table
        )
        if len(executed_tables) != 1:
            raise ValueError("Multi-hop SQL evidence requires exactly one executed table.")
        chunks = self.sql_gateway.to_evidence(result, table=executed_tables[0])
        persist_evidence(self.session, self.workspace_id, chunks)
        dataset_path = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "v1.0.0" / "dataset.json"
        if dataset_path.is_file():
            self.graph_service.build_from_synthetic_dataset(
                self.session,
                workspace_id=self.workspace_id,
                dataset_path=dataset_path,
            )
        chunk_by_id = {chunk.evidence_id: chunk for chunk in chunks}
        rows = self.session.scalars(
            select(EvidenceItem).where(
                EvidenceItem.workspace_id == self.workspace_id,
                EvidenceItem.id.in_(chunk_by_id),
            )
        ).all()
        evidence = []
        for row in rows:
            chunk = chunk_by_id[row.id]
            evidence.append(
                EvidenceRef(
                    evidence_id=row.id,
                    workspace_id=row.workspace_id,
                    source_id=row.source_id,
                    document_id=row.document_id,
                    kind="sql_record",
                    text=row.content,
                    provenance=row.provenance,
                    channel="sql",
                )
            )
        return tuple(evidence[:result_limit])
