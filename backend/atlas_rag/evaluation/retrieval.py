"""Measure labeled retrieval quality over persisted ATLAS evidence."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.core.config import get_settings
from atlas_rag.db.models import EvaluationCase, EvaluationRun, EvidenceItem, Source
from atlas_rag.db.session import get_engine
from atlas_rag.retrieval.bm25 import search_bm25
from atlas_rag.retrieval.dense import search_dense
from atlas_rag.retrieval.hybrid import search_hybrid

METHODS = ("dense", "bm25", "hybrid")
DEFAULT_KS = (1, 3, 5, 10)
DATASET_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "v1.0.0"


def _resolve_expected_label(label: str, rows: list[tuple[EvidenceItem, str]]) -> UUID | None:
    parts = label.split("-")
    if label.startswith("EV-PDF-") and len(parts) >= 6:
        policy = "-".join(parts[2:-2])
        language, section = parts[-2], parts[-1]
        candidates = [
            row for row, source_name in rows
            if row.kind == "pdf_chunk"
            and policy.casefold() in source_name.casefold()
            and f"_{language.casefold()}.pdf" in source_name.casefold()
            and re.search(rf"(?<![A-Za-z0-9]){re.escape(section)}(?![A-Za-z0-9])", row.content, re.IGNORECASE)
        ]
        return min((row.id for row in candidates), key=str) if candidates else None
    if label.startswith("EV-XLSX-") and len(parts) >= 4:
        sheet_key = parts[2]
        business_key = "-".join(parts[3:])
        sales_identity = re.fullmatch(r"(PROD-\d{4,})-(\d{4}-\d{2})", business_key, re.IGNORECASE)
        candidates = [
            row for row, _ in rows
            if row.kind == "excel_row"
            and sheet_key
            in str(row.provenance.get("sheet", "")).upper().replace(" ", "-").split("-")
            and (
                business_key.casefold() in row.content.casefold()
                or (
                    sheet_key == "SALES"
                    and sales_identity is not None
                    and sales_identity.group(1).casefold() in row.content.casefold()
                    and sales_identity.group(2).casefold() in row.content.casefold()
                )
            )
        ]
        return min((row.id for row in candidates), key=str) if candidates else None
    if label.startswith("EV-SQL-") and len(parts) >= 4:
        table = parts[2].casefold()
        key = "-".join(parts[3:])
        candidates = [
            row for row, _ in rows
            if row.kind == "sql_record"
            and str(row.provenance.get("table", "")).casefold() == table
            and key.casefold() in str(row.provenance.get("stable_record_key", "")).casefold()
        ]
        return min((row.id for row in candidates), key=str) if candidates else None
    return None


def _metrics(ranked: list[UUID], relevant: set[UUID], ks: tuple[int, ...]) -> dict[str, Any]:
    positions = {evidence_id: rank for rank, evidence_id in enumerate(ranked, start=1)}
    first_rank = min((positions[item] for item in relevant if item in positions), default=None)
    result: dict[str, Any] = {
        "recall_at_k": {},
        "mrr": 1.0 / first_rank if first_rank is not None else 0.0,
        "ndcg_at_k": {},
    }
    for k in ks:
        found = sum(1 for item in relevant if positions.get(item, k + 1) <= k)
        result["recall_at_k"][str(k)] = found / len(relevant) if relevant else 0.0
        dcg = sum(1.0 / math.log2(position + 1) for item, position in positions.items() if item in relevant and position <= k)
        ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
        result["ndcg_at_k"][str(k)] = dcg / ideal if ideal else 0.0
    return result


def run_retrieval_evaluation(
    session: Session,
    *,
    workspace_id: UUID,
    ks: tuple[int, ...] = DEFAULT_KS,
    cases_path: Path = DATASET_DIR / "evaluation_cases.json",
) -> dict[str, Any]:
    if not ks or any(k < 1 or k > 100 for k in ks) or tuple(sorted(set(ks))) != ks:
        raise ValueError("K values must be unique, sorted integers between 1 and 100.")
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    dataset_version = payload["dataset_version"]
    evidence_rows = session.execute(
        select(EvidenceItem, Source.name)
        .join(Source, Source.id == EvidenceItem.source_id)
        .where(EvidenceItem.workspace_id == workspace_id)
        .order_by(EvidenceItem.id)
    ).all()
    label_rows = [(row, name) for row, name in evidence_rows]
    settings = get_settings()
    report: dict[str, Any] = {
        "dataset_version": dataset_version,
        "workspace_id": str(workspace_id),
        "k_values": list(ks),
        "configuration": {
            "embedding_model_id": settings.embedding_model_id,
            "embedding_model_revision": settings.embedding_model_revision,
            "bm25_k1": settings.bm25_k1,
            "bm25_b": settings.bm25_b,
            "rrf_k": settings.rrf_k,
            "hybrid_candidate_count": settings.hybrid_candidate_count,
        },
        "methods": {},
        "unsupported_cases": [],
    }
    top_k = max(ks)
    for method in METHODS:
        case_results: list[dict[str, Any]] = []
        for case in cases:
            labels = case.get("expected_evidence_ids", [])
            if not labels:
                if not any(
                    item["case_id"] == case["case_id"]
                    for item in report["unsupported_cases"]
                ):
                    report["unsupported_cases"].append(
                        {"case_id": case["case_id"], "reason": "no_relevance_labels"}
                    )
                continue
            resolved = {label: _resolve_expected_label(label, label_rows) for label in labels}
            missing = [label for label, value in resolved.items() if value is None]
            evidence_ids = {value for value in resolved.values() if value is not None}
            case_key = f"{dataset_version}:{case['case_id']}"
            eval_case = session.scalar(
                select(EvaluationCase).where(
                    EvaluationCase.suite_version == dataset_version,
                    EvaluationCase.case_key == case_key,
                )
            )
            if eval_case is None:
                eval_case = EvaluationCase(
                    workspace_id=workspace_id,
                    suite_version=dataset_version,
                    case_key=case_key,
                    question=case["question"],
                    expected_answer=case.get("reference_answer"),
                    expected_evidence_ids=labels,
                    constraints={"category": case.get("category"), "tags": case.get("tags", [])},
                )
                session.add(eval_case)
                session.flush()
            if missing:
                run = EvaluationRun(
                    evaluation_case_id=eval_case.id,
                    status="failed",
                    configuration={"method": method, "k_values": list(ks), "dataset_version": dataset_version},
                    result={"status": "unsupported", "missing_labels": missing},
                )
                session.add(run)
                case_results.append({"case_id": case["case_id"], "status": "unsupported", "missing_labels": missing})
                if not any(item["case_id"] == case["case_id"] for item in report["unsupported_cases"]):
                    report["unsupported_cases"].append({"case_id": case["case_id"], "reason": "expected_labels_unresolved", "missing_labels": missing})
                continue
            try:
                if method == "dense":
                    hits = search_dense(session, workspace_id, case["question"], top_k=top_k)
                    ranked = [hit.evidence_id for hit in hits]
                elif method == "bm25":
                    hits = search_bm25(session, workspace_id, case["question"], top_k=top_k)
                    ranked = [hit.evidence_id for hit in hits]
                else:
                    hits = search_hybrid(session, workspace_id, case["question"], top_k=top_k, allow_partial=True)
                    ranked = [hit.evidence_id for hit in hits.hits]
                scores = _metrics(ranked, evidence_ids, ks)
                result = {
                    "status": "evaluated",
                    "case_id": case["case_id"],
                    "category": case.get("category"),
                    "question_language": case.get("question_language"),
                    "resolved_expected_ids": [str(value) for value in sorted(evidence_ids, key=str)],
                    "ranked_evidence_ids": [str(value) for value in ranked],
                    **scores,
                }
                case_results.append(result)
                session.add(
                    EvaluationRun(
                        evaluation_case_id=eval_case.id,
                        status="completed",
                        configuration={"method": method, "k_values": list(ks), "dataset_version": dataset_version},
                        result=result,
                    )
                )
            except Exception as error:
                failure = {"case_id": case["case_id"], "status": "failed", "error_code": type(error).__name__}
                case_results.append(failure)
                session.add(
                    EvaluationRun(
                        evaluation_case_id=eval_case.id,
                        status="failed",
                        configuration={"method": method, "k_values": list(ks), "dataset_version": dataset_version},
                        result=failure,
                    )
                )
        evaluated = [item for item in case_results if item.get("status") == "evaluated"]
        report["methods"][method] = {
            "evaluated_cases": len(evaluated),
            "unsupported_or_failed_cases": len(case_results) - len(evaluated),
            "recall_at_k": {
                str(k): mean(item["recall_at_k"][str(k)] for item in evaluated) if evaluated else None
                for k in ks
            },
            "mrr": mean(item["mrr"] for item in evaluated) if evaluated else None,
            "ndcg_at_k": {
                str(k): mean(item["ndcg_at_k"][str(k)] for item in evaluated) if evaluated else None
                for k in ks
            },
            "cases": case_results,
        }
    report["unsupported_cases"].sort(key=lambda item: item["case_id"])
    session.commit()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", required=True, type=UUID)
    parser.add_argument("--k", default="1,3,5,10")
    args = parser.parse_args()
    ks = tuple(sorted({int(item) for item in args.k.split(",")}))
    from sqlalchemy.orm import Session as ORMSession

    engine = get_engine()
    with ORMSession(engine) as session:
        result = run_retrieval_evaluation(session, workspace_id=args.workspace_id, ks=ks)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
