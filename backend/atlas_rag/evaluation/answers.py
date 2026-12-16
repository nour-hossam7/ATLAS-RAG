"""Evaluate persisted answer and citation runs against the synthetic cases."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from atlas_rag.citations.validator import CitationValidationError, validate_citations_detailed
from atlas_rag.core.config import get_settings
from atlas_rag.db.models import Citation as CitationRow
from atlas_rag.db.models import EvidenceItem, Message, QueryRun, QueryStep, Source
from atlas_rag.db.session import get_engine
from atlas_rag.generation.contracts import Citation, GroundedAnswer
from atlas_rag.reasoning.contracts import EvidenceRef
from atlas_rag.evaluation.retrieval import DATASET_DIR, _resolve_expected_label

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _normalized(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).translate(ARABIC_DIGITS).casefold()
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = re.sub(r"(?<=\d)[,\u066c](?=\d{3}(?:\D|$))", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _fact_appears(value: Any, text: str) -> bool:
    if value is None:
        return False
    normalized_text = _normalized(text)
    if isinstance(value, bool):
        if value:
            if re.search(r"\bnot\s+(?:intentional(?:ly)?|deliberate(?:ly)?|explicit(?:ly)?)\b", normalized_text):
                return False
            return re.search(
                r"\b(?:true|yes|intentional(?:ly)?|deliberate(?:ly)?|explicit(?:ly)?)\b",
                normalized_text,
            ) is not None
        return re.search(
            r"\b(?:false|no|unintentional|accidental(?:ly)?|not\s+(?:intentional(?:ly)?|deliberate(?:ly)?|explicit(?:ly)?))\b",
            normalized_text,
        ) is not None
    if isinstance(value, (int, float)):
        token = str(value)
        return re.search(rf"(?<!\w){re.escape(token)}(?!\w)", normalized_text) is not None
    expected = _normalized(str(value))
    if not expected:
        return False
    if expected in normalized_text:
        return True
    words = re.findall(r"[\w]+", expected, re.UNICODE)
    text_words = set(re.findall(r"[\w]+", normalized_text, re.UNICODE))
    return bool(words) and all(word in text_words for word in words)


def _answer_literals(answer: str) -> tuple[str, ...]:
    normalized_answer = answer.translate(ARABIC_DIGITS)
    return tuple(
        re.findall(
            r"\b(?:PROD|SUP|ORD|CUST|RET|OI)-\d{4,}(?:-\d{2})?\b|(?<!\w)\d{1,3}(?:[,\u066c]\d{3})+|(?<!\w)\d+(?!\w)",
            normalized_answer,
            re.IGNORECASE,
        )
    )


def _case_run_key(question: str) -> str:
    return _normalized(question)


def run_answer_evaluation(
    session: Session,
    *,
    workspace_id: UUID,
    cases_path: Path = DATASET_DIR / "evaluation_cases.json",
) -> dict[str, Any]:
    """Recheck persisted answer/citation runs without issuing model or SQL queries."""
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    evidence_rows = session.execute(
        select(EvidenceItem, Source.name)
        .join(Source, Source.id == EvidenceItem.source_id)
        .where(EvidenceItem.workspace_id == workspace_id)
        .order_by(EvidenceItem.id)
    ).all()
    label_rows = [(item, source_name) for item, source_name in evidence_rows]
    runs = session.scalars(
        select(QueryRun)
        .where(QueryRun.workspace_id == workspace_id)
        .order_by(QueryRun.created_at.desc(), QueryRun.id.desc())
    ).all()
    run_by_question: dict[str, QueryRun] = {}
    for run in runs:
        run_by_question.setdefault(_case_run_key(run.question), run)

    case_results: list[dict[str, Any]] = []
    for case in cases:
        run = run_by_question.get(_case_run_key(case["question"]))
        if run is None or run.answer_status not in {"supported", "partially_supported", "insufficient", "conflicting"}:
            case_results.append({"case_id": case["case_id"], "status": "not_run"})
            continue

        context_step = session.scalar(
            select(QueryStep)
            .where(
                QueryStep.query_run_id == run.id,
                QueryStep.stage == "context_assembly",
            )
            .order_by(QueryStep.sequence.desc())
            .limit(1)
        )
        supplied_ids = {
            UUID(str(value))
            for value in (context_step.metadata_json.get("evidence_ids", []) if context_step else [])
            if _is_uuid(str(value))
        }
        supplied_rows = {
            item.id: item
            for item, _ in evidence_rows
            if item.id in supplied_ids
        }
        supplied = tuple(
            EvidenceRef(
                evidence_id=item.id,
                workspace_id=item.workspace_id,
                source_id=item.source_id,
                document_id=item.document_id,
                kind=("sql_record" if item.kind == "sql_record" else "retrieval_text"),
                text=item.content,
                provenance=item.provenance,
            )
            for item in supplied_rows.values()
        )
        assistant_message = session.scalar(
            select(Message)
            .where(Message.query_run_id == run.id, Message.role == "assistant")
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(1)
        )
        citation_rows = (
            session.scalars(
                select(CitationRow)
                .where(CitationRow.message_id == assistant_message.id)
                .order_by(CitationRow.id)
            ).all()
            if assistant_message is not None else []
        )
        answer = GroundedAnswer(
            status=run.answer_status,
            answer=run.answer or "",
            citations=tuple(Citation(evidence_id=row.evidence_id, label=row.label) for row in citation_rows),
            language=case.get("question_language", "en") if case.get("question_language") in {"ar", "en"} else "en",
        )
        citation_integrity = False
        citation_error = None
        try:
            if assistant_message is None:
                raise CitationValidationError("assistant_message_missing")
            validation = validate_citations_detailed(
                session,
                workspace_id=workspace_id,
                supplied_evidence=supplied,
                answer=answer,
                query_run_id=run.id,
                answer_message_id=assistant_message.id,
            )
            canonical_by_id = {item.evidence_id: item for item in validation.citations}
            citation_integrity = len(canonical_by_id) == len(citation_rows) and all(
                row.evidence_id in canonical_by_id
                and row.label == canonical_by_id[row.evidence_id].label
                and row.location == canonical_by_id[row.evidence_id].location
                for row in citation_rows
            )
            if not citation_integrity:
                citation_error = "persisted_citation_location_mismatch"
        except CitationValidationError as error:
            citation_error = error.code

        expected_labels = case.get("expected_evidence_ids", [])
        resolved = [_resolve_expected_label(label, label_rows) for label in expected_labels]
        expected_ids = {item for item in resolved if item is not None}
        missing_expected = [label for label, value in zip(expected_labels, resolved) if value is None]
        cited_ids = {row.evidence_id for row in citation_rows}
        evidence_coverage = (
            len(expected_ids & cited_ids) / len(expected_ids)
            if expected_ids else None
        )
        cited_content = "\n".join(
            supplied_rows[evidence_id].content
            for evidence_id in cited_ids
            if evidence_id in supplied_rows
        )
        facts = case.get("expected_facts", [])
        applicable_facts = [fact for fact in facts if fact.get("value") is not None]
        supported_facts = sum(
            _fact_appears(fact["value"], cited_content)
            for fact in applicable_facts
        )
        fact_support_rate = (
            supported_facts / len(applicable_facts)
            if applicable_facts and cited_ids else None
        )
        literals = _answer_literals(answer.answer)
        literal_support = (
            all(_fact_appears(literal, cited_content) for literal in literals)
            if literals and cited_ids else None
        )
        category = case.get("category")
        insufficient_expected = category == "unanswerable"
        insufficient_behavior = (
            answer.status == "insufficient" and not citation_rows
            if insufficient_expected else None
        )
        conflict_behavior = (
            answer.status == "conflicting" and len(citation_rows) >= 2
            if category == "conflicting" else None
        )
        valid_citation_rate = (
            1.0 if citation_integrity else 0.0
        ) if citation_rows else None
        case_results.append(
            {
                "status": "evaluated",
                "case_id": case["case_id"],
                "category": category,
                "run_id": str(run.id),
                "answer_status": answer.status,
                "citation_count": len(citation_rows),
                "citation_integrity": citation_integrity,
                "citation_error": citation_error,
                "valid_citation_rate": valid_citation_rate,
                "expected_evidence_coverage": evidence_coverage,
                "unresolved_expected_labels": missing_expected,
                "expected_fact_support_rate_in_cited_evidence": fact_support_rate,
                "answer_numeric_or_identifier_literals_supported": literal_support,
                "insufficient_behavior_passed": insufficient_behavior,
                "conflict_behavior_passed": conflict_behavior,
            }
        )

    evaluated = [item for item in case_results if item["status"] != "not_run"]
    def average(key: str) -> float | None:
        values = [item[key] for item in evaluated if isinstance(item.get(key), (int, float))]
        return mean(values) if values else None

    status_counts = {
        status: sum(item.get("answer_status") == status for item in evaluated)
        for status in ("supported", "insufficient", "conflicting")
    }
    unanswerable_results = [
        item for item in evaluated if item.get("insufficient_behavior_passed") is not None
    ]
    conflict_results = [
        item for item in evaluated if item.get("conflict_behavior_passed") is not None
    ]

    return {
        "dataset_version": payload["dataset_version"],
        "workspace_id": str(workspace_id),
        "evaluation_kind": "persisted_answer_and_citation_checks",
        "evaluated_cases": len(evaluated),
        "not_run_cases": len(case_results) - len(evaluated),
        "citation_integrity_rate": average("valid_citation_rate"),
        "mean_expected_evidence_coverage": average("expected_evidence_coverage"),
        "mean_expected_fact_support_rate_in_cited_evidence": average("expected_fact_support_rate_in_cited_evidence"),
        "answer_literal_support_pass_rate": average("answer_numeric_or_identifier_literals_supported"),
        "answer_status_counts": status_counts,
        "unanswerable_insufficient_classification_rate": mean(
            [bool(item["insufficient_behavior_passed"]) for item in unanswerable_results]
        ) if unanswerable_results else None,
        "conflict_classification_rate": mean(
            [bool(item["conflict_behavior_passed"]) for item in conflict_results]
        ) if conflict_results else None,
        "unanswerable_cases": unanswerable_results,
        "conflict_cases": conflict_results,
        "cases": case_results,
        "limitations": [
            "Literal and expected-fact checks are deterministic lexical checks, not semantic entailment or a complete hallucination detector.",
            "Only query runs whose question exactly matches an existing evaluation case are measured.",
        ],
    }


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
        return True
    except (ValueError, TypeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", required=True, type=UUID)
    args = parser.parse_args()
    from sqlalchemy.orm import Session as ORMSession

    with ORMSession(get_engine()) as session:
        report = run_answer_evaluation(session, workspace_id=args.workspace_id)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
