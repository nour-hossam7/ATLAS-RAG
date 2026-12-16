"""Deterministic metric and synthetic label resolution checks."""

from uuid import uuid4
import math

from atlas_rag.evaluation.retrieval import _metrics, _resolve_expected_label
from atlas_rag.db.models import EvidenceItem


def test_recall_mrr_and_ndcg_use_binary_relevance() -> None:
    first, second, irrelevant = uuid4(), uuid4(), uuid4()
    scores = _metrics([irrelevant, first, second], {first, second}, (1, 2, 3))
    assert scores["recall_at_k"] == {"1": 0.0, "2": 0.5, "3": 1.0}
    assert scores["mrr"] == 0.5
    assert scores["ndcg_at_k"]["2"] > 0
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(scores["ndcg_at_k"]["3"], expected)


def test_dataset_aliases_resolve_to_stable_evidence_ids() -> None:
    pdf_id, excel_id, sales_id, sql_id = uuid4(), uuid4(), uuid4(), uuid4()
    rows = [
        (EvidenceItem(id=pdf_id, kind="pdf_chunk", provenance={}, content="S2 minimum threshold"), "POL-SHIPPING_v1.0_en.pdf"),
        (EvidenceItem(id=excel_id, kind="excel_row", provenance={"sheet": "Inventory"}, content="product_id = PROD-0001"), "ecommerce_operations.xlsx"),
        (EvidenceItem(id=sales_id, kind="excel_row", provenance={"sheet": "Monthly Sales"}, content="product_id = PROD-0001 ; month = 2026-01"), "ecommerce_operations.xlsx"),
        (EvidenceItem(id=sql_id, kind="sql_record", provenance={"table": "orders", "stable_record_key": "order_id=ORD-0001"}, content="{}"), "synthetic-source"),
    ]
    assert _resolve_expected_label("EV-PDF-POL-SHIPPING-EN-S2", rows) == pdf_id
    assert _resolve_expected_label("EV-XLSX-INVENTORY-PROD-0001", rows) == excel_id
    assert _resolve_expected_label("EV-XLSX-SALES-PROD-0001-2026-01", rows) == sales_id
    assert _resolve_expected_label("EV-SQL-ORDERS-ORD-0001", rows) == sql_id
