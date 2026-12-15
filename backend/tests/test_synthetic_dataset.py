"""Unit and artifact validation for the generated bilingual dataset."""

from __future__ import annotations

import json
import unicodedata
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

from atlas_rag.datasets.builder import build_dataset, logical_fingerprint
from atlas_rag.datasets.generate import generate_dataset, validate_generated_files


def _logical_workbook(path: Path) -> dict[str, list[tuple[object, ...]]]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        return {
            sheet_name: [tuple(cell.value for cell in row) for row in workbook[sheet_name].iter_rows()]
            for sheet_name in workbook.sheetnames
        }
    finally:
        workbook.close()


def _logical_pdf_text(path: Path, extraction_mode: str = "plain") -> str:
    return "\n".join(
        page.extract_text(extraction_mode=extraction_mode) or ""
        for page in PdfReader(str(path)).pages
    )


def test_generation_is_reproducible_and_safe(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_manifest = generate_dataset(first, seed=20261215, version="1.0.0")
    second_manifest = generate_dataset(second, seed=20261215, version="1.0.0")

    assert first_manifest["build_metadata"]["logical_sha256"] == second_manifest["build_metadata"]["logical_sha256"]
    assert (first / "dataset.json").read_bytes() == (second / "dataset.json").read_bytes()
    assert (first / "evaluation_cases.json").read_bytes() == (second / "evaluation_cases.json").read_bytes()
    assert _logical_workbook(first / "ecommerce_operations.xlsx") == _logical_workbook(second / "ecommerce_operations.xlsx")
    first_pdfs = sorted((first / "policies").glob("*.pdf"))
    second_pdfs = sorted((second / "policies").glob("*.pdf"))
    assert [path.name for path in first_pdfs] == [path.name for path in second_pdfs]
    for left, right in zip(first_pdfs, second_pdfs):
        assert _logical_pdf_text(left) == _logical_pdf_text(right)

    # Re-running into a directory owned by this generator is idempotent.
    generate_dataset(first, seed=20261215, version="1.0.0")
    assert json.loads((first / "manifest.json").read_text(encoding="utf-8"))["build_metadata"]["logical_sha256"] == first_manifest["build_metadata"]["logical_sha256"]


def test_business_records_and_ground_truth_are_consistent() -> None:
    dataset = build_dataset(seed=20261215, version="1.0.0")
    records = dataset["records"]
    manifest_hash = logical_fingerprint(dataset)

    assert len(records["products"]) == 8
    assert len(records["orders"]) == 24
    assert len(records["order_items"]) >= len(records["orders"])
    assert len({row["product_id"] for row in records["products"]}) == len(records["products"])
    assert len({row["order_id"] for row in records["orders"]}) == len(records["orders"])
    assert all(row["available_units"] == row["on_hand_units"] - row["reserved_units"] for row in records["inventory"])
    assert manifest_hash

    cases = dataset["evaluation_cases"]
    tags = {tag for case in cases for tag in case["tags"]}
    assert {"answerable", "unanswerable", "conflicting", "arabic", "english", "cross_lingual", "multi_source"} <= tags
    assert all(isinstance(case["expected_facts"], list) for case in cases)
    assert all(case["question_language"] in {"ar", "en"} for case in cases)
    assert all(case["expected_evidence_ids"] for case in cases if case["category"] != "unanswerable")
    assert all(not case["expected_facts"] and not case["expected_evidence_ids"] for case in cases if case["category"] == "unanswerable")
    manifest = json.loads((Path(__file__).resolve().parents[2] / "data/synthetic/v1.0.0/manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluation_cases"]["counts_by_category"] == {
        category: sum(case["category"] == category for case in cases)
        for category in sorted({case["category"] for case in cases})
    }

    conflicts = [document for document in dataset["policy_documents"] if document.get("is_conflict_fixture")]
    assert len(conflicts) == 1
    assert "NON-OPERATIONAL" in conflicts[0]["title"].upper()


def test_pdf_and_excel_artifacts_have_extractable_content(tmp_path: Path) -> None:
    output = tmp_path / "dataset"
    manifest = generate_dataset(output, seed=20261215, version="1.0.0")
    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    result = validate_generated_files(output, dataset)

    assert result["pdf_count"] == manifest["file_counts"]["policy_pdfs"] == 11
    assert result["excel_sheets"] == 6
    english_text = "\n".join(_logical_pdf_text(path) for path in (output / "policies").glob("*_en.pdf"))
    assert "EGP 2,000" in english_text
    arabic_text = "\n".join(_logical_pdf_text(path) for path in (output / "policies").glob("*_ar.pdf"))
    normalized = unicodedata.normalize("NFKC", arabic_text)
    arabic_letters = [character for character in normalized if "\u0600" <= character <= "\u06ff"]
    assert len(arabic_letters) > 50
    assert any(character in normalized for character in ("سياسة", "الشحن", "التوصيل"))

    workbook = load_workbook(output / "ecommerce_operations.xlsx", data_only=True, read_only=True)
    try:
        sales = workbook["Sales"]
        assert isinstance(sales["B2"].value, (date, datetime))
        assert isinstance(sales["C2"].value, int)
        assert isinstance(sales["F2"].value, (int, float))
    finally:
        workbook.close()


def test_arabic_returns_pdf_extraction_preserves_fourteen_day_fact() -> None:
    root = Path(__file__).resolve().parents[2]
    dataset = json.loads((root / "data/synthetic/v1.0.0/dataset.json").read_text(encoding="utf-8"))
    cases = json.loads((root / "data/synthetic/v1.0.0/evaluation_cases.json").read_text(encoding="utf-8"))["cases"]
    case = next(item for item in cases if item["case_id"] == "EVAL-0004")
    assert case["expected_evidence_ids"] == ["EV-PDF-POL-RETURNS-AR-S1"]
    assert {fact["key"]: fact["value"] for fact in case["expected_facts"]}["return_request_window_days"] == 14

    policy_path = root / "data/synthetic/v1.0.0/policies/POL-RETURNS_v1.0_ar.pdf"
    plain_text = _logical_pdf_text(policy_path, extraction_mode="plain")
    layout_text = _logical_pdf_text(policy_path, extraction_mode="layout")
    assert "\u0664\u0661" in plain_text  # Reproduces pypdf's plain-mode RTL digit reversal.
    assert "\u0661\u0664" in layout_text
    assert "\u0664\u0661" not in layout_text
