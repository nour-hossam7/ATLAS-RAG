"""Generate the synthetic PDF, workbook, logical records, and ground truth."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import unicodedata
from collections import Counter
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any

import arabic_reshaper
from bidi.algorithm import get_display
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from atlas_rag.datasets import DATASET_NAME, GENERATOR_VERSION
from atlas_rag.datasets.builder import (
    DATASET_VERSION,
    RANDOM_SEED,
    build_dataset,
    logical_fingerprint,
    validate_logical_dataset,
)

SOURCE_SCHEMA = Path(__file__).with_name("source_schema.sql")
DATE_COLUMNS = {
    "Products": set(),
    "Inventory": {"as_of_date"},
    "Sales": {"month"},
    "Monthly Targets": {"month"},
    "Suppliers": set(),
    "Returns": {"requested_on"},
}
WORKSHEET_COLUMNS = {
    "Products": ["product_id", "sku", "name_en", "name_ar", "category_id", "category_en", "category_ar", "supplier_id", "unit_price_egp", "currency", "active"],
    "Inventory": ["product_id", "as_of_date", "on_hand_units", "reserved_units", "available_units"],
    "Sales": ["product_id", "month", "units_sold", "gross_sales_egp", "discounts_egp", "net_sales_egp", "currency"],
    "Monthly Targets": ["product_id", "month", "target_units", "target_revenue_egp", "currency"],
    "Suppliers": ["supplier_id", "name_en", "name_ar", "city_en", "city_ar", "payment_terms_days", "minimum_fill_rate_pct", "damage_notice_hours"],
    "Returns": ["return_id", "order_id", "order_item_id", "product_id", "quantity", "requested_on", "status", "reason_en", "reason_ar", "refund_amount_egp", "currency"],
}


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _arabic_font_paths() -> tuple[Path, Path]:
    configured = os.environ.get("ATLAS_ARABIC_FONT")
    regular = Path(configured) if configured else Path(r"C:\Windows\Fonts\arial.ttf")
    bold = regular.with_name("arialbd.ttf") if regular.name.lower() == "arial.ttf" else regular
    if not regular.is_file() or not bold.is_file():
        raise FileNotFoundError(
            "Arabic PDF generation requires a TrueType font with Arabic glyphs. "
            "Set ATLAS_ARABIC_FONT to its regular TTF file."
        )
    return regular, bold


def _register_fonts() -> None:
    regular, bold = _arabic_font_paths()
    registered = set(pdfmetrics.getRegisteredFontNames())
    if "AtlasSans" not in registered:
        pdfmetrics.registerFont(TTFont("AtlasSans", str(regular)))
    if "AtlasSans-Bold" not in registered:
        pdfmetrics.registerFont(TTFont("AtlasSans-Bold", str(bold)))
    pdfmetrics.registerFontFamily("AtlasSans", normal="AtlasSans", bold="AtlasSans-Bold", italic="AtlasSans", boldItalic="AtlasSans-Bold")


def _visual_text(text: str, language: str) -> str:
    if language == "ar":
        return get_display(arabic_reshaper.reshape(text), base_dir="R")
    return text


def _make_policy_pdf(document: dict[str, Any], output: Path, dataset_version: str) -> None:
    _register_fonts()
    output.parent.mkdir(parents=True, exist_ok=True)
    language = document["language"]
    is_arabic = language == "ar"
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AtlasPolicyTitle",
        parent=styles["Title"],
        fontName="AtlasSans-Bold",
        fontSize=17,
        leading=24,
        alignment=TA_RIGHT if is_arabic else TA_LEFT,
        textColor=colors.HexColor("#123B4A"),
        spaceAfter=8,
    )
    metadata_style = ParagraphStyle(
        "AtlasPolicyMeta",
        parent=styles["Normal"],
        fontName="AtlasSans",
        fontSize=9,
        leading=14,
        alignment=TA_RIGHT if is_arabic else TA_LEFT,
        textColor=colors.HexColor("#516575"),
        spaceAfter=2,
    )
    heading_style = ParagraphStyle(
        "AtlasPolicyHeading",
        parent=styles["Heading2"],
        fontName="AtlasSans-Bold",
        fontSize=12,
        leading=17,
        alignment=TA_RIGHT if is_arabic else TA_LEFT,
        textColor=colors.HexColor("#126E75"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "AtlasPolicyBody",
        parent=styles["BodyText"],
        fontName="AtlasSans",
        fontSize=10,
        leading=16,
        alignment=TA_RIGHT if is_arabic else TA_LEFT,
        textColor=colors.HexColor("#233746"),
        spaceAfter=5,
    )
    story = [Paragraph(escape(_visual_text(document["title"], language)), title_style)]
    metadata = [
        f"Policy ID: {document['policy_id']}",
        f"Version: {document['version']}",
        f"Effective date: {document['effective_date']}",
        f"Language: {language}",
        f"Dataset version: {dataset_version}",
    ]
    for line in metadata:
        story.append(Paragraph(escape(line), metadata_style))
    story.append(Spacer(1, 4 * mm))
    for section in document["sections"]:
        heading = f"{section['section_id']} — {section['heading']}"
        story.append(Paragraph(escape(_visual_text(heading, language)), heading_style))
        story.append(Paragraph(escape(_visual_text(section["body"], language)), body_style))

    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=document["title"],
        author="ATLAS synthetic dataset generator",
        subject=f"{document['policy_id']} version {document['version']} language {language}",
    )
    doc.build(story)


def _workbook_rows(dataset: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    records = dataset["records"]
    category_by_id = {item["category_id"]: item for item in records["categories"]}
    products = []
    for row in records["products"]:
        category = category_by_id[row["category_id"]]
        products.append({**row, "category_en": category["name_en"], "category_ar": category["name_ar"]})
    return {
        "Products": products,
        "Inventory": records["inventory"],
        "Sales": records["sales"],
        "Monthly Targets": records["monthly_targets"],
        "Suppliers": records["suppliers"],
        "Returns": records["returns"],
    }


def _write_workbook(dataset: dict[str, Any], output: Path) -> None:
    workbook = Workbook()
    first = workbook.active
    workbook.remove(first)
    workbook.properties.creator = "ATLAS synthetic dataset generator"
    workbook.properties.title = f"ATLAS E-commerce Dataset {dataset['dataset_version']}"
    workbook.properties.subject = f"Synthetic data seed {dataset['random_seed']}"
    workbook.properties.created = datetime(2026, 1, 1)
    workbook.properties.modified = datetime(2026, 1, 1)
    rows_by_sheet = _workbook_rows(dataset)
    for sheet_name, rows in rows_by_sheet.items():
        worksheet = workbook.create_sheet(sheet_name)
        headers = WORKSHEET_COLUMNS[sheet_name]
        worksheet.append(headers)
        for row in rows:
            values = []
            for header in headers:
                value = row.get(header)
                if header in DATE_COLUMNS[sheet_name] and value is not None:
                    value = date.fromisoformat(value)
                values.append(value)
            worksheet.append(values)
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = __import__("openpyxl").styles.PatternFill("solid", fgColor="174B57")
        for column in worksheet.columns:
            max_length = max(len(str(cell.value or "")) for cell in list(column)[:50])
            worksheet.column_dimensions[get_column_letter(column[0].column)].width = min(max(max_length + 2, 12), 30)
        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, date):
                    cell.number_format = "yyyy-mm-dd"
                elif isinstance(cell.value, (int, float)) and cell.column > 1:
                    header = headers[cell.column - 1]
                    if header.endswith("_egp") or header.endswith("_pct"):
                        cell.number_format = "#,##0.00"
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def validate_generated_files(directory: Path, dataset: dict[str, Any]) -> dict[str, Any]:
    """Validate PDF text/metadata and workbook structure/types after writing."""

    pdf_files = sorted((directory / "policies").glob("*.pdf"))
    if len(pdf_files) != len(dataset["policy_documents"]):
        raise ValueError("generated PDF count does not match policy document count")
    extracted: dict[str, str] = {}
    arabic_characters = set("ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأإؤئ٠١٢٣٤٥٦٧٨٩")
    for path, document in zip(pdf_files, sorted(dataset["policy_documents"], key=lambda item: f"{item['policy_id']}_{item['language']}")):
        reader = PdfReader(str(path))
        if not reader.pages:
            raise ValueError(f"PDF has no pages: {path.name}")
        metadata = reader.metadata
        if not metadata or document["policy_id"] not in str(metadata.subject):
            raise ValueError(f"PDF metadata is missing its policy identifier: {path.name}")
        extraction_mode = "layout" if document["language"] == "ar" else "plain"
        content = "\n".join(
            page.extract_text(extraction_mode=extraction_mode) or "" for page in reader.pages
        )
        if not content.strip() or document["title"] not in unicodedata.normalize("NFKC", content):
            # Arabic is displayed in visual order; require the glyphs and policy metadata there.
            if document["language"] != "ar" or not content.strip():
                raise ValueError(f"PDF text extraction failed: {path.name}")
        if document["language"] == "ar":
            found_arabic = {char for char in unicodedata.normalize("NFKC", content) if char in arabic_characters}
            expected_arabic = {char for char in document["title"] if char in arabic_characters}
            if not expected_arabic.issubset(found_arabic):
                raise ValueError(f"Arabic policy characters are not extractable: {path.name}")
        extracted[path.name] = content

    workbook_path = directory / "ecommerce_operations.xlsx"
    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    try:
        expected_sheets = list(WORKSHEET_COLUMNS)
        if workbook.sheetnames != expected_sheets:
            raise ValueError(f"unexpected Excel sheets: {workbook.sheetnames}")
        for sheet_name, expected_rows in _workbook_rows(dataset).items():
            worksheet = workbook[sheet_name]
            headers = [cell.value for cell in next(worksheet.iter_rows(min_row=1, max_row=1))]
            if headers != WORKSHEET_COLUMNS[sheet_name]:
                raise ValueError(f"incorrect headers in workbook sheet {sheet_name}")
            if worksheet.max_row != len(expected_rows) + 1:
                raise ValueError(f"incorrect row count in workbook sheet {sheet_name}")
            for header in DATE_COLUMNS[sheet_name]:
                column = headers.index(header) + 1
                for row in worksheet.iter_rows(min_row=2, min_col=column, max_col=column):
                    if not isinstance(row[0].value, (date, datetime)):
                        raise ValueError(f"date column {sheet_name}.{header} is not stored as dates")
    finally:
        workbook.close()
    return {"pdf_count": len(pdf_files), "excel_sheets": len(WORKSHEET_COLUMNS), "pdf_text_extracted": True}


def _relative_files(directory: Path) -> list[str]:
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())


def _write_files(stage: Path, dataset: dict[str, Any], schema_text: str) -> dict[str, Any]:
    logical_hash = logical_fingerprint(dataset)
    _json_write(stage / "dataset.json", dataset)
    _json_write(
        stage / "evaluation_cases.json",
        {"dataset_version": dataset["dataset_version"], "cases": dataset["evaluation_cases"]},
    )
    (stage / "source_schema.sql").write_text(schema_text, encoding="utf-8")
    _write_workbook(dataset, stage / "ecommerce_operations.xlsx")
    for document in dataset["policy_documents"]:
        filename = f"{document['policy_id']}_v{document['version']}_{document['language']}.pdf"
        _make_policy_pdf(document, stage / "policies" / filename, dataset["dataset_version"])
    validations = validate_generated_files(stage, dataset)
    case_category_counts = Counter(case["category"] for case in dataset["evaluation_cases"])
    case_tag_counts = Counter(tag for case in dataset["evaluation_cases"] for tag in case["tags"])
    record_counts = {table: len(rows) for table, rows in dataset["records"].items()}
    manifest = {
        "dataset_name": DATASET_NAME,
        "dataset_version": dataset["dataset_version"],
        "random_seed": dataset["random_seed"],
        "generator_version": GENERATOR_VERSION,
        "build_metadata": {
            "reproducible": True,
            "timestamp_policy": "No wall-clock timestamp is included in logical records; file timestamps are not part of the logical fingerprint.",
            "logical_sha256": logical_hash,
            "source_schema_sha256": __import__("hashlib").sha256(schema_text.encode("utf-8")).hexdigest(),
        },
        "record_counts": record_counts,
        "file_counts": {"policy_pdfs": validations["pdf_count"], "excel_workbooks": 1, "excel_sheets": validations["excel_sheets"]},
        "source_mapping": {
            "policy_pdfs": "Searchable policy documents under policies/; not loaded into the ATLAS evidence table in this milestone.",
            "workbook": "ecommerce_operations.xlsx",
            "business_database": {"database": "atlas_ecommerce_source", "schema": "ecommerce", "owner_role": "atlas_source_owner", "read_only_role": "atlas_source_reader"},
            "application_database": "atlas_rag; no synthetic business rows are written there.",
        },
        "id_conventions": {
            "examples": ["PROD-0001", "CUST-0001", "ORD-0001", "SUP-0001"],
            "evidence_prefixes": {"pdf": "EV-PDF-", "excel": "EV-XLSX-", "sql": "EV-SQL-"},
            "stable_for": "Same dataset version and random seed.",
        },
        "evaluation_cases": {
            "total": len(dataset["evaluation_cases"]),
            "counts_by_category": dict(sorted(case_category_counts.items())),
            "counts_by_tag": dict(sorted(case_tag_counts.items())),
        },
        "intentional_conflicts": [
            {
                "policy_id": "POL-SHIPPING-CONFLICT-FIXTURE",
                "conflicting_fact": "EGP 1,800 free delivery threshold conflicts with active POL-SHIPPING threshold EGP 2,000.",
                "scope": "One explicitly labeled non-operational PDF fixture used only by EVAL-0009.",
            }
        ],
        "validation": validations,
    }
    manifest["generated_files"] = sorted(_relative_files(stage) + ["manifest.json"])
    _json_write(stage / "manifest.json", manifest)
    return manifest


def _check_existing_output(destination: Path, manifest: dict[str, Any]) -> None:
    if not destination.exists():
        return
    if not destination.is_dir():
        raise FileExistsError(f"dataset output path is not a directory: {destination}")
    existing_manifest = destination / "manifest.json"
    if not existing_manifest.is_file():
        if any(destination.iterdir()):
            raise FileExistsError(f"refusing to overwrite an unmarked/non-empty output directory: {destination}")
        return
    try:
        current = json.loads(existing_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FileExistsError("existing output manifest is unreadable; refusing to overwrite it") from error
    if current.get("dataset_name") != DATASET_NAME or current.get("dataset_version") != manifest["dataset_version"]:
        raise FileExistsError("existing output belongs to another dataset/version")
    if current.get("build_metadata", {}).get("logical_sha256") != manifest["build_metadata"]["logical_sha256"]:
        raise FileExistsError("existing generated data differs; use a new dataset version or output directory")
    expected = set(current.get("generated_files", []))
    actual = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    unexpected = actual - expected
    if unexpected:
        raise FileExistsError(f"refusing to overwrite output containing untracked files: {sorted(unexpected)}")


def generate_dataset(
    output_dir: Path,
    seed: int = RANDOM_SEED,
    version: str = DATASET_VERSION,
) -> dict[str, Any]:
    """Build files in a staging directory and publish them without replacing unknown files."""

    output_dir = output_dir.resolve()
    dataset = build_dataset(seed=seed, version=version)
    schema_text = SOURCE_SCHEMA.read_text(encoding="utf-8")
    stage_manifest: dict[str, Any]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".atlas-dataset-", dir=output_dir.parent) as temp_dir:
        stage = Path(temp_dir) / "dataset"
        stage.mkdir()
        stage_manifest = _write_files(stage, dataset, schema_text)
        _check_existing_output(output_dir, stage_manifest)
        if output_dir.exists():
            for relative_path in stage_manifest["generated_files"]:
                source = stage / relative_path
                destination = output_dir / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, destination)
        else:
            os.replace(stage, output_dir)
    return stage_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--version", default=DATASET_VERSION)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic") / f"v{DATASET_VERSION}")
    args = parser.parse_args()
    manifest = generate_dataset(args.output_dir, args.seed, args.version)
    print(
        f"Generated {manifest['dataset_name']} v{manifest['dataset_version']} "
        f"with {manifest['evaluation_cases']['total']} evaluation cases."
    )


if __name__ == "__main__":
    main()
