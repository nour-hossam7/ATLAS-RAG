"""Idempotently seed the isolated external e-commerce PostgreSQL source."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from atlas_rag.core.config import get_settings
from atlas_rag.datasets import DATASET_NAME
from atlas_rag.datasets.builder import logical_fingerprint, validate_logical_dataset

TABLE_SPEC: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "categories": (("category_id",), ("category_id", "name_en", "name_ar"), ()),
    "suppliers": (("supplier_id",), ("supplier_id", "name_en", "name_ar", "city_en", "city_ar", "payment_terms_days", "minimum_fill_rate_pct", "damage_notice_hours"), ()),
    "products": (("product_id",), ("product_id", "sku", "name_en", "name_ar", "category_id", "supplier_id", "unit_price_egp", "currency", "active"), ()),
    "customers": (("customer_id",), ("customer_id", "name_en", "name_ar", "city_en", "city_ar"), ()),
    "orders": (("order_id",), ("order_id", "customer_id", "placed_on", "delivered_on", "delivery_days", "shipping_city_en", "shipping_city_ar", "status", "coupon_code", "discount_egp", "order_total_egp", "currency"), ("placed_on", "delivered_on")),
    "order_items": (("order_item_id",), ("order_item_id", "order_id", "product_id", "line_number", "quantity", "unit_price_egp", "line_total_egp", "discount_egp", "currency"), ()),
    "payments": (("payment_id",), ("payment_id", "order_id", "payment_method", "status", "amount_egp", "refunded_amount_egp", "currency"), ()),
    "returns": (("return_id",), ("return_id", "order_id", "order_item_id", "product_id", "quantity", "requested_on", "status", "reason_en", "reason_ar", "refund_amount_egp", "currency"), ("requested_on",)),
    "inventory": (("product_id",), ("product_id", "as_of_date", "on_hand_units", "reserved_units", "available_units"), ("as_of_date",)),
    "sales": (("product_id", "month"), ("product_id", "month", "units_sold", "gross_sales_egp", "discounts_egp", "net_sales_egp", "currency"), ("month",)),
    "monthly_targets": (("product_id", "month"), ("product_id", "month", "target_units", "target_revenue_egp", "currency"), ("month",)),
}
EXPECTED_SOURCE_TABLES = set(TABLE_SPEC) | {"dataset_metadata"}
INSERTION_ORDER = (
    "categories",
    "suppliers",
    "products",
    "customers",
    "orders",
    "order_items",
    "payments",
    "returns",
    "inventory",
    "sales",
    "monthly_targets",
)


def _db_value(value: Any, column: str) -> Any:
    if column in {"placed_on", "delivered_on", "requested_on", "as_of_date", "month"}:
        return date.fromisoformat(value)
    return value


def _same_value(actual: Any, expected: Any) -> bool:
    # PostgreSQL NUMERIC values are Decimal; equality with generated whole-EGP ints is exact.
    return actual == expected


def _insert_idempotently(
    cursor: psycopg.Cursor[dict[str, Any]], table: str, row: dict[str, Any]
) -> None:
    keys, columns, date_columns = TABLE_SPEC[table]
    values = [_db_value(row[column], column) if column in date_columns else row[column] for column in columns]
    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in columns)
    insert = sql.SQL("INSERT INTO ecommerce.{} ({}) VALUES ({}) ON CONFLICT DO NOTHING").format(
        sql.Identifier(table),
        sql.SQL(", ").join(sql.Identifier(column) for column in columns),
        placeholders,
    )
    cursor.execute(insert, values)
    if cursor.rowcount == 1:
        return

    where = sql.SQL(" AND ").join(sql.SQL("{} = {}").format(sql.Identifier(key), sql.Placeholder()) for key in keys)
    select_existing = sql.SQL("SELECT {} FROM ecommerce.{} WHERE {}").format(
        sql.SQL(", ").join(sql.Identifier(column) for column in columns),
        sql.Identifier(table),
        where,
    )
    key_values = [_db_value(row[key], key) if key in date_columns else row[key] for key in keys]
    cursor.execute(select_existing, key_values)
    existing = cursor.fetchone()
    if existing is None or any(
        not _same_value(existing[column], _db_value(row[column], column) if column in date_columns else row[column])
        for column in columns
    ):
        raise ValueError(f"existing {table} record conflicts with generated key {tuple(row[key] for key in keys)}; no existing row was overwritten")


def _existing_table_names(cursor: psycopg.Cursor[Any]) -> set[str]:
    cursor.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'ecommerce' ORDER BY tablename"
    )
    return {row["tablename"] for row in cursor.fetchall()}


def seed_source_database(dataset_dir: Path) -> dict[str, int]:
    """Seed the separate source database using its dedicated owner DSN."""

    settings = get_settings()
    database_url = settings.source_owner_database_url
    if database_url is None:
        raise RuntimeError("ATLAS_SOURCE_OWNER_DATABASE_URL must be set before source database seeding")
    dataset_dir = dataset_dir.resolve()
    dataset = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    validate_logical_dataset(dataset)
    fingerprint = logical_fingerprint(dataset)
    if fingerprint != manifest.get("build_metadata", {}).get("logical_sha256"):
        raise ValueError("dataset.json does not match its manifest fingerprint")
    schema_path = dataset_dir / "source_schema.sql"
    if not schema_path.is_file():
        raise FileNotFoundError(f"source schema SQL is missing: {schema_path}")
    schema_sql = schema_path.read_text(encoding="utf-8")

    counts = {table: len(rows) for table, rows in dataset["records"].items()}
    try:
        connection = psycopg.connect(database_url.get_secret_value(), row_factory=dict_row)
    except psycopg.OperationalError as error:
        raise RuntimeError("Could not connect using ATLAS_SOURCE_OWNER_DATABASE_URL; check the isolated source database credentials and availability.") from error

    with connection:
        with connection.cursor() as cursor:
            existing_tables = _existing_table_names(cursor)
            if existing_tables and existing_tables != EXPECTED_SOURCE_TABLES:
                raise RuntimeError(
                    "The ecommerce schema contains unknown or incomplete tables; refusing to seed or alter existing source data."
                )
            if existing_tables:
                cursor.execute("SELECT * FROM ecommerce.dataset_metadata")
                metadata_rows = cursor.fetchall()
                if not metadata_rows:
                    cursor.execute(
                        sql.SQL("SELECT {} FROM ecommerce.{} LIMIT 1").format(
                            sql.SQL("1"), sql.Identifier("categories")
                        )
                    )
                    has_unmarked_rows = cursor.fetchone() is not None
                    for table in TABLE_SPEC:
                        cursor.execute(sql.SQL("SELECT 1 FROM ecommerce.{} LIMIT 1").format(sql.Identifier(table)))
                        has_unmarked_rows = has_unmarked_rows or cursor.fetchone() is not None
                    if has_unmarked_rows:
                        raise RuntimeError("The ecommerce schema has rows without ATLAS dataset metadata; refusing to alter them.")
                elif (
                    len(metadata_rows) != 1
                    or metadata_rows[0]["dataset_name"] != DATASET_NAME
                    or metadata_rows[0]["dataset_version"] != dataset["dataset_version"]
                    or metadata_rows[0]["random_seed"] != dataset["random_seed"]
                    or metadata_rows[0]["logical_sha256"].strip() != fingerprint
                ):
                    raise RuntimeError("The source database contains a different dataset version or fingerprint; refusing to overwrite it.")
            cursor.execute(schema_sql)
            for table in INSERTION_ORDER:
                rows = dataset["records"][table]
                for row in rows:
                    _insert_idempotently(cursor, table, row)
            cursor.execute(
                "INSERT INTO ecommerce.dataset_metadata "
                "(dataset_name, dataset_version, random_seed, logical_sha256, generator_version) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (dataset_name) DO NOTHING",
                (DATASET_NAME, dataset["dataset_version"], dataset["random_seed"], fingerprint, dataset["generator_version"]),
            )
            cursor.execute("SELECT logical_sha256 FROM ecommerce.dataset_metadata WHERE dataset_name = %s", (DATASET_NAME,))
            stored_fingerprint = cursor.fetchone()
            if stored_fingerprint is None or stored_fingerprint["logical_sha256"].strip() != fingerprint:
                raise RuntimeError("source dataset metadata does not match generated data; transaction will be rolled back")
    connection.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/synthetic") / "v1.0.0")
    args = parser.parse_args()
    counts = seed_source_database(args.dataset_dir)
    print("Seeded isolated PostgreSQL source records: " + ", ".join(f"{name}={count}" for name, count in counts.items()))


if __name__ == "__main__":
    main()
