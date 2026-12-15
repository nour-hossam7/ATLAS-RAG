"""Integration checks for the isolated synthetic PostgreSQL source database."""

from __future__ import annotations

import json
import os
from pathlib import Path

import psycopg
import pytest

from atlas_rag.core.config import get_settings
from atlas_rag.datasets.seed_source import seed_source_database

DATASET_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "v1.0.0"


def _dsn(setting_name: str) -> str | None:
    value = getattr(get_settings(), setting_name)
    if value is not None:
        return value.get_secret_value()
    return os.getenv("ATLAS_SOURCE_OWNER_DATABASE_URL" if setting_name == "source_owner_database_url" else "ATLAS_SOURCE_READER_DATABASE_URL")


@pytest.mark.skipif(
    not _dsn("source_owner_database_url") or not _dsn("source_reader_database_url"),
    reason="D1-P04 source database integration credentials are not configured",
)
def test_source_seed_is_idempotent_read_only_and_separate() -> None:
    owner_dsn = _dsn("source_owner_database_url")
    reader_dsn = _dsn("source_reader_database_url")
    assert owner_dsn and reader_dsn
    expected = json.loads((DATASET_DIR / "dataset.json").read_text(encoding="utf-8"))
    expected_counts = {name: len(rows) for name, rows in expected["records"].items()}

    assert seed_source_database(DATASET_DIR) == expected_counts
    assert seed_source_database(DATASET_DIR) == expected_counts

    with psycopg.connect(owner_dsn) as connection, connection.cursor() as cursor:
        for table, count in expected_counts.items():
            cursor.execute(f'SELECT count(*) FROM ecommerce."{table}"')
            assert cursor.fetchone()[0] == count
        cursor.execute("SELECT count(*) FROM ecommerce.dataset_metadata")
        assert cursor.fetchone()[0] == 1
        cursor.execute("""
            SELECT count(*) FROM ecommerce.orders o
            LEFT JOIN ecommerce.customers c USING (customer_id)
            WHERE c.customer_id IS NULL
        """)
        assert cursor.fetchone()[0] == 0
        cursor.execute("""
            SELECT count(*) FROM ecommerce.order_items i
            LEFT JOIN ecommerce.orders o USING (order_id)
            LEFT JOIN ecommerce.products p USING (product_id)
            WHERE o.order_id IS NULL OR p.product_id IS NULL
        """)
        assert cursor.fetchone()[0] == 0
        cursor.execute("""
            SELECT count(*) FROM ecommerce.returns r
            JOIN ecommerce.order_items i USING (order_item_id)
            WHERE r.product_id <> i.product_id OR r.order_id <> i.order_id
        """)
        assert cursor.fetchone()[0] == 0

    with psycopg.connect(reader_dsn) as reader, reader.cursor() as cursor:
        cursor.execute("SELECT count(*) FROM ecommerce.products")
        assert cursor.fetchone()[0] == len(expected["records"]["products"])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            cursor.execute("INSERT INTO ecommerce.categories (category_id, name_en, name_ar) VALUES ('TEST', 'Test', 'اختبار')")
        reader.rollback()

    app_dsn = get_settings().database_url
    if app_dsn is not None:
        with psycopg.connect(app_dsn.get_secret_value().replace("postgresql+psycopg://", "postgresql://", 1)) as app, app.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM information_schema.schemata WHERE schema_name = 'ecommerce'")
            assert cursor.fetchone()[0] == 0
            cursor.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public' AND table_name IN ('customers', 'products', 'orders', 'order_items')")
            assert cursor.fetchone()[0] == 0
