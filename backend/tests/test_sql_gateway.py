"""Safe Text-to-SQL unit and integration coverage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import os
import psycopg
from uuid import uuid4
from pydantic import SecretStr

from atlas_rag.core.config import Settings
from atlas_rag.llm.contracts import GenerationResult
from atlas_rag.llm.provider import OllamaMissingModelError, OllamaUnavailableError
from atlas_rag.sql_gateway.contracts import (
    ColumnMetadata,
    GeneratedSQL,
    SQLExecutionResult,
    SQLGenerationRequest,
)
from atlas_rag.sql_gateway.gateway import (
    SafeSQLGateway,
    SQLGatewayConfigurationError,
    SQLGatewayExecutionError,
    SQLGatewayUnsafeError,
)
from atlas_rag.sql_gateway.validator import validate_readonly_select
from atlas_rag.ingestion.evidence import sql_evidence_chunks


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT supplier_id, name_en FROM ecommerce.suppliers LIMIT 10",
        "SELECT s.supplier_id, COUNT(p.product_id) FROM ecommerce.suppliers s JOIN ecommerce.products p ON p.supplier_id = s.supplier_id GROUP BY s.supplier_id LIMIT 100",
        "SELECT supplier_id FROM ecommerce.suppliers WHERE supplier_id = %(supplier)s LIMIT 10",
    ],
)
def test_valid_selects(sql: str) -> None:
    parameters = {"supplier": "SUP-0001"} if "%(supplier)s" in sql else {}
    result = validate_readonly_select(sql, parameters, max_rows=100)
    assert result.valid
    assert result.validated_sql is not None
    assert "LIMIT" in result.validated_sql.upper()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO ecommerce.suppliers VALUES ('x')",
        "UPDATE ecommerce.suppliers SET name_en='x'",
        "DELETE FROM ecommerce.suppliers",
        "DROP TABLE ecommerce.suppliers",
        "ALTER TABLE ecommerce.suppliers ADD COLUMN x text",
        "TRUNCATE ecommerce.suppliers",
        "SELECT * FROM ecommerce.suppliers",
        "WITH x AS (SELECT supplier_id FROM ecommerce.suppliers) SELECT supplier_id FROM x",
        "SELECT supplier_id FROM ecommerce.suppliers UNION SELECT supplier_id FROM ecommerce.suppliers",
        "SELECT supplier_id FROM ecommerce.suppliers WHERE supplier_id='SUP-0001'",
        "SELECT supplier_id FROM pg_catalog.pg_user",
        "SELECT supplier_id FROM information_schema.tables",
        "SELECT pg_sleep(1)",
        "SELECT dblink('host=x','SELECT 1')",
        "SELECT supplier_id FROM public.suppliers",
        "SELECT supplier_id FROM ecommerce.unknown_table",
        "SELECT unknown_column FROM ecommerce.suppliers",
        "SELECT supplier_id FROM ecommerce.suppliers; SELECT supplier_id FROM ecommerce.products",
        "SELECT (SELECT supplier_id FROM ecommerce.suppliers) FROM ecommerce.suppliers",
        "SELECT supplier_id FROM ecommerce.suppliers WHERE supplier_id = 'x' OR 1=1",
        "SELECT supplier_id FROM ecommerce.suppliers ORDER BY CASE WHEN supplier_id='x' THEN 0 ELSE 1 END",
        "SELECT s.supplier_id FROM ecommerce.suppliers s JOIN ecommerce.orders o ON o.customer_id = 'x' LIMIT 1",
        "SELECT supplier_id FROM ecommerce.suppliers FOR UPDATE",
        "SELECT supplier_id INTO new_table FROM ecommerce.suppliers",
        "SELECT supplier_id FROM ecommerce.suppliers OFFSET 100000000",
        "SELECT pg_catalog.current_setting('search_path') FROM ecommerce.suppliers",
    ],
)
def test_forbidden_sql_is_rejected(sql: str) -> None:
    result = validate_readonly_select(sql, {}, max_rows=100)
    assert not result.valid


def test_parameterized_filter_and_missing_parameters() -> None:
    sql = "SELECT supplier_id FROM ecommerce.suppliers WHERE supplier_id = %(supplier)s LIMIT 10"
    assert validate_readonly_select(sql, {"supplier": "SUP-0001"}, max_rows=100).valid
    assert not validate_readonly_select(sql, {}, max_rows=100).valid
    assert not validate_readonly_select(
        sql,
        {"supplier": "SUP-0001", "extra": "x"},
        max_rows=100,
    ).valid


def test_result_limit_enforcement() -> None:
    sql = "SELECT supplier_id FROM ecommerce.suppliers"
    enforced = validate_readonly_select(sql, {}, max_rows=100)
    assert enforced.valid and "LIMIT 100" in enforced.validated_sql
    assert not validate_readonly_select(sql + " LIMIT 101", {}, max_rows=100).valid


def test_unsafe_alias_and_identifier() -> None:
    assert not validate_readonly_select(
        "SELECT s.supplier_id FROM ecommerce.suppliers s-wrong",
        {},
        max_rows=100,
    ).valid
    assert not validate_readonly_select(
        "SELECT public.suppliers.supplier_id FROM public.suppliers",
        {},
        max_rows=100,
    ).valid


class StubProvider:
    def __init__(self, result: GenerationResult | None = None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.schema = None

    def generate(self, prompt, *, system=None, structured_schema=None):
        self.schema = structured_schema
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result


def test_ollama_generation_uses_json_schema_and_parameters() -> None:
    generated = GeneratedSQL(
        sql="SELECT supplier_id FROM ecommerce.suppliers WHERE supplier_id = %(supplier)s LIMIT 10",
        parameters={"supplier": "SUP-0001"},
    )
    provider = StubProvider(GenerationResult(model="qwen3:4b", text="{}", structured=generated))
    settings = Settings(
        source_reader_database_url=SecretStr(
            "postgresql://atlas_source_reader:local@127.0.0.1:5432/atlas_ecommerce_source"
        )
    )
    gateway = SafeSQLGateway(settings=settings, provider=provider)
    result = gateway.generate(SQLGenerationRequest(question="Find supplier SUP-0001"))
    assert result == generated
    assert provider.schema is GeneratedSQL


def test_supplier_product_lookup_uses_parameterized_allowlisted_template() -> None:
    provider = StubProvider(error=OllamaUnavailableError("model should not be needed for this exact filter"))
    gateway = SafeSQLGateway(provider=provider)

    generated = gateway.generate(
        SQLGenerationRequest(question="Which products does supplier SUP-0001 supply?")
    )
    validated = gateway.validate(generated)

    assert validated.valid
    assert validated.allowed_tables == ("products",)
    assert generated.parameters == {"supplier_id": "SUP-0001"}
    assert "%(supplier_id)s" in generated.sql


@pytest.mark.parametrize(
    "error",
    [
        OllamaUnavailableError("down"),
        OllamaMissingModelError("missing"),
    ],
)
def test_generation_provider_failures_are_typed(error: Exception) -> None:
    gateway = SafeSQLGateway(settings=Settings(), provider=StubProvider(error=error))
    with pytest.raises(SQLGatewayExecutionError):
        gateway.generate(SQLGenerationRequest(question="Find products"))


def test_missing_reader_credentials_never_falls_back() -> None:
    gateway = SafeSQLGateway(
        settings=Settings(source_reader_database_url=None),
        provider=StubProvider(
            result=GenerationResult(
                model="qwen3:4b",
                text="{}",
                structured=GeneratedSQL(sql="SELECT supplier_id FROM ecommerce.suppliers"),
            )
        ),
    )
    with pytest.raises(SQLGatewayConfigurationError, match="reader credentials"):
        gateway.execute(
            gateway.generate(SQLGenerationRequest(question="List suppliers")),
            workspace_id=uuid4(),
            source_id=uuid4(),
        )


def test_application_database_is_not_allowed() -> None:
    gateway = SafeSQLGateway(
        settings=Settings(
            source_reader_database_url=SecretStr(
                "postgresql://atlas_app:secret@127.0.0.1:5432/atlas_rag"
            )
        )
    )
    with pytest.raises(SQLGatewayConfigurationError, match="ecommerce source"):
        gateway.execute(
            GeneratedSQL(sql="SELECT supplier_id FROM ecommerce.suppliers"),
            workspace_id=uuid4(),
            source_id=uuid4(),
        )


def test_application_db_keyword_dsn_is_rejected() -> None:
    gateway = SafeSQLGateway(
        settings=Settings(
            source_reader_database_url=SecretStr(
                "dbname=atlas_rag user=atlas_source_reader "
                "application_name=atlas_ecommerce_source"
            )
        )
    )
    with pytest.raises(SQLGatewayConfigurationError, match="ecommerce source"):
        gateway.execute(
            GeneratedSQL(sql="SELECT supplier_id FROM ecommerce.suppliers"),
            workspace_id=uuid4(),
            source_id=uuid4(),
        )


def test_wrong_reader_role_dsn_is_rejected() -> None:
    gateway = SafeSQLGateway(
        settings=Settings(
            source_reader_database_url=SecretStr(
                "dbname=atlas_ecommerce_source user=atlas_app"
            )
        )
    )
    with pytest.raises(SQLGatewayConfigurationError, match="reader identity"):
        gateway.execute(
            GeneratedSQL(sql="SELECT supplier_id FROM ecommerce.suppliers"),
            workspace_id=uuid4(),
            source_id=uuid4(),
        )


class MockCursor:
    def __init__(self):
        self.description = [SimpleNamespace(name="supplier_id", type_code="text")]
        self.executed = []

    def execute(self, sql, parameters=None):
        self.executed.append((sql, parameters))

    def fetchmany(self, size):
        return [("SUP-0001",), ("SUP-0002",)]

    def fetchone(self):
        if any(sql == "SELECT current_database(), current_user, current_setting('transaction_read_only')" for sql, _ in self.executed):
            return ("atlas_ecommerce_source", "atlas_source_reader", "on")
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class MockConnection:
    def __init__(self):
        self.cursor_instance = MockCursor()
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def test_read_only_transaction_timeout_limit_and_sanitized_result() -> None:
    connection = MockConnection()
    settings = Settings(
        source_reader_database_url=SecretStr(
            "postgresql://atlas_source_reader:local@127.0.0.1:5432/atlas_ecommerce_source"
        ),
        sql_max_rows=100,
        sql_statement_timeout_seconds=10,
    )
    gateway = SafeSQLGateway(settings=settings, connection_factory=lambda dsn: connection)
    result = gateway.execute(
        GeneratedSQL(sql="SELECT supplier_id FROM ecommerce.suppliers"),
        workspace_id=uuid4(),
        source_id=uuid4(),
    )
    statements = [item[0] for item in connection.cursor_instance.executed]
    assert "BEGIN READ ONLY" in statements
    assert any("statement_timeout" in statement for statement in statements)
    assert result.row_count == 2
    assert result.truncated is False
    assert result.trace["identity"] == "read_only_reader"
    assert "secret" not in repr(result.trace)
    assert connection.closed


def test_invalid_generated_sql_is_rejected_before_connection() -> None:
    def fail_connection(dsn):
        raise AssertionError("Connection must not be opened")

    gateway = SafeSQLGateway(
        settings=Settings(
            source_reader_database_url=SecretStr(
                "postgresql://atlas_source_reader:local@127.0.0.1:5432/atlas_ecommerce_source"
            )
        ),
        connection_factory=fail_connection,
    )
    with pytest.raises(SQLGatewayUnsafeError):
        gateway.execute(
            GeneratedSQL(sql="DELETE FROM ecommerce.suppliers", parameters={}),
            workspace_id=uuid4(),
            source_id=uuid4(),
        )


def test_sql_rows_convert_to_canonical_structured_evidence() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    query_run_id = uuid4()
    rows = [
        {"supplier_id": "SUP-0001", "name_en": "Apple", "name_ar": "تفاح"},
        {"supplier_id": "SUP-0002", "name_en": "Banana", "name_ar": "موز"},
    ]
    chunks = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="suppliers",
        rows=rows,
    )
    assert len(chunks) == 2
    assert all(chunk.kind == "sql_record" for chunk in chunks)
    assert all(chunk.content_type == "structured_record" for chunk in chunks)
    assert all(chunk.document_id is None for chunk in chunks)
    assert all(chunk.workspace_id == workspace_id for chunk in chunks)
    assert all(chunk.source_id == source_id for chunk in chunks)
    assert all(chunk.provenance.query_run_id == query_run_id for chunk in chunks)
    assert all(chunk.metadata["stable_record_kind"] == "primary_key" for chunk in chunks)
    assert all("supplier_id" in chunk.normalized_content for chunk in chunks)


def test_sql_content_fallback_and_empty_results_are_explicit() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    query_run_id = uuid4()
    fallback = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="sales",
        rows=[{"product_id": "PROD-0001", "month": "2026-01", "units_sold": 1}],
    )
    assert len(fallback) == 1
    assert fallback[0].metadata["stable_record_kind"] == "primary_key"

    no_keys = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="sales",
        rows=[{"units_sold": 1}],
    )
    assert no_keys[0].metadata["stable_record_kind"] == "content_sha256"
    assert len(no_keys[0].provenance.stable_record_key) == 64

    assert sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="suppliers",
        rows=[],
    ) == ()


def test_sql_evidence_rejects_unknown_table_and_database() -> None:
    ids = (uuid4(), uuid4(), uuid4())
    with pytest.raises(ValueError, match="not allowlisted"):
        sql_evidence_chunks(
            workspace_id=ids[0],
            source_id=ids[1],
            query_run_id=ids[2],
            table="secret_table",
            rows=[{"x": "y"}],
        )
    with pytest.raises(ValueError, match="not allowed"):
        sql_evidence_chunks(
            workspace_id=ids[0],
            source_id=ids[1],
            query_run_id=ids[2],
            table="suppliers",
            rows=[{"supplier_id": "SUP-0001"}],
            source_database="atlas_rag",
        )


def test_sql_evidence_canonicalization_serialization_and_redaction() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    query_run_id = uuid4()
    first = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="suppliers",
        rows=[{"supplier_id": "SUP-0001", "name_ar": "تفاح", "name_en": "Apple"}],
    )
    second = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        table="suppliers",
        rows=[{"name_en": "Apple", "name_ar": "تفاح", "supplier_id": "SUP-0001"}],
    )
    assert first[0].evidence_id == second[0].evidence_id
    payload = first[0].model_dump(mode="json")
    restored = type(first[0]).model_validate(payload)
    assert restored.workspace_id == workspace_id
    assert "supplier_id" in restored.normalized_content
    assert "password" not in restored.metadata


def test_sql_evidence_identity_is_independent_of_query_run_and_primary_key() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    first_run = uuid4()
    second_run = uuid4()
    first = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=first_run,
        table="suppliers",
        rows=[{"supplier_id": "SUP-0001", "name_en": "Apple"}],
    )[0]
    repeated = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=second_run,
        table="suppliers",
        rows=[{"supplier_id": "SUP-0001", "name_en": "Apple"}],
    )[0]
    different = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=first_run,
        table="suppliers",
        rows=[{"supplier_id": "SUP-0002", "name_en": "Apple"}],
    )[0]
    assert first.evidence_id == repeated.evidence_id
    assert first.evidence_id != different.evidence_id
    assert first.provenance.query_run_id == first_run
    assert repeated.provenance.query_run_id == second_run


def test_gateway_to_evidence_preserves_execution_provenance() -> None:
    workspace_id = uuid4()
    source_id = uuid4()
    query_run_id = uuid4()
    result = SQLExecutionResult(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=query_run_id,
        columns=(ColumnMetadata(name="supplier_id", type="text"),),
        rows=({"supplier_id": "SUP-0001"},),
        row_count=1,
        truncated=False,
        validated_sql="SELECT supplier_id FROM ecommerce.suppliers LIMIT 100",
        trace={
            "status": "completed",
            "database": "external_ecommerce_source",
            "identity": "read_only_reader",
            "tables": "suppliers",
        },
    )
    gateway = SafeSQLGateway(settings=Settings())
    evidence = gateway.to_evidence(result, table="suppliers")
    assert len(evidence) == 1
    assert evidence[0].workspace_id == workspace_id
    assert evidence[0].source_id == source_id
    assert evidence[0].provenance.query_run_id == query_run_id
    assert evidence[0].provenance.table == "suppliers"
    assert evidence[0].provenance.source_database == "atlas_ecommerce_source"


@pytest.mark.skipif(
    not os.environ.get("ATLAS_SOURCE_READER_DATABASE_URL"),
    reason="ATLAS_SOURCE_READER_DATABASE_URL is not configured",
)
def test_external_source_real_identity_and_readonly_queries() -> None:
    dsn = os.environ["ATLAS_SOURCE_READER_DATABASE_URL"]
    workspace_id = uuid4()
    source_id = uuid4()
    settings = Settings(
        source_reader_database_url=SecretStr(dsn),
        sql_max_rows=100,
        sql_statement_timeout_seconds=10,
    )
    gateway = SafeSQLGateway(settings=settings)

    simple = gateway.execute(
        GeneratedSQL(sql="SELECT supplier_id, name_en FROM ecommerce.suppliers LIMIT 10"),
        workspace_id=workspace_id,
        source_id=source_id,
    )
    assert simple.row_count <= 100
    assert all("supplier_id" in row for row in simple.rows)

    parameterized = gateway.execute(
        GeneratedSQL(
            sql="SELECT supplier_id, name_en FROM ecommerce.suppliers "
                "WHERE supplier_id = %(supplier)s LIMIT 10",
            parameters={"supplier": "SUP-0001"},
        ),
        workspace_id=workspace_id,
        source_id=source_id,
    )
    assert parameterized.row_count == 1

    joined = gateway.execute(
        GeneratedSQL(
            sql="SELECT s.supplier_id, COUNT(p.product_id) AS product_count "
                "FROM ecommerce.suppliers s "
                "JOIN ecommerce.products p ON p.supplier_id = s.supplier_id "
                "GROUP BY s.supplier_id LIMIT 100"
        ),
        workspace_id=workspace_id,
        source_id=source_id,
    )
    assert joined.row_count >= 1

    bilingual = gateway.execute(
        GeneratedSQL(
            sql="SELECT name_en, name_ar FROM ecommerce.suppliers LIMIT 10"
        ),
        workspace_id=workspace_id,
        source_id=source_id,
    )
    assert bilingual.row_count >= 1
    assert all(set(("name_en", "name_ar")).issubset(row) for row in bilingual.rows)


@pytest.mark.skipif(
    not os.environ.get("ATLAS_SOURCE_READER_DATABASE_URL"),
    reason="ATLAS_SOURCE_READER_DATABASE_URL is not configured",
)
def test_external_source_result_limit_timeout_and_write_rejection() -> None:
    dsn = os.environ["ATLAS_SOURCE_READER_DATABASE_URL"]
    workspace_id = uuid4()
    source_id = uuid4()
    settings = Settings(
        source_reader_database_url=SecretStr(dsn),
        sql_max_rows=5,
        sql_statement_timeout_seconds=10,
    )
    gateway = SafeSQLGateway(settings=settings)
    bounded = gateway.execute(
        GeneratedSQL(sql="SELECT product_id FROM ecommerce.products"),
        workspace_id=workspace_id,
        source_id=source_id,
    )
    assert bounded.row_count == 5
    assert bounded.truncated is False
    with pytest.raises(SQLGatewayUnsafeError, match="LIMIT"):
        gateway.execute(
            GeneratedSQL(sql="SELECT product_id FROM ecommerce.products LIMIT 101"),
            workspace_id=workspace_id,
            source_id=source_id,
        )

    with psycopg.connect(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute("BEGIN READ ONLY")
            cursor.execute(
                "SELECT current_database(), current_user, "
                "current_setting('transaction_read_only')"
            )
            identity = cursor.fetchone()
            assert identity is not None
            assert identity[0] == "atlas_ecommerce_source"
            assert identity[1] == "atlas_source_reader"
            cursor.execute("SET LOCAL statement_timeout = '10ms'")
            with pytest.raises(psycopg.errors.QueryCanceled):
                cursor.execute("SELECT pg_sleep(0.1)")
            connection.rollback()

            cursor.execute("BEGIN READ ONLY")
            with pytest.raises((
                psycopg.errors.InsufficientPrivilege,
                psycopg.errors.ReadOnlySqlTransaction,
            )):
                cursor.execute(
                    "INSERT INTO ecommerce.categories "
                    "(category_id, name_en, name_ar) "
                    "VALUES ('TEST_FORBIDDEN', 'Test', 'اختبار')"
                )
            connection.rollback()


def test_order_and_return_templates_are_parameterized_and_valid() -> None:
    provider = StubProvider(error=OllamaUnavailableError("not needed for template"))
    gateway = SafeSQLGateway(provider=provider)

    ord_sql = gateway.generate(
        SQLGenerationRequest(question="Who placed ORD-0001, and what is its total amount?")
    )
    ord_val = gateway.validate(ord_sql)
    assert ord_val.valid
    assert set(ord_val.allowed_tables) == {"customers", "orders"}
    assert ord_sql.parameters == {"order_id": "ORD-0001"}

    ret_sql = gateway.generate(
        SQLGenerationRequest(question="Return RET-0001 was requested 3 days after delivery.")
    )
    ret_val = gateway.validate(ret_sql)
    assert ret_val.valid
    assert set(ret_val.allowed_tables) == {"orders", "returns"}
    assert ret_sql.parameters == {"return_id": "RET-0001"}


def test_reasoning_adapter_handles_joined_sql_and_zero_rows(monkeypatch) -> None:
    from atlas_rag.graph.service import KnowledgeGraphService
    from atlas_rag.reasoning.adapters import ReasoningAdapters
    from atlas_rag.reasoning import adapters as adapters_module

    workspace_id = uuid4()
    source_id = uuid4()
    run_id = uuid4()

    class FakeGateway:
        def __init__(self, rows):
            self._rows = rows

        def generate(self, req):
            return GeneratedSQL(
                sql="SELECT o.order_id, c.name_en FROM ecommerce.orders AS o JOIN ecommerce.customers AS c ON c.customer_id = o.customer_id WHERE o.order_id = %(order_id)s LIMIT 10",
                parameters={"order_id": "ORD-0001"},
            )

        def execute(self, generated, *, workspace_id, source_id, query_run_id):
            return SQLExecutionResult(
                workspace_id=workspace_id,
                source_id=source_id,
                query_run_id=query_run_id,
                columns=(ColumnMetadata(name="order_id", type="text"),),
                rows=self._rows,
                row_count=len(self._rows),
                truncated=False,
                validated_sql=generated.sql,
                trace={"tables": "customers,orders", "parameter_names": "order_id"},
            )

        def to_evidence(self, result, *, table):
            return sql_evidence_chunks(
                workspace_id=result.workspace_id,
                source_id=result.source_id,
                query_run_id=result.query_run_id,
                table=table,
                rows=result.rows,
            )

    class FakeSession:
        def scalars(self, stmt):
            return SimpleNamespace(all=lambda: self._stored)

    class FakeGraphService:
        def build_from_synthetic_dataset(self, *args, **kwargs):
            return {"entities": 0, "relationships": 0, "evidence_links": 0}

    monkeypatch.setattr(adapters_module, "persist_evidence", lambda s, w, c: len(c))

    adapter_zero = ReasoningAdapters(
        session=FakeSession(),
        workspace_id=workspace_id,
        source_id=source_id,
        graph_service=FakeGraphService(),
        sql_gateway=FakeGateway(()),
        query_run_id=run_id,
    )
    assert adapter_zero.text_to_sql(query="Who placed ORD-9999?", result_limit=10) == ()
    assert adapter_zero.last_sql_trace is not None
    assert adapter_zero.last_sql_trace["sql_outcome"] == "executed_zero_rows"

    fake_session = FakeSession()
    adapter_hit = ReasoningAdapters(
        session=fake_session,
        workspace_id=workspace_id,
        source_id=source_id,
        graph_service=FakeGraphService(),
        sql_gateway=FakeGateway(({"order_id": "ORD-0001", "name_en": "Ziad Hany"},)),
        query_run_id=run_id,
    )
    chunks = sql_evidence_chunks(
        workspace_id=workspace_id,
        source_id=source_id,
        query_run_id=run_id,
        table="orders",
        rows=({"order_id": "ORD-0001", "name_en": "Ziad Hany"},),
    )
    fake_session._stored = [
        SimpleNamespace(
            id=chunks[0].evidence_id,
            workspace_id=workspace_id,
            source_id=source_id,
            document_id=None,
            content=chunks[0].normalized_content,
            provenance=chunks[0].provenance.model_dump(mode="json", by_alias=True),
        )
    ]
    refs = adapter_hit.text_to_sql(query="Who placed ORD-0001?", result_limit=10)
    assert len(refs) == 1
    assert refs[0].provenance["table"] == "orders"
    assert adapter_hit.last_sql_trace["sql_outcome"] == "executed_with_rows"
