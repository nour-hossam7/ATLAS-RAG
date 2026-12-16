"""Generate and execute validated read-only SQL against the external source."""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.conninfo import conninfo_to_dict

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaProvider,
    OllamaUnavailableError,
)
from atlas_rag.sql_gateway.allowlist import ALLOWED_SCHEMAS, SCHEMA_COLUMNS, TABLE_ALLOWLIST
from atlas_rag.sql_gateway.contracts import (
    ColumnMetadata,
    GeneratedSQL,
    SQLExecutionResult,
    SQLGenerationRequest,
)
from atlas_rag.sql_gateway.validator import validate_readonly_select


class SQLGatewayError(RuntimeError):
    pass


class SQLGatewayConfigurationError(SQLGatewayError):
    pass


class SQLGatewayUnsafeError(SQLGatewayError):
    pass


class SQLGatewayExecutionError(SQLGatewayError):
    pass


class SafeSQLGateway:
    """Isolated external Text-to-SQL gateway; never falls back to the app DB."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: OllamaProvider | None = None,
        connection_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or OllamaProvider(self.settings)
        self.connection_factory = connection_factory or psycopg.connect

    def _reader_dsn(self) -> str:
        if self.settings.source_reader_database_url is None:
            raise SQLGatewayConfigurationError("External source reader credentials are not configured.")
        dsn = self.settings.source_reader_database_url.get_secret_value()
        if not dsn:
            raise SQLGatewayConfigurationError("External source reader credentials are empty.")
        try:
            parsed = conninfo_to_dict(dsn)
        except Exception as error:
            raise SQLGatewayConfigurationError("Source reader connection configuration is invalid.") from error
        if parsed.get("dbname") != "atlas_ecommerce_source":
            raise SQLGatewayConfigurationError("Only the isolated ecommerce source database is allowed.")
        if parsed.get("user") != "atlas_source_reader":
            raise SQLGatewayConfigurationError("Only the dedicated source reader identity is allowed.")
        return dsn

    def inspect_source(self) -> dict[str, Any]:
        """Read a bounded allowlisted schema snapshot using the dedicated reader role."""
        connection = None
        try:
            connection = self.connection_factory(self._reader_dsn())
            with connection.cursor() as cursor:
                cursor.execute("BEGIN READ ONLY")
                cursor.execute(
                    "SELECT current_database(), current_user, "
                    "current_setting('transaction_read_only')"
                )
                identity = cursor.fetchone()
                if (
                    not identity
                    or identity[0] != "atlas_ecommerce_source"
                    or identity[1] != "atlas_source_reader"
                    or str(identity[2]).lower() != "on"
                ):
                    raise SQLGatewayConfigurationError("External source identity or read-only state is invalid.")
                cursor.execute(
                    "SELECT table_name, column_name, data_type "
                    "FROM information_schema.columns "
                    "WHERE table_schema = %s ORDER BY table_name, ordinal_position",
                    ("ecommerce",),
                )
                columns = cursor.fetchall()
            result: dict[str, list[dict[str, str]]] = {}
            for table, column, data_type in columns:
                if table in TABLE_ALLOWLIST and column in SCHEMA_COLUMNS[table]:
                    result.setdefault(table, []).append({"name": column, "type": str(data_type)})
            return {"database": "atlas_ecommerce_source", "schema": "ecommerce", "tables": result}
        except SQLGatewayError:
            if connection is not None and hasattr(connection, "rollback"):
                connection.rollback()
            raise
        except Exception as error:
            if connection is not None and hasattr(connection, "rollback"):
                connection.rollback()
            raise SQLGatewayExecutionError("External source schema inspection failed.") from error
        finally:
            if connection is not None:
                connection.close()

    def generate(self, request: SQLGenerationRequest) -> GeneratedSQL:
        supplier_id = re.search(r"\b(SUP-\d{4,})\b", request.question, re.IGNORECASE)
        product_lookup = re.search(
            r"\b(?:product|products|supply|supplies)\b",
            request.question,
            re.IGNORECASE,
        )
        unsafe_query_text = re.search(
            r"\b(?:select|insert|update|delete|drop|alter|create|truncate)\b|;|--",
            request.question,
            re.IGNORECASE,
        )
        if supplier_id and product_lookup and not unsafe_query_text:
            return GeneratedSQL(
                sql=(
                    "SELECT p.product_id, p.name_en, p.name_ar, p.supplier_id "
                    "FROM ecommerce.products AS p "
                    "WHERE p.supplier_id = %(supplier_id)s LIMIT 10"
                ),
                parameters={"supplier_id": supplier_id.group(1).upper()},
            )
        order_id = re.search(r"\b(ORD-\d{4,})\b", request.question, re.IGNORECASE)
        if order_id and not unsafe_query_text:
            return GeneratedSQL(
                sql=(
                    "SELECT o.order_id, o.customer_id, c.name_en, c.name_ar, "
                    "o.order_total_egp, o.currency, o.status, o.placed_on, "
                    "o.delivered_on, o.shipping_city_en, o.shipping_city_ar "
                    "FROM ecommerce.orders AS o "
                    "JOIN ecommerce.customers AS c ON c.customer_id = o.customer_id "
                    "WHERE o.order_id = %(order_id)s LIMIT 10"
                ),
                parameters={"order_id": order_id.group(1).upper()},
            )
        return_id = re.search(r"\b(RET-\d{4,})\b", request.question, re.IGNORECASE)
        if return_id and not unsafe_query_text:
            return GeneratedSQL(
                sql=(
                    "SELECT r.return_id, r.order_id, r.product_id, r.requested_on, "
                    "r.status, r.refund_amount_egp, r.currency, r.reason_en, "
                    "r.reason_ar, o.delivered_on, o.customer_id "
                    "FROM ecommerce.returns AS r "
                    "JOIN ecommerce.orders AS o ON o.order_id = r.order_id "
                    "WHERE r.return_id = %(return_id)s LIMIT 10"
                ),
                parameters={"return_id": return_id.group(1).upper()},
            )
        customer_id = re.search(r"\b(CUST-\d{4,})\b", request.question, re.IGNORECASE)
        if customer_id and not unsafe_query_text:
            return GeneratedSQL(
                sql=(
                    "SELECT c.customer_id, c.name_en, c.name_ar, c.city_en, c.city_ar "
                    "FROM ecommerce.customers AS c "
                    "WHERE c.customer_id = %(customer_id)s LIMIT 10"
                ),
                parameters={"customer_id": customer_id.group(1).upper()},
            )
        payment_id = re.search(r"\b(PAY-\d{4,})\b", request.question, re.IGNORECASE)
        if payment_id and not unsafe_query_text:
            return GeneratedSQL(
                sql=(
                    "SELECT p.payment_id, p.order_id, p.payment_method, p.status, "
                    "p.amount_egp, p.refunded_amount_egp, p.currency "
                    "FROM ecommerce.payments AS p "
                    "WHERE p.payment_id = %(payment_id)s LIMIT 10"
                ),
                parameters={"payment_id": payment_id.group(1).upper()},
            )
        schema_text = "\n".join(
            f"ecommerce.{table}: " + ", ".join(columns)
            for table, columns in sorted(SCHEMA_COLUMNS.items())
        )
        system = (
            "Generate exactly one PostgreSQL read-only SELECT for ecommerce. "
            "Use only the listed tables and columns. "
            "Never use CTEs, subqueries, system catalogs, DML, DDL, arbitrary functions, "
            "or identifiers outside the allowlist. "
            "Use named psycopg parameters like %(name)s and put all user values in parameters. "
            "For an English or Arabic supplier filter, use suppliers.supplier_id and "
            "a parameter placeholder. "
            "Example shape: SELECT s.supplier_id, s.name_en FROM ecommerce.suppliers AS s "
            "WHERE s.supplier_id = %(supplier)s LIMIT 10. "
            "For order customer questions, join ecommerce.orders AS o with ecommerce.customers AS c on c.customer_id = o.customer_id. "
            "Use an integer LIMIT no greater than "
            f"{self.settings.sql_max_rows}. "
            "Respond only through the supplied JSON schema.\n"
            f"Allowlisted schema:\n{schema_text}"
        )
        try:
            result = self.provider.generate(
                request.question,
                system=system,
                structured_schema=GeneratedSQL,
            )
        except OllamaUnavailableError as error:
            raise SQLGatewayExecutionError("Ollama is unavailable.") from error
        except OllamaMissingModelError as error:
            raise SQLGatewayExecutionError("Configured Ollama model is unavailable.") from error
        except OllamaGenerationError as error:
            raise SQLGatewayUnsafeError("Model output is invalid or malformed.") from error
        if not isinstance(result.structured, GeneratedSQL):
            raise SQLGatewayUnsafeError("Model did not return the required SQL contract.")
        return result.structured

    def validate(self, generated: GeneratedSQL) -> object:
        return validate_readonly_select(
            generated.sql,
            dict(generated.parameters),
            max_rows=self.settings.sql_max_rows,
        )

    def to_evidence(
        self,
        result: SQLExecutionResult,
        *,
        table: str,
    ) -> tuple[Any, ...]:
        from atlas_rag.contracts.evidence import EvidenceChunk
        from atlas_rag.ingestion.evidence import sql_evidence_chunks
        if table not in result.trace["tables"].split(","):
            raise SQLGatewayUnsafeError("SQL evidence table is outside the executed allowlist.")
        return sql_evidence_chunks(
            workspace_id=result.workspace_id,
            source_id=result.source_id,
            query_run_id=result.query_run_id,
            table=table,
            rows=result.rows,
        )

    def execute(
        self,
        generated: GeneratedSQL,
        *,
        workspace_id: UUID,
        source_id: UUID,
        query_run_id: UUID | None = None,
    ) -> SQLExecutionResult:
        if not isinstance(workspace_id, UUID) or not isinstance(source_id, UUID):
            raise SQLGatewayConfigurationError("Workspace and source IDs must be UUIDs.")
        run_id = query_run_id or uuid4()
        validation = validate_readonly_select(
            generated.sql,
            dict(generated.parameters),
            max_rows=self.settings.sql_max_rows,
        )
        if not validation.valid or validation.validated_sql is None:
            raise SQLGatewayUnsafeError(validation.reason)

        dsn = self._reader_dsn()
        connection = None
        try:
            connection = self.connection_factory(dsn)
            with connection.cursor() as cursor:
                cursor.execute("BEGIN READ ONLY")
                cursor.execute(
                    "SELECT current_database(), current_user, "
                    "current_setting('transaction_read_only')"
                )
                identity = cursor.fetchone()
                if not identity or identity[0] != "atlas_ecommerce_source":
                    raise SQLGatewayExecutionError("External source database identity could not be verified.")
                if identity[1] != "atlas_source_reader":
                    raise SQLGatewayExecutionError("External source reader identity could not be verified.")
                if str(identity[2]).lower() != "on":
                    raise SQLGatewayExecutionError("PostgreSQL transaction is not read-only.")
                cursor.execute(
                    f"SET LOCAL statement_timeout = '{int(self.settings.sql_statement_timeout_seconds * 1000)}ms'"
                )
                cursor.execute(validation.validated_sql, dict(generated.parameters))
                description = cursor.description or []
                rows = cursor.fetchmany(self.settings.sql_max_rows + 1)
                truncated = len(rows) > self.settings.sql_max_rows
                selected_rows = rows[:self.settings.sql_max_rows]
                columns = tuple(
                    ColumnMetadata(name=column.name, type=str(column.type_code))
                    for column in description
                )
                dict_rows = tuple(
                    {
                        column.name: value
                        for column, value in zip(description, row)
                    }
                    for row in selected_rows
                )
            if hasattr(connection, "commit"):
                connection.commit()
        except SQLGatewayError:
            if connection is not None and hasattr(connection, "rollback"):
                connection.rollback()
            raise
        except Exception as error:
            if connection is not None and hasattr(connection, "rollback"):
                connection.rollback()
            raise SQLGatewayExecutionError("External source query could not be executed.") from error
        finally:
            if connection is not None:
                connection.close()

        trace = {
            "status": "completed",
            "database": "external_ecommerce_source",
            "identity": "read_only_reader",
            "statement_timeout_seconds": str(self.settings.sql_statement_timeout_seconds),
            "row_limit": str(self.settings.sql_max_rows),
            "tables": ",".join(validation.allowed_tables),
            "parameter_names": ",".join(sorted(generated.parameters)),
        }
        return SQLExecutionResult(
            workspace_id=workspace_id,
            source_id=source_id,
            query_run_id=run_id,
            columns=columns,
            rows=dict_rows,
            row_count=len(dict_rows),
            truncated=truncated,
            validated_sql=validation.validated_sql,
            trace=trace,
        )
