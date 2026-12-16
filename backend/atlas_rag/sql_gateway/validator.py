"""PostgreSQL-aware SQL validation and parameter binding checks."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from atlas_rag.sql_gateway.allowlist import (
    ALLOWED_FUNCTIONS,
    ALLOWED_SCHEMAS,
    SCHEMA_COLUMNS,
    TABLE_ALLOWLIST,
)
from atlas_rag.sql_gateway.contracts import SQLValidationResult

UNSAFE_TYPES = (
    exp.Command,
    exp.DDL,
    exp.DML,
    exp.CTE,
)

SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SAFE_PARAMETER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
FORBIDDEN_NODES = tuple(
    node
    for name in (
        "Command", "DDL", "DML", "CTE", "SetOperation", "Subquery",
        "Window", "Cast", "Semicolon", "Offset", "Lock", "Pivot",
        "Unpivot", "Unnest", "Lateral", "Values", "Fetch", "Sample",
        "Into", "Case", "If", "Bracket", "Anonymous", "Null",
    )
    if (node := getattr(exp, name, None)) is not None
)
ALLOWED_SELECT_ARGUMENTS = frozenset({
    "expressions",
    "from_",
    "joins",
    "where",
    "group",
    "having",
    "order",
    "limit",
    "distinct",
})


def validate_readonly_select(
    sql: str,
    parameters: dict[str, object],
    *,
    max_rows: int,
) -> SQLValidationResult:
    if not isinstance(sql, str) or not sql.strip():
        return SQLValidationResult(False, "SQL is missing")
    if len(sql) > 12000:
        return SQLValidationResult(False, "SQL exceeds the configured size limit")
    if ";" in sql or "--" in sql or "/*" in sql or "*/" in sql:
        return SQLValidationResult(False, "SQL comments and multiple statements are not allowed")
    if re.search(r"\b(pg_|information_schema|pg_catalog|dblink|copy|lo_|current_user|session_user)\b", sql, re.I):
        return SQLValidationResult(False, "System catalogs or unsafe functions are not allowed")

    try:
        statements = sqlglot.parse(sql, read="postgres")
    except Exception:
        return SQLValidationResult(False, "SQL could not be parsed")
    if len(statements) != 1 or statements[0] is None:
        return SQLValidationResult(False, "Exactly one SQL statement is allowed")
    root = statements[0]
    if not isinstance(root, exp.Select):
        return SQLValidationResult(False, "Only SELECT statements are allowed")
    for key, value in root.args.items():
        if value is not None and key not in ALLOWED_SELECT_ARGUMENTS:
            return SQLValidationResult(False, f"Unsupported SELECT construct: {key}")
    for forbidden in FORBIDDEN_NODES:
        if root.find(forbidden) is not None:
            if forbidden is exp.SetOperation:
                return SQLValidationResult(False, "Set operations are not allowed")
            if forbidden is exp.Subquery:
                return SQLValidationResult(False, "Subqueries are not allowed")
            return SQLValidationResult(False, "Unsupported or unsafe SQL construct")
    limit_expression = root.args.get("limit")
    for literal in root.find_all(exp.Literal):
        if limit_expression is not None:
            try:
                if literal is limit_expression.expression:
                    continue
            except AttributeError:
                pass
        return SQLValidationResult(False, "User-controlled and expression values must be parameterized")
    for function in root.find_all(exp.Func):
        name = function.sql_name().lower()
        if name not in ALLOWED_FUNCTIONS:
            return SQLValidationResult(False, "SQL function is not allowlisted")

    for star in root.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            return SQLValidationResult(False, "Wildcard columns are not allowed")

    if root.args.get("with") is not None:
        return SQLValidationResult(False, "CTEs are not allowed")
    if root.find(exp.SetOperation) is not None:
        return SQLValidationResult(False, "Set operations are not allowed")
    if root.find(exp.Subquery) is not None:
        return SQLValidationResult(False, "Subqueries are not allowed")

    limit_expression = root.args.get("limit")
    for literal in root.find_all(exp.Literal):
        if limit_expression is not None and literal is limit_expression.expression:
            continue
        return SQLValidationResult(False, "User-controlled and expression values must be parameterized")
    for alias in root.find_all(exp.TableAlias):
        if not SAFE_IDENTIFIER.fullmatch(alias.name):
            return SQLValidationResult(False, "Unsafe table alias")
    for alias in root.find_all(exp.Alias):
        if not SAFE_IDENTIFIER.fullmatch(alias.alias):
            return SQLValidationResult(False, "Unsafe column alias")

    for join in root.find_all(exp.Join):
        if join.args.get("on") is None and join.args.get("using") is None:
            return SQLValidationResult(False, "JOIN conditions are required")
        using = join.args.get("using")
        if using is not None:
            for identifier in using:
                if not SAFE_IDENTIFIER.fullmatch(identifier.name):
                    return SQLValidationResult(False, "Unsafe JOIN USING identifier")

    for predicate_name in ("where", "having"):
        predicate = root.args.get(predicate_name)
        if predicate is not None:
            for literal in predicate.find_all(exp.Literal):
                return SQLValidationResult(False, "Predicate values must be parameterized")

    for expression in root.expressions:
        if expression.find(exp.Literal) is not None:
            if not isinstance(expression, exp.Literal):
                return SQLValidationResult(False, "Literal values must be parameterized")
        if expression.find(exp.Anonymous) is not None:
            return SQLValidationResult(False, "Anonymous SQL functions are not allowed")

    for group in root.find_all(exp.Group):
        for literal in group.find_all(exp.Literal):
            return SQLValidationResult(False, "GROUP BY values must be parameterized")

    for order in root.find_all(exp.Order):
        for literal in order.find_all(exp.Literal):
            return SQLValidationResult(False, "ORDER BY values must be parameterized")

    for alias in root.find_all(exp.Column):
        if alias.alias and not SAFE_IDENTIFIER.fullmatch(alias.alias):
            return SQLValidationResult(False, "Unsafe column alias")
            return SQLValidationResult(False, "WHERE values must be parameterized")

    table_names: set[str] = set()
    for table in root.find_all(exp.Table):
        schema = table.db
        name = table.name
        if schema and schema not in ALLOWED_SCHEMAS:
            return SQLValidationResult(False, "Schema is not allowlisted")
        if not schema:
            return SQLValidationResult(False, "Tables must be qualified with the ecommerce schema")
        if name not in TABLE_ALLOWLIST:
            return SQLValidationResult(False, "Table is not allowlisted")
        table_names.add(name)
    if not table_names:
        return SQLValidationResult(False, "No allowlisted source table was referenced")

    column_names: set[str] = set()
    table_aliases: dict[str, str] = {}
    for table in root.find_all(exp.Table):
        if table.alias:
            table_aliases[table.alias] = table.name
    for column in root.find_all(exp.Column):
        name = column.name
        table_name = column.table
        if not name:
            continue
        if name == "*":
            return SQLValidationResult(False, "Wildcard columns are not allowed")
        if table_name in table_aliases:
            candidates = SCHEMA_COLUMNS.get(table_aliases[table_name], ())
        elif table_name:
            if table_name not in table_names:
                return SQLValidationResult(False, "Column qualifier is not an allowlisted table")
            candidates = SCHEMA_COLUMNS.get(table_name, ())
        else:
            matching_tables = [
                table
                for table in table_names
                if name in SCHEMA_COLUMNS[table]
            ]
            if len(matching_tables) > 1:
                return SQLValidationResult(False, "Ambiguous unqualified column reference")
            candidates = (
                SCHEMA_COLUMNS.get(matching_tables[0], ())
                if len(matching_tables) == 1
                else ()
            )
        if name not in candidates:
            return SQLValidationResult(False, "Column is not allowlisted")
        column_names.add(name)

    for function in root.find_all(exp.Func):
        name = function.sql_name().lower()
        if name not in ALLOWED_FUNCTIONS:
            return SQLValidationResult(False, "SQL function is not allowlisted")

    placeholders = {
        placeholder.name
        for placeholder in root.find_all(exp.Placeholder)
        if hasattr(placeholder, "name")
    }
    if any(not SAFE_PARAMETER.fullmatch(name) for name in placeholders):
        return SQLValidationResult(False, "Parameter names are unsafe")
    if not isinstance(parameters, dict):
        return SQLValidationResult(False, "Parameters must be a key-value mapping")
    if any(not SAFE_PARAMETER.fullmatch(name) for name in parameters):
        return SQLValidationResult(False, "Parameter names are unsafe")
    if any(
        value is None or isinstance(value, (dict, list, tuple, set))
        for value in parameters.values()
    ):
        return SQLValidationResult(False, "Parameter values are invalid")
    if placeholders != set(parameters):
        return SQLValidationResult(False, "Parameters do not match SQL placeholders")
    if len(parameters) > 50:
        return SQLValidationResult(False, "Too many parameters")

    if root.args.get("limit") is not None:
        limit_expression = root.args["limit"].expression
        try:
            requested_limit = int(limit_expression.name)
        except (TypeError, ValueError):
            return SQLValidationResult(False, "LIMIT must be a literal integer")
        if requested_limit < 1 or requested_limit > max_rows:
            return SQLValidationResult(False, "LIMIT exceeds the configured maximum")
    else:
        root.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))

    if root.find(exp.Window) is not None:
        return SQLValidationResult(False, "Window expressions are not allowed")
    if root.find(exp.Semicolon) is not None:
        return SQLValidationResult(False, "Multiple statements are not allowed")

    validated_sql = root.sql(dialect="postgres")
    return SQLValidationResult(
        True,
        "Valid read-only SELECT",
        validated_sql,
        tuple(sorted(table_names)),
    )
