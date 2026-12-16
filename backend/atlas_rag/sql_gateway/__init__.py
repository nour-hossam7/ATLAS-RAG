"""Safe read-only Text-to-SQL gateway."""

from atlas_rag.sql_gateway.contracts import (
    ColumnMetadata,
    GeneratedSQL,
    SQLExecutionResult,
    SQLGenerationRequest,
    SQLValidationResult,
)
from atlas_rag.sql_gateway.gateway import SafeSQLGateway

__all__ = [
    "ColumnMetadata",
    "GeneratedSQL",
    "SQLExecutionResult",
    "SQLGenerationRequest",
    "SQLValidationResult",
    "SafeSQLGateway",
]
