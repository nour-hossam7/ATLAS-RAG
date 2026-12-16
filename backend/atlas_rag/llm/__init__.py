"""Local Ollama provider and typed generation contracts."""

from atlas_rag.llm.contracts import (
    GenerationResult,
    OllamaHealth,
)
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaProvider,
    OllamaUnavailableError,
)

__all__ = [
    "GenerationResult",
    "OllamaGenerationError",
    "OllamaHealth",
    "OllamaMissingModelError",
    "OllamaProvider",
    "OllamaUnavailableError",
]
