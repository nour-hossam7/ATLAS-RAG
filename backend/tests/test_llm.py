"""Mocked and local Ollama provider coverage."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from atlas_rag.core.config import Settings
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaProvider,
    OllamaUnavailableError,
)


class StructuredReply(BaseModel):
    answer: str
    language: str


def _client(handler) -> httpx.Client:
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, base_url="http://ollama.test")


def _healthy_handler(body: dict | None = None):
    response_body = {"response": "Hello", "done": True} if body is None else body
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/generate":
            assert json.loads(request.content)["model"] == "qwen3:4b"
            return httpx.Response(200, json=response_body)
        return httpx.Response(404)

    return handler


def test_health_connectivity_and_model_availability() -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler()),
    )
    health = provider.health()
    assert health.status == "healthy"
    assert health.ollama_version == "0.40.22"
    assert health.model_available
    assert health.model == "qwen3:4b"


@pytest.mark.parametrize("tags", [{}, {"models": None}, {"models": "not-a-list"}])
def test_malformed_models_payload_is_typed_unavailable(tags: dict) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        return httpx.Response(200, json=tags)

    provider = OllamaProvider(Settings(), http_client=_client(handler))
    assert provider.health().status == "unavailable"


def test_missing_model_is_explicit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        return httpx.Response(200, json={"models": [{"name": "other:1b"}]})

    provider = OllamaProvider(Settings(), http_client=_client(handler))
    health = provider.health()
    assert health.status == "missing_model"
    assert not health.model_available

    with pytest.raises(OllamaMissingModelError):
        provider.generate("hello")


def test_unavailable_service_is_explicit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    provider = OllamaProvider(Settings(), http_client=_client(handler))
    assert provider.health().status == "unavailable"
    with pytest.raises(OllamaUnavailableError):
        provider.generate("hello")


def test_successful_english_and_arabic_generation() -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler({"response": "\u0645\u0631\u062d\u0628\u0627", "done": True})),
    )
    arabic = provider.generate("\u0642\u0644 \u0645\u0631\u062d\u0628\u0627")
    assert arabic.text == "\u0645\u0631\u062d\u0628\u0627"
    assert arabic.model == "qwen3:4b"

    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler({"response": "Hello", "done": True})),
    )
    english = provider.generate("Say hello")
    assert english.text == "Hello"


def test_structured_json_is_pydantic_validated() -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(
            _healthy_handler(
                {"response": '{"answer":"Hello","language":"en"}', "done": True}
            )
        ),
    )
    result = provider.generate("Reply", structured_schema=StructuredReply)
    assert isinstance(result.structured, StructuredReply)
    assert result.structured.answer == "Hello"


@pytest.mark.parametrize(
    "body",
    [
        {"response": "not json", "done": True},
        {"response": '{"answer":"missing language"}', "done": True},
    ],
)
def test_invalid_structured_output_is_not_success(body: dict) -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler(body)),
    )
    with pytest.raises(OllamaGenerationError, match="JSON or Pydantic"):
        provider.generate("Reply", structured_schema=StructuredReply)


@pytest.mark.parametrize(
    "body",
    [
        {"response": "Hello"},
        {},
        {"response": 123, "done": True},
    ],
)
def test_malformed_or_incomplete_generation_is_not_success(body: dict) -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler(body)),
    )
    with pytest.raises(OllamaGenerationError):
        provider.generate("Hello")


def test_timeout_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        raise httpx.ReadTimeout("slow")

    provider = OllamaProvider(Settings(), http_client=_client(handler))
    with pytest.raises(OllamaUnavailableError, match="timed out"):
        provider.generate("Hello")


def test_generation_configuration_and_limits() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "ok", "done": True})

    settings = Settings(
        ollama_num_ctx=1024,
        ollama_num_predict=128,
        ollama_temperature=0.1,
        ollama_top_p=0.8,
    )
    provider = OllamaProvider(settings, http_client=_client(handler))
    provider.generate("Hello", system="Answer briefly")
    assert seen["options"] == {
        "num_ctx": 1024,
        "num_predict": 128,
        "temperature": 0.1,
        "top_p": 0.8,
    }
    assert seen["stream"] is False
    assert seen["system"] == "Answer briefly"

    with pytest.raises(OllamaGenerationError, match="Prompt"):
        provider.generate("x" * (settings.ollama_max_prompt_chars + 1))


def test_http_generation_error_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        return httpx.Response(500, json={"error": "sensitive internal detail"})

    provider = OllamaProvider(Settings(), http_client=_client(handler))
    with pytest.raises(OllamaGenerationError, match="rejected"):
        provider.generate("Hello")


def test_concurrent_generation_is_rejected() -> None:
    provider = OllamaProvider(
        Settings(),
        http_client=_client(_healthy_handler()),
    )

    provider._lock.acquire()
    try:
        with pytest.raises(OllamaGenerationError, match="already in progress"):
            provider.generate("Hello")
    finally:
        provider._lock.release()
