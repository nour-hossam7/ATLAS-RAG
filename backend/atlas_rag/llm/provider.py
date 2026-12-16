"""Ollama HTTP provider for non-streaming local generation."""

from __future__ import annotations

import json
import threading
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.llm.contracts import GenerationResult, OllamaHealth

SchemaType = TypeVar("SchemaType", bound=BaseModel)


class OllamaProviderError(RuntimeError):
    """Sanitized Ollama provider error."""


class OllamaUnavailableError(OllamaProviderError):
    pass


class OllamaMissingModelError(OllamaProviderError):
    pass


class OllamaGenerationError(OllamaProviderError):
    pass


class OllamaProvider:
    """Thread-safe, non-streaming provider using Ollama's local HTTP API."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self.model = self.settings.ollama_model
        self.timeout = self.settings.ollama_timeout_seconds
        self._lock = threading.Lock()
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
        )

    def close(self) -> None:
        self._client.close()

    def health(self) -> OllamaHealth:
        try:
            version_response = self._client.get("/api/version")
            version_response.raise_for_status()
            version_payload = version_response.json()
            ollama_version = version_payload.get("version")
            if not isinstance(ollama_version, str) or not ollama_version:
                return OllamaHealth(status="unavailable")
        except (httpx.HTTPError, json.JSONDecodeError, ValueError, AttributeError):
            return OllamaHealth(status="unavailable")

        try:
            tags_response = self._client.get("/api/tags")
            tags_response.raise_for_status()
            tags_payload = tags_response.json()
        except (httpx.HTTPError, json.JSONDecodeError, ValueError, AttributeError):
            return OllamaHealth(status="unavailable", ollama_version=ollama_version)

        if not isinstance(tags_payload, dict):
            return OllamaHealth(status="unavailable", ollama_version=ollama_version)
        models = tags_payload.get("models")
        if models is None:
            return OllamaHealth(status="unavailable", ollama_version=ollama_version)
        if not isinstance(models, list):
            return OllamaHealth(status="unavailable", ollama_version=ollama_version)
        names = {
            str(model.get("name"))
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        }
        available = self.model in names
        return OllamaHealth(
            status="healthy" if available else "missing_model",
            ollama_version=ollama_version,
            model=self.model,
            model_available=available,
        )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        structured_schema: type[SchemaType] | None = None,
    ) -> GenerationResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise OllamaGenerationError("Prompt must be non-empty.")
        if len(prompt) > self.settings.ollama_max_prompt_chars:
            raise OllamaGenerationError("Prompt exceeds the configured character limit.")
        if system is not None and (not isinstance(system, str) or len(system) > self.settings.ollama_max_prompt_chars):
            raise OllamaGenerationError("System prompt is invalid or exceeds the configured limit.")

        health = self.health()
        if health.status == "unavailable":
            raise OllamaUnavailableError("Ollama is unavailable.")
        if health.status == "missing_model":
            raise OllamaMissingModelError("The configured Ollama model is not available.")

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": self.settings.ollama_num_ctx,
                "num_predict": self.settings.ollama_num_predict,
                "temperature": self.settings.ollama_temperature,
                "top_p": self.settings.ollama_top_p,
            },
        }
        if system is not None:
            payload["system"] = system
        if structured_schema is not None:
            if not isinstance(structured_schema, type) or not issubclass(structured_schema, BaseModel):
                raise OllamaGenerationError("Structured schema must be a Pydantic model type.")
            payload["format"] = structured_schema.model_json_schema()
            payload["think"] = False

        if not self._lock.acquire(blocking=False):
            raise OllamaGenerationError("A generation request is already in progress.")
        try:
            response = self._client.post("/api/generate", json=payload)
            response.raise_for_status()
            try:
                body = response.json()
            except (json.JSONDecodeError, ValueError) as error:
                raise OllamaGenerationError("Ollama returned malformed JSON.") from error
            if not isinstance(body, dict) or not isinstance(body.get("response"), str):
                raise OllamaGenerationError("Ollama returned a malformed generation response.")
            text = body["response"]

            if body.get("done") is not True:
                raise OllamaGenerationError("Ollama did not complete generation.")
            if structured_schema is not None:
                try:
                    parsed = json.loads(text)
                    validated = structured_schema.model_validate(parsed)
                except (json.JSONDecodeError, ValueError) as error:
                    raise OllamaGenerationError("Ollama output failed JSON or Pydantic validation.") from error
                return GenerationResult(model=self.model, text=text, structured=validated)
            return GenerationResult(model=self.model, text=text)
        except OllamaProviderError:
            raise
        except httpx.TimeoutException as error:
            raise OllamaUnavailableError("Ollama generation timed out.") from error
        except httpx.HTTPStatusError as error:
            raise OllamaGenerationError("Ollama rejected the generation request.") from error
        except httpx.HTTPError as error:
            raise OllamaUnavailableError("Ollama is unavailable.") from error
        finally:
            self._lock.release()
