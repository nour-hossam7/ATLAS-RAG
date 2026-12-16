import asyncio
import httpx
import pytest

from atlas_rag.main import app
from atlas_rag.core.config import Settings


def test_health_endpoint_returns_ok() -> None:
    async def request_health() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/v1/health")

    response = asyncio.run(request_health())

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-trace-id"]


def test_settings_load_prefixed_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ATLAS_ENVIRONMENT", "test")
    monkeypatch.setenv("ATLAS_OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("ATLAS_OLLAMA_NUM_CTX", "1024")

    settings = Settings()
    assert settings.environment == "test"
    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_num_ctx == 1024
