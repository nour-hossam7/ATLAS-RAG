"""PostgreSQL-backed query-run submission, workspace isolation, and event replay tests."""

from __future__ import annotations

import os
from collections.abc import Generator
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from atlas_rag.api.routes import ask as ask_routes
from atlas_rag.db.models import Workspace
from atlas_rag.db.session import get_session
from atlas_rag.main import app
from atlas_rag.orchestration.events import query_event_hub


@pytest.fixture
def client() -> Generator[tuple[TestClient, Session], None, None]:
    database_url = os.environ.get("ATLAS_DATABASE_URL")
    if not database_url:
        pytest.skip("ATLAS_DATABASE_URL is required for query API integration tests")
    engine = create_engine(database_url, pool_pre_ping=True)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False)
    workspace = Workspace(name="API integration", slug=f"api-{uuid4()}")
    session.add(workspace)
    session.commit()

    def override_session():
        yield session

    app.dependency_overrides[get_session] = override_session
    try:
        with TestClient(app) as test_client:
            yield test_client, session
    finally:
        app.dependency_overrides.pop(get_session, None)
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


def test_query_run_submission_and_http_recovery_share_server_id(client, monkeypatch) -> None:
    test_client, session = client
    monkeypatch.setattr(ask_routes, "run_query_background", lambda run_id: None)
    workspace = session.query(Workspace).filter(Workspace.slug.like("api-%")).order_by(Workspace.created_at.desc()).first()
    response = test_client.post(
        f"/api/v1/workspaces/{workspace.id}/query-runs",
        json={"question": "What is the returns window?"},
    )
    assert response.status_code == 202
    accepted = response.json()
    assert accepted["run_id"] == accepted["request_id"]
    assert accepted["workspace_id"] == str(workspace.id)
    recovered = test_client.get(f"/api/v1/query-runs/{accepted['run_id']}")
    assert recovered.status_code == 200
    assert recovered.json()["status"] == "queued"
    assert recovered.json()["question"] == "What is the returns window?"


def test_query_run_rejects_cross_workspace_conversation(client, monkeypatch) -> None:
    test_client, session = client
    monkeypatch.setattr(ask_routes, "run_query_background", lambda run_id: None)
    workspace = session.query(Workspace).filter(Workspace.slug.like("api-%")).order_by(Workspace.created_at.desc()).first()
    other = Workspace(name="Other API workspace", slug=f"other-{uuid4()}")
    session.add(other)
    session.commit()
    response = test_client.post(
        f"/api/v1/workspaces/{workspace.id}/query-runs",
        json={"question": "Isolated?", "conversation_id": str(uuid4())},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "conversation_not_found"


def test_websocket_replays_actual_sequenced_run_events(client, monkeypatch) -> None:
    test_client, session = client
    monkeypatch.setattr(ask_routes, "run_query_background", lambda run_id: None)
    monkeypatch.setattr(ask_routes, "get_session_factory", lambda: (lambda: session))
    workspace = session.query(Workspace).filter(Workspace.slug.like("api-%")).order_by(Workspace.created_at.desc()).first()
    response = test_client.post(
        f"/api/v1/workspaces/{workspace.id}/query-runs",
        json={"question": "Track this run."},
    )
    run_id = response.json()["run_id"]
    query_event_hub.publish(UUID(run_id), "run.completed", {"status": "completed"})
    with test_client.websocket_connect(f"/api/v1/query-runs/{run_id}/events") as websocket:
        first = websocket.receive_json()
        terminal = websocket.receive_json()
    assert first["event"] == "request.accepted"
    assert terminal["event"] == "run.completed"
    assert terminal["sequence"] > first["sequence"]


def test_postgresql_source_attach_inspects_reader_without_returning_credentials(client) -> None:
    test_client, session = client
    workspace = session.query(Workspace).filter(Workspace.slug.like("api-%")).order_by(Workspace.created_at.desc()).first()
    response = test_client.post(f"/api/v1/workspaces/{workspace.id}/sources/postgresql")
    assert response.status_code == 200
    data = response.json()
    assert data["database"] == "atlas_ecommerce_source"
    assert data["schema_name"] == "ecommerce"
    assert "products" in data["tables"]
    assert "password" not in response.text.lower()
    sources = test_client.get(f"/api/v1/workspaces/{workspace.id}/sources").json()
    assert len(sources) == 1
    assert sources[0]["source_type"] == "postgresql"
